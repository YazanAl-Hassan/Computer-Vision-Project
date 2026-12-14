"""Cooperative multi-agent tracking (TeamTrack soccer, area agents).

Agent roles
  * AppearanceAgent  - shared Re-ID network (trained on side + drone views) -> 256-d identity embedding.
  * CameraAgent      - one per area camera. Runs its own local tracker on the players in its region, maps each
                       track back to shared view coordinates with its calibration, and publishes a message.
  * CoordinatorAgent - fuses all messages. Hungarian association on position + appearance gives one global
                       identity per player; it hands identities between agents, recovers lost tracks, detects
                       local ID swaps that contradict another agent, and feeds the global id back to every agent.
"""
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .data import crop, foot_points, to_tensor_crop
from .tracker import LocalTracker, _norm


@dataclass
class Message:
    agent: int
    local_id: int
    frame: int
    ground: np.ndarray          # foot point on the shared ground plane (calibrated position)
    box: np.ndarray             # x,y,w,h in the agent's own image
    score: float
    emb: np.ndarray | None      # track-level appearance descriptor
    track: object = field(repr=False, default=None)

    def nbytes(self):
        return 2 * 4 + 4 * 4 + 4 + 4 + (0 if self.emb is None else self.emb.size * 2)


class MessageBus:
    def __init__(self):
        self.inbox, self.n_msgs, self.n_bytes = [], 0, 0

    def publish(self, msgs):
        self.inbox.extend(msgs)
        self.n_msgs += len(msgs)
        self.n_bytes += sum(m.nbytes() for m in msgs)

    def collect(self):
        msgs, self.inbox = self.inbox, []
        return msgs


class AppearanceAgent:
    def __init__(self, model, device):
        self.model, self.dev = model, device

    @torch.no_grad()
    def __call__(self, img, boxes):
        if self.model is None or len(boxes) == 0:
            return None
        x = torch.stack([to_tensor_crop(crop(img, b)) for b in boxes]).to(self.dev)
        return self.model(x).float().cpu().numpy()


class CameraAgent:
    """An area agent: a camera covering one region (x0, y0, x1, y1) of the view. It only measures players whose
    foot point is inside its region, tracks them in its own local coordinates, and its calibration (the region
    offset) maps them back to the shared view coordinates."""

    def __init__(self, idx, region, p_drop=0.0, seed=0, iou_thr=0.3):
        self.idx, self.region, self.p_drop = idx, region, p_drop
        self.offset = np.array([region[0], region[1], 0, 0], np.float64)
        self.rng = np.random.default_rng(seed + 101 * idx)
        self.tracker = LocalTracker(iou_thr=iou_thr, id_offset=idx * 100000)

    def observe(self, frame, boxes, scores, embs):
        x0, y0, x1, y1 = self.region
        fp = foot_points(boxes)
        keep = (fp[:, 0] >= x0) & (fp[:, 0] < x1) & (fp[:, 1] >= y0) & (fp[:, 1] < y1)
        keep &= self.rng.random(len(boxes)) >= self.p_drop  # this camera's own misses / occlusions
        idx = np.where(keep)[0]
        res = self.tracker.step(frame, boxes[idx] - self.offset, scores[idx], None if embs is None else embs[idx])
        if not res:
            return []
        shared = np.array([t.box for t, _ in res]) + self.offset
        g = foot_points(shared)
        return [Message(self.idx, t.id, frame, g[k], shared[k], float(scores[idx][j]), t.emb, t)
                for k, (t, j) in enumerate(res)]

    def receive(self, assignments):
        for track, gid in assignments:
            track.global_id = gid


class GlobalIdentity:
    def __init__(self, gid, pos, emb, frame):
        self.id, self.pos, self.emb, self.last, self.vel = gid, pos.copy(), emb, frame, np.zeros(2)

    def predict(self, frame):
        return self.pos + self.vel * min(frame - self.last, 25)


class CoordinatorAgent:
    """gate: ground distance (shared-plane units) at which a position match costs 1."""

    def __init__(self, gate, w_app=0.4, use_app=True, max_lost=125, swap_check=True, priority=None):
        self.gate, self.w_app, self.use_app, self.max_lost = gate, w_app, use_app, max_lost
        self.swap_check, self.priority = swap_check, priority or {}
        self.ids, self.next = {}, 1
        self.stats = dict(cross_camera=0, recovered=0, new=0, swaps_fixed=0)

    def _cost(self, m, cands, frame, now):
        c = np.full(len(cands), 9.0)
        for k, g in enumerate(cands):
            if g.id in now:  # identity seen by another camera this frame -> cross-camera association
                pos = np.linalg.norm(m.ground - now[g.id]) / self.gate
            else:            # identity lost -> recovery, gate widens with time lost
                pos = np.linalg.norm(m.ground - g.predict(frame)) / (self.gate * (1 + 0.04 * (frame - g.last)))
            if pos > 1:
                continue
            if self.use_app and m.emb is not None and g.emb is not None:
                c[k] = (1 - self.w_app) * pos + self.w_app * (1 - float(m.emb @ g.emb))
            else:
                c[k] = pos
        return c

    def step(self, frame, msgs):
        self.ids = {k: g for k, g in self.ids.items() if frame - g.last <= self.max_lost}
        for m in msgs:
            if m.track.global_id not in self.ids:
                m.track.global_id = None
        # 1) swap check: a camera's track sits far from where the other cameras place the same identity
        if self.swap_check:
            by = {}
            for m in msgs:
                if m.track.global_id is not None:
                    by.setdefault(m.track.global_id, []).append(m)
            for gid, ms in by.items():
                if len({m.agent for m in ms}) < 2:
                    continue
                best = max(ms, key=lambda m: self.priority.get(m.agent, 0))
                for m in ms:
                    if m is not best and np.linalg.norm(m.ground - best.ground) > 2 * self.gate:
                        m.track.global_id = None  # contradicts the more reliable camera -> re-associate
                        self.stats["swaps_fixed"] += 1
        by_gid = {}
        for m in msgs:
            if m.track.global_id is not None:
                by_gid.setdefault(m.track.global_id, []).append(m)
        now = {g: np.mean([m.ground for m in ms], 0) for g, ms in by_gid.items()}
        feedback = []
        # 2) unbound tracks, camera by camera (most reliable first) -> Hungarian
        for a in sorted({m.agent for m in msgs}, key=lambda a: -self.priority.get(a, 0)):
            un = [m for m in msgs if m.agent == a and m.track.global_id is None]
            if not un:
                continue
            taken = {m.track.global_id for m in msgs if m.agent == a and m.track.global_id is not None}
            cands = [g for g in self.ids.values() if g.id not in taken]
            pairs = []
            if cands:
                C = np.stack([self._cost(m, cands, frame, now) for m in un])
                r, c = linear_sum_assignment(C)
                pairs = [(i, j) for i, j in zip(r, c) if C[i, j] < 1.0]
            assigned = {}
            for i, j in pairs:
                assigned[i] = cands[j].id
                self.stats["cross_camera" if cands[j].id in now else "recovered"] += 1
            for i, m in enumerate(un):
                if i not in assigned:
                    g = GlobalIdentity(self.next, m.ground, m.emb, frame)
                    self.ids[g.id] = g; self.next += 1; self.stats["new"] += 1
                    assigned[i] = g.id
                gid = assigned[i]
                m.track.global_id = gid
                feedback.append((m.track, gid))
                by_gid.setdefault(gid, []).append(m)
                now[gid] = np.mean([x.ground for x in by_gid[gid]], 0)
        # 3) fuse and update identity states
        for gid, ms in by_gid.items():
            g = self.ids[gid]
            pos = now[gid]
            if frame > g.last:
                g.vel = 0.7 * g.vel + 0.3 * (pos - g.pos) / (frame - g.last)
            g.pos, g.last = pos, frame
            embs = [m.emb for m in ms if m.emb is not None]
            if embs:
                e = _norm(np.mean(embs, 0))
                g.emb = e if g.emb is None else _norm(0.95 * g.emb + 0.05 * e)
        return [(m.agent, m.track.global_id, m.box, m.score) for m in msgs], feedback
