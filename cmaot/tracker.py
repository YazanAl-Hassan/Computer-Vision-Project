"""Local per-camera tracker (ByteTrack-style two-stage association, constant-velocity motion, optional appearance)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    """a: [N,4], b: [M,4] boxes as x,y,w,h."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


class Track:
    def __init__(self, tid, box, emb, frame):
        self.id, self.box, self.vel = tid, box.astype(np.float64), np.zeros(4)
        self.emb = emb
        self.last, self.hits, self.global_id = frame, 1, None

    def predict(self, frame):
        return self.box + self.vel * (frame - self.last)

    def update(self, box, emb, frame):
        dt = max(frame - self.last, 1)
        self.vel = 0.6 * self.vel + 0.4 * (box - self.box) / dt
        self.box, self.last, self.hits = box.astype(np.float64), frame, self.hits + 1
        if emb is not None:
            self.emb = emb if self.emb is None else _norm(0.9 * self.emb + 0.1 * emb)


def _norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


class LocalTracker:
    def __init__(self, high=0.5, iou_thr=0.3, max_age=30, w_app=0.0, id_offset=0):
        self.high, self.iou_thr, self.max_age, self.w_app = high, iou_thr, max_age, w_app
        self.tracks, self.next_id = [], id_offset + 1

    def _match(self, tracks, boxes, embs, frame, thr):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        pred = np.array([t.predict(frame) for t in tracks])
        # IoU alone fails for ~20-px players that move more than their width per frame, so a centre-distance
        # similarity (1 at the same centre, 0 at one box height away) can also justify a match
        d = np.linalg.norm((pred[:, None, :2] + pred[:, None, 2:] / 2) - (boxes[None, :, :2] + boxes[None, :, 2:] / 2), axis=2)
        near = np.clip(1 - d / np.maximum(pred[:, None, 3], 1), 0, None)
        cost = 1 - np.maximum(iou_matrix(pred, boxes), near)
        if self.w_app > 0 and embs is not None and all(t.emb is not None for t in tracks):
            app = 1 - np.array([t.emb for t in tracks]) @ embs.T
            cost = np.where(cost < 1 - thr, (1 - self.w_app) * cost + self.w_app * app, 1.0)
        r, c = linear_sum_assignment(cost)
        m = [(i, j) for i, j in zip(r, c) if cost[i, j] < 1 - thr]
        mi, mj = {i for i, _ in m}, {j for _, j in m}
        return m, [i for i in range(len(tracks)) if i not in mi], [j for j in range(len(boxes)) if j not in mj]

    def step(self, frame, boxes, scores, embs=None):
        """boxes [N,4] xywh; returns list of (track, det_index) for tracks updated this frame."""
        self.tracks = [t for t in self.tracks if frame - t.last <= self.max_age]
        hi = np.where(scores >= self.high)[0]
        lo = np.where(scores < self.high)[0]
        e = (lambda idx: None if embs is None else embs[idx])
        m1, ut, ud = self._match(self.tracks, boxes[hi], e(hi), frame, self.iou_thr)
        out = []
        for i, j in m1:
            self.tracks[i].update(boxes[hi[j]], None if embs is None else embs[hi[j]], frame)
            out.append((self.tracks[i], hi[j]))
        rest = [self.tracks[i] for i in ut]
        m2, _, _ = self._match(rest, boxes[lo], e(lo), frame, 0.5)  # second stage: low-confidence boxes
        for i, j in m2:
            rest[i].update(boxes[lo[j]], None if embs is None else embs[lo[j]], frame)
            out.append((rest[i], lo[j]))
        for j in ud:
            t = Track(self.next_id, boxes[hi[j]], None if embs is None else embs[hi[j]], frame)
            self.next_id += 1
            self.tracks.append(t)
            out.append((t, hi[j]))
        return out
