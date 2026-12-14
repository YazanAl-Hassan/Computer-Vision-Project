"""Run the cooperative multi-agent tracker on TeamTrack soccer (side panorama + drone view) and compare.

Configurations (same detections, same local tracker):
  single        - one agent covers the whole view (reference)
  independent   - area agents, no communication (overlap duplicates suppressed, local ids kept)
  coop_pos      - area agents + coordinator, position only
  coop_imagenet - area agents + coordinator, position + ImageNet appearance
  coop_reid     - area agents + coordinator, position + trained Re-ID appearance (ours)
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cmaot.agents import AppearanceAgent, CameraAgent, CoordinatorAgent, MessageBus
from cmaot.data import clip_paths, clips, foot_points, load_annotations, read_frames
from cmaot.metrics import evaluate
from cmaot.reid_model import ReIDNet

CONFIGS = ["single", "independent", "coop_pos", "coop_imagenet", "coop_reid"]
SIZE = {"side": (6500, 1000), "top": (3840, 2160)}


def regions(view, overlap):
    """side: 4 vertical strips across the panorama; top: 2x2 grid over the drone image."""
    W, H = SIZE[view]
    if view == "side":
        cols, rows = 4, 1
    else:
        cols, rows = 2, 2
    sw, sh = W / cols, H / rows
    px, py = overlap * sw / 2, (overlap * sh / 2 if rows > 1 else 0)
    return [(max(0, c * sw - px), max(0, r * sh - py), min(W, (c + 1) * sw + px), min(H, (r + 1) * sh + py))
            for r in range(rows) for c in range(cols)]


def noisy_detections(gt, rng):
    """GT boxes + detector-like noise (box jitter relative to size, random confidence)."""
    d = gt.copy()
    d[:, 2:6] += rng.normal(0, 1, (len(d), 4)) * 0.04 * d[:, [5, 5, 5, 5]]
    d[:, 4:6] = np.maximum(d[:, 4:6], 2)
    d[:, 6] = np.clip(rng.normal(0.8, 0.12, len(d)), 0.1, 1.0)
    return d


def run_config(name, view, dets, embs, overlap, p_drop, seed, n_frames, gate):
    regs = [(0, 0, *SIZE[view])] if name == "single" else regions(view, overlap)
    agents = [CameraAgent(i, r, p_drop, seed) for i, r in enumerate(regs)]
    use_app = name in ("coop_imagenet", "coop_reid")
    coord = CoordinatorAgent(gate=gate, use_app=use_app)
    bus = MessageBus()
    rows = []
    for f in range(1, n_frames + 1):
        d = dets[dets[:, 0] == f]
        boxes, scores = d[:, 2:6].astype(np.float64), d[:, 6]
        e = embs.get(f) if use_app else None
        for a in agents:
            bus.publish(a.observe(f, boxes, scores, e))
        msgs = bus.collect()
        if name in ("single", "independent"):
            # no communication: in overlap zones keep the agent whose region centre is nearest, local ids as-is
            kept = []
            for m in sorted(msgs, key=lambda m: np.linalg.norm(m.ground - _centre(regs[m.agent]))):
                if all(np.linalg.norm(m.ground - k.ground) > 0.3 * gate for k in kept):
                    kept.append(m)
            rows += [[f, m.local_id, *m.box, m.score] for m in kept]
        else:
            out, fb = coord.step(f, msgs)
            for a in agents:  # communication: coordinator -> camera agents
                mine = set(map(id, a.tracker.tracks))
                a.receive([(t, g) for t, g in fb if id(t) in mine])
            fused = {}
            for _, gid, box, s in out:  # one box per global identity (overlap views fused)
                fused.setdefault(gid, []).append((box, s))
            rows += [[f, gid, *np.mean([b for b, _ in v], 0), max(s for _, s in v)] for gid, v in fused.items()]
    pred = np.array(rows, np.float64).reshape(-1, 7)
    comm = dict(msgs_per_frame=bus.n_msgs / n_frames, kB_per_frame=bus.n_bytes / n_frames / 1024)
    return pred, comm, coord.stats


def _centre(r):
    return np.array([(r[0] + r[2]) / 2, (r[1] + r[3]) / 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/teamtrack")
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", default="runs/reid/best.pt")
    ap.add_argument("--out", default="runs/tracking")
    ap.add_argument("--views", default="side,top")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--overlap", type=float, default=0.3)
    ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    sd = torch.load(args.weights, map_location="cpu")
    trained = ReIDNet(sd["classifier.weight"].shape[0], pretrained=False)
    trained.load_state_dict(sd)
    nets = {"coop_reid": AppearanceAgent(trained.to(dev).eval(), dev),
            "coop_imagenet": AppearanceAgent(ReIDNet(2).to(dev).eval(), dev)}

    all_res, agent_logs = {}, []
    for view in args.views.split(","):
        keys = clips(args.data, view, args.split)
        if args.max_clips:
            keys = keys[:args.max_clips]
        res = {c: [] for c in CONFIGS}
        for ci, key in enumerate(keys):
            video, csv = clip_paths(args.data, view, args.split, key)
            gt = load_annotations(csv)
            dets = noisy_detections(gt, np.random.default_rng(args.seed + ci))
            n_frames = int(gt[:, 0].max())
            gate = 1.5 * float(np.median(gt[:, 5]))  # position gate scales with player size in this view
            t0 = time.time()
            embs = {k: {} for k in nets}
            for f, img in read_frames(video):
                d = dets[dets[:, 0] == f]
                if len(d):
                    for k in nets:
                        embs[k][f] = nets[k](img, d[:, 2:6])
            t_emb = time.time() - t0
            for c in CONFIGS:
                pred, comm, stats = run_config(c, view, dets, embs.get(c, {}), args.overlap, args.p_drop,
                                               args.seed, n_frames, gate)
                m = evaluate(gt, pred)
                m.update(clip=key, **comm)
                res[c].append(m)
                if c == "coop_reid":
                    agent_logs.append(dict(view=view, clip=key, **stats, **comm))
                    np.savetxt(out / f"{view}_{key}_coop_reid.txt", pred, fmt="%.2f", delimiter=",")
            print(f"[{view} {ci + 1}/{len(keys)}] {key} emb {t_emb:.0f}s | " +
                  " | ".join(f"{c}: IDF1 {res[c][-1]['IDF1']:.3f} sw {res[c][-1]['IDSW']}" for c in CONFIGS), flush=True)
        all_res[view] = res

    keys = ["MOTA", "IDF1", "Recall", "Precision", "msgs_per_frame", "kB_per_frame"]
    summary = {}
    for view, res in all_res.items():
        summary[view] = {}
        for c in CONFIGS:
            R = res[c]
            summary[view][c] = {**{k: float(np.mean([r[k] for r in R])) for k in keys},
                                **{k: float(np.sum([r[k] for r in R])) for k in ("IDSW", "FP", "FN", "Pred_IDs", "GT_IDs")}}
    json.dump(dict(args=vars(args), summary=summary, per_clip=all_res, agent_logs=agent_logs),
              open(out / "results.json", "w"), indent=2, default=float)
    with open(out / "results_table.md", "w") as fh:
        for view in summary:
            fh.write(f"\n### {view} view\n| Config | MOTA | IDF1 | ID sw. | FP | FN | Pred IDs (GT {summary[view]['single']['GT_IDs']:.0f}) | msgs/frame | kB/frame |\n|---|---|---|---|---|---|---|---|---|\n")
            for c in CONFIGS:
                s = summary[view][c]
                fh.write(f"| {c} | {s['MOTA']:.3f} | {s['IDF1']:.3f} | {s['IDSW']:.0f} | {s['FP']:.0f} | {s['FN']:.0f} | "
                         f"{s['Pred_IDs']:.0f} | {s['msgs_per_frame']:.1f} | {s['kB_per_frame']:.2f} |\n")
    print(open(out / "results_table.md").read())

    fig, ax = plt.subplots(len(summary), 3, figsize=(14, 3.6 * len(summary)), squeeze=False)
    for r, view in enumerate(summary):
        for a, k in zip(ax[r], ["IDF1", "MOTA", "IDSW"]):
            a.bar(CONFIGS, [summary[view][c][k] for c in CONFIGS], color=["#888", "#c55", "#e95", "#59c", "#2a7"])
            a.set_title(f"{view} view – {k}" + (" (total, lower is better)" if k == "IDSW" else " (mean)"))
            a.tick_params(axis="x", rotation=25); a.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "config_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
