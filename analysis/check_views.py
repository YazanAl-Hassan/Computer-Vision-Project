"""Evidence for the design decision: can TeamTrack's side and drone views be fused as two cameras?

Test 1 (shared ids): fit a side->drone homography on foot points paired by player id, per frame, and compare the
          error with randomly shuffled ids. Shared ids would give a much lower error than shuffled ids.
Test 2 (synchronisation): correlate each team's mean horizontal position over the clip in both views
          (id-free). Synchronised, fixed cameras would give a strong, same-sign correlation at lag 0 on every clip.
Writes analysis/view_check.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmaot.data import clip_paths, clips, foot_points, load_annotations  # noqa: E402

ROOT = "data/teamtrack"
SIDE_FPS, TOP_FPS = 25.0, 29.97


def pts(a, f):
    b = a[a[:, 0] == f]
    return {int(i): p for i, p in zip(b[:, 1], foot_points(b[:, 2:6]))}


def h_err(P, Q):
    H, _ = cv2.findHomography(np.float32(P), np.float32(Q), 0)
    return float(np.median(np.linalg.norm(cv2.perspectiveTransform(np.float32(P)[:, None], H)[:, 0] - Q, axis=1)))


def main():
    rng = np.random.default_rng(0)
    keys = sorted(set(clips(ROOT, "side", "test")) & set(clips(ROOT, "top", "test")))
    report = []
    for key in keys:
        s = load_annotations(clip_paths(ROOT, "side", "test", key)[1])
        t = load_annotations(clip_paths(ROOT, "top", "test", key)[1])
        same, shuf = [], []
        for f in range(1, 750, 50):
            ps, pt = pts(s, f), pts(t, int(round((f - 1) * TOP_FPS / SIDE_FPS)) + 1)
            ids = sorted(ps.keys() & pt.keys())
            P, Q = np.array([ps[i] for i in ids]), np.array([pt[i] for i in ids])
            same.append(h_err(P, Q)); shuf.append(h_err(P, Q[rng.permutation(len(Q))]))
        ts = np.arange(0, 29.9, 0.2)
        corr = []
        for team in (0, 1):
            S = [foot_points(s[(s[:, 0] == int(round(x * SIDE_FPS)) + 1) & (s[:, 6] == team), 2:6])[:, 0].mean() for x in ts]
            T = [foot_points(t[(t[:, 0] == int(round(x * TOP_FPS)) + 1) & (t[:, 6] == team), 2:6])[:, 0].mean() for x in ts]
            corr.append(float(np.corrcoef(S, T)[0, 1]))
        row = dict(clip=key, homography_err_same_ids=float(np.median(same)),
                   homography_err_shuffled_ids=float(np.median(shuf)), team_motion_corr_lag0=corr)
        report.append(row)
        print(row)
    Path("analysis").mkdir(exist_ok=True)
    json.dump(report, open("analysis/view_check.json", "w"), indent=2)


if __name__ == "__main__":
    main()
