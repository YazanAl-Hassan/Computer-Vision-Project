"""Qualitative figure: area agents' regions + global identities from the coordinator, side and drone views."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cmaot.data import clip_paths, clips, read_frames
from run_tracking import regions

TINTS = [(255, 80, 80), (80, 220, 80), (80, 80, 255), (230, 200, 60)]


def color(i):
    rng = np.random.default_rng(int(i) * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def render(view, key, frame, args):
    video, _ = clip_paths(args.data, view, args.split, key)
    img = next(im for f, im in read_frames(video) if f == frame)
    pred = np.loadtxt(Path(args.pred_dir) / f"{view}_{key}_coop_reid.txt", delimiter=",", ndmin=2)
    over = img.copy()
    for (x0, y0, x1, y1), c in zip(regions(view, args.overlap), TINTS):
        cv2.rectangle(over, (int(x0), int(y0)), (int(x1), int(y1)), c, -1)
    img = cv2.addWeighted(over, 0.15, img, 0.85, 0)
    s = 2 if view == "side" else 3
    for _, gid, x, y, w, h, _ in pred[pred[:, 0] == frame]:
        c = color(gid)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), c, s)
        cv2.putText(img, str(int(gid)), (int(x), int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, c, s)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/teamtrack")
    ap.add_argument("--split", default="test")
    ap.add_argument("--pred-dir", default="runs/tracking")
    ap.add_argument("--frame", type=int, default=300)
    ap.add_argument("--overlap", type=float, default=0.3)
    ap.add_argument("--out", default="runs/tracking/qualitative.png")
    args = ap.parse_args()
    side = render("side", clips(args.data, "side", args.split)[0], args.frame, args)
    top = render("top", clips(args.data, "top", args.split)[0], args.frame, args)
    side = side[250:850]  # crop sky / foreground: the pitch band of the panorama
    zoom = side[100:450, 2300:4700]  # where the players are in this frame
    fig, ax = plt.subplots(3, 1, figsize=(12, 11), gridspec_kw=dict(height_ratios=[600 / 6500, 350 / 2400, 2160 / 3840]))
    ax[0].imshow(side); ax[0].set_title("Side panorama: 4 area agents (tinted strips)")
    ax[1].imshow(zoom); ax[1].set_title("Side panorama, zoom: labels = global IDs from the coordinator")
    ax[2].imshow(top); ax[2].set_title("Drone view: 2x2 area agents, labels = global IDs")
    for a in ax:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
