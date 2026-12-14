"""TeamTrack (soccer_side + soccer_top) loading and preprocessing.

Each clip is 30 s, 25 FPS. The side camera (F_*) is a 6500x1000 panorama, the drone camera (D_*) looks down on
the pitch. Note: player ids are NOT consistent between the two views, and the views are not reliably synchronised
(checked in analysis/check_views.py), so they are used as two separate multi-agent scenarios.
"""
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

VIEWS = {"side": "soccer_side", "top": "soccer_top"}
PREFIX = {"side": "F_", "top": "D_"}


def load_annotations(csv_path):
    """TeamTrack CSV (3 header rows: TeamID / PlayerID / attribute) -> array [N,7]:
    frame, id, x, y, w, h, team  with id = 100*team + player. The ball is dropped."""
    lines = open(csv_path).read().splitlines()
    team, player, attr = (l.split(",")[1:] for l in lines[:3])
    data = np.genfromtxt(lines[4:], delimiter=",", dtype=np.float32)
    data = data.reshape(len(lines) - 4, -1)
    cols = {}
    for c, (t, p, a) in enumerate(zip(team, player, attr)):
        if t == "BALL":
            continue
        cols.setdefault((int(t), int(p)), {})[a] = c + 1
    rows = []
    for (t, p), c in cols.items():
        x, y, w, h = (data[:, c[k]] for k in ("bb_left", "bb_top", "bb_width", "bb_height"))
        ok = ~np.isnan(x) & (w > 1) & (h > 1)
        f = data[ok, 0]
        rows.append(np.stack([f, np.full_like(f, 100 * t + p), x[ok], y[ok], w[ok], h[ok], np.full_like(f, t)], 1))
    a = np.concatenate(rows) if rows else np.zeros((0, 7), np.float32)
    return a[np.argsort(a[:, 0], kind="stable")]


def clips(root, view, split):
    d = Path(root) / VIEWS[view] / split
    return sorted(p.stem[len(PREFIX[view]):] for p in (d / "annotations").glob("*.csv")
                  if (d / "videos" / (p.stem + ".mp4")).exists())


def clip_paths(root, view, split, key):
    d = Path(root) / VIEWS[view] / split
    name = PREFIX[view] + key
    return d / "videos" / f"{name}.mp4", d / "annotations" / f"{name}.csv"


def read_frames(video, every=1):
    cap = cv2.VideoCapture(str(video))
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        f += 1
        if (f - 1) % every == 0:
            yield f, img
    cap.release()


def foot_points(boxes):
    """Bottom-centre of each box: the image point that touches the pitch plane."""
    return np.stack([boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3]], 1)


# ---------------------------------------------------------------- Re-ID crops
def crop(img, box, size=(64, 128)):
    H, W = img.shape[:2]
    x, y, w, h = box
    x0, y0 = int(max(x, 0)), int(max(y, 0))
    x1, y1 = int(min(x + w, W)), int(min(y + h, H))
    c = img[y0:max(y1, y0 + 2), x0:max(x1, x0 + 2)]
    return cv2.resize(c, size)


def build_reid_cache(root, split, out_dir, every=10):
    """Cut GT crops from BOTH views (side + drone). TeamTrack ids are not shared between views, so the
    identity label is (view, clip, player); the one network still learns from both camera angles."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for view in VIEWS:
        for key in clips(root, view, split):
            video, csv = clip_paths(root, view, split, key)
            gt = load_annotations(csv)
            for f, img in read_frames(video, every):
                for _, pid, x, y, w, h, _ in gt[gt[:, 0] == f]:
                    if w < 4 or h < 8:
                        continue
                    name = f"{view}_{key}_{int(pid)}_{f:04d}.jpg"
                    cv2.imwrite(str(out_dir / name), crop(img, (x, y, w, h)))
                    index.append((name, f"{view}_{key}_{int(pid)}", view, key))
    with open(out_dir / "index.csv", "w") as fh:
        fh.writelines(",".join(r) + "\n" for r in index)
    return index


def read_reid_index(cache_dir):
    return [l.strip().split(",") for l in open(Path(cache_dir) / "index.csv")]


class ReIDCrops(Dataset):
    def __init__(self, cache_dir, rows, pid_map, transform):
        self.dir, self.rows, self.t = Path(cache_dir), rows, transform
        self.labels = [pid_map[r[1]] for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(str(self.dir / self.rows[i][0])), cv2.COLOR_BGR2RGB)
        return self.t(img), self.labels[i]


class PKSampler(Sampler):
    """P identities x K crops per batch -> every batch has positives for the triplet loss."""

    def __init__(self, labels, p=16, k=4, batches=300):
        self.p, self.k, self.batches = p, k, batches
        self.pool = {}
        for i, l in enumerate(labels):
            self.pool.setdefault(l, []).append(i)
        self.ids = list(self.pool)

    def __iter__(self):
        for _ in range(self.batches):
            for pid in random.sample(self.ids, self.p):
                yield from random.choices(self.pool[pid], k=self.k)

    def __len__(self):
        return self.batches * self.p * self.k


def to_tensor_crop(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    return torch.from_numpy(img.transpose(2, 0, 1)).float()
