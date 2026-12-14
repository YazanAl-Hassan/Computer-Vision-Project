"""Synthetic end-to-end check: players running across the area agents of the side panorama.
Cooperation must cut identity switches compared with independent agents."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmaot.metrics import evaluate  # noqa: E402
from run_tracking import run_config  # noqa: E402


def synthetic(n=12, T=300, W=6500, seed=0):
    rng = np.random.default_rng(seed)
    start = rng.uniform(100, W - 100, n)
    vx = rng.choice([-1, 1], n) * rng.uniform(8, 20, n)
    y = rng.uniform(300, 900, n)
    app = rng.normal(size=(n, 256))
    app /= np.linalg.norm(app, axis=1, keepdims=True)
    gt, embs = [], {}
    L = W - 60
    for f in range(1, T + 1):
        x = np.abs((start + vx * f) % (2 * L) - L)  # bounce off the touchlines
        e = app + rng.normal(0, 0.03, app.shape)
        embs[f] = e / np.linalg.norm(e, axis=1, keepdims=True)
        gt += [[f, i + 1, x[i], y[i], 22, 40, 0.9] for i in range(n)]
    return np.array(gt), embs, T


def test_cooperation_reduces_id_switches():
    gt, embs, T = synthetic()
    res = {}
    for c in ["single", "independent", "coop_pos", "coop_reid"]:
        pred, _, _ = run_config(c, "side", gt, embs, 0.3, 0.1, 0, T, gate=60)
        res[c] = evaluate(gt, pred)
    assert res["coop_reid"]["IDSW"] < res["independent"]["IDSW"], res
    assert res["coop_reid"]["IDF1"] > res["independent"]["IDF1"], res
    return res


if __name__ == "__main__":
    for k, v in test_cooperation_reduces_id_switches().items():
        print(k, {m: round(float(v[m]), 3) for m in ("MOTA", "IDF1", "IDSW", "FP", "FN")})
