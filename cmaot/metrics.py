"""CLEAR-MOT (MOTA, ID switches) and IDF1, implemented directly (IoU >= 0.5 match criterion)."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracker import iou_matrix


def evaluate(gt, pred, thr=0.5):
    """gt, pred: arrays [N, >=6] with frame, id, x, y, w, h."""
    frames = np.union1d(gt[:, 0], pred[:, 0]).astype(int)
    g_by = {f: gt[gt[:, 0] == f] for f in frames}
    p_by = {f: pred[pred[:, 0] == f] for f in frames}
    tp = fp = fn = idsw = 0
    last = {}  # gt id -> pred id it was last matched to
    pair_count = {}
    for f in frames:
        g, p = g_by[f], p_by[f]
        if len(g) == 0:
            fp += len(p); continue
        if len(p) == 0:
            fn += len(g); continue
        iou = iou_matrix(g[:, 2:6], p[:, 2:6])
        for i, j in zip(*np.where(iou >= thr)):  # IDF1 co-occurrence counts
            k = (int(g[i, 1]), int(p[j, 1]))
            pair_count[k] = pair_count.get(k, 0) + 1
        # CLEAR-MOT: prefer keeping previous correspondences
        cost = 1 - iou
        for i in range(len(g)):
            pj = np.where(p[:, 1] == last.get(int(g[i, 1]), -1))[0]
            if len(pj) and iou[i, pj[0]] >= thr:
                cost[i, pj[0]] -= 10
        r, c = linear_sum_assignment(cost)
        m = [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]
        for i, j in m:
            gid, pid = int(g[i, 1]), int(p[j, 1])
            if gid in last and last[gid] != pid:
                idsw += 1
            last[gid] = pid
        tp += len(m); fp += len(p) - len(m); fn += len(g) - len(m)
    n_gt = len(gt)
    gids = sorted({int(x) for x in gt[:, 1]}); pids = sorted({int(x) for x in pred[:, 1]})
    gi, pi = {g: i for i, g in enumerate(gids)}, {p: i for i, p in enumerate(pids)}
    M = np.zeros((len(gids), len(pids)))
    for (g, p), n in pair_count.items():
        M[gi[g], pi[p]] = n
    r, c = linear_sum_assignment(-M) if M.size else ([], [])
    idtp = M[r, c].sum() if M.size else 0
    idf1 = 2 * idtp / max(n_gt + len(pred), 1)
    return dict(MOTA=1 - (fn + fp + idsw) / max(n_gt, 1), IDF1=idf1, IDSW=idsw, FP=fp, FN=fn,
                Recall=tp / max(n_gt, 1), Precision=tp / max(tp + fp, 1), GT_IDs=len(gids), Pred_IDs=len(pids))


if __name__ == "__main__":  # self-check
    gt = np.array([[1, 1, 0, 0, 10, 10], [2, 1, 1, 0, 10, 10], [3, 1, 2, 0, 10, 10]], float)
    perfect = evaluate(gt, gt.copy())
    assert perfect["MOTA"] == 1 and perfect["IDF1"] == 1 and perfect["IDSW"] == 0
    sw = gt.copy(); sw[2, 1] = 7
    r = evaluate(gt, sw)
    assert r["IDSW"] == 1 and abs(r["IDF1"] - 2 * 2 / 6) < 1e-9, r
    print("metrics OK")
