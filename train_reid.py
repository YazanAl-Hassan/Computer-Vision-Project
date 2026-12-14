"""PyTorch training pipeline for the shared appearance agent (Re-ID embedding).

Strategy: ImageNet-pretrained ResNet-18, PK batches, ID cross-entropy (label smoothing) + batch-hard
triplet loss, AdamW, linear warm-up + cosine decay, mixed precision, early stopping on validation mAP.
Data: TeamTrack soccer, side panorama + drone view. Train on the official train split, validate on the official
val split (different minutes of the match), retrieval within each clip.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader

from cmaot.data import PKSampler, ReIDCrops, build_reid_cache, read_reid_index
from cmaot.reid_model import ReIDNet, batch_hard_triplet


def retrieval_metrics(emb, labels, groups):
    """Rank-1 and mAP; a query is matched only against crops of *other* frames of the same sequence."""
    emb = torch.as_tensor(emb)
    sim = emb @ emb.T
    labels, groups = np.asarray(labels), np.asarray(groups)
    r1, aps = [], []
    for q in range(len(labels)):
        mask = (groups == groups[q])
        mask[q] = False
        s, y = sim[q].numpy()[mask], (labels[mask] == labels[q])
        if y.sum() == 0:
            continue
        order = np.argsort(-s)
        y = y[order]
        r1.append(float(y[0]))
        hits = np.cumsum(y)
        aps.append(float((hits[y] / (np.nonzero(y)[0] + 1)).mean()))
    return float(np.mean(r1)), float(np.mean(aps))


@torch.no_grad()
def embed(model, loader, dev):
    model.eval()
    out = []
    for x, _ in loader:
        out.append(model(x.to(dev)).float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/teamtrack")
    ap.add_argument("--cache", default="data/reid_cache")
    ap.add_argument("--out", default="runs/reid")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--every", type=int, default=25, help="crop every n-th frame")
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", choices=["both", "ce", "triplet"], default="both", help="loss ablation")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        if not (Path(args.cache) / split / "index.csv").exists():
            print(f"building Re-ID crop cache ({split}) ...", flush=True)
            build_reid_cache(args.data, split, Path(args.cache) / split, every=args.every)
    tr = read_reid_index(Path(args.cache) / "train")
    va = read_reid_index(Path(args.cache) / "val")
    pid_tr = {p: i for i, p in enumerate(sorted({r[1] for r in tr}))}
    pid_va = {p: i for i, p in enumerate(sorted({r[1] for r in va}))}
    print(f"train: {len(tr)} crops / {len(pid_tr)} ids | val: {len(va)} crops / {len(pid_va)} ids")

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    t_train = T.Compose([T.ToPILImage(), T.Resize((128, 64)), T.RandomHorizontalFlip(),
                         T.Pad(6), T.RandomCrop((128, 64)), T.ColorJitter(0.2, 0.2, 0.1), T.ToTensor(), norm,
                         T.RandomErasing(p=0.5)])
    t_test = T.Compose([T.ToPILImage(), T.Resize((128, 64)), T.ToTensor(), norm])
    ds_tr = ReIDCrops(Path(args.cache) / "train", tr, pid_tr, t_train)
    ds_va = ReIDCrops(Path(args.cache) / "val", va, pid_va, t_test)
    dl_tr = DataLoader(ds_tr, batch_size=args.p * args.k, sampler=PKSampler(ds_tr.labels, args.p, args.k),
                       num_workers=4, drop_last=True, pin_memory=True, persistent_workers=True)
    dl_va = DataLoader(ds_va, batch_size=256, num_workers=4)

    model = ReIDNet(len(pid_tr)).to(dev)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(dl_tr)
    warm = len(dl_tr) * 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    # epoch-0 = ImageNet features only, i.e. the "untrained" appearance baseline
    va_groups = [r[2] + r[3] for r in va]  # retrieval within one clip of one view
    r1, mAP = retrieval_metrics(embed(model, dl_va, dev), ds_va.labels, va_groups)
    log = [dict(epoch=0, loss=float("nan"), ce=float("nan"), tri=float("nan"), acc=float("nan"),
                val_rank1=r1, val_mAP=mAP, lr=0.0, sec=0.0)]
    print(f"epoch 0 (ImageNet init) rank1={r1:.3f} mAP={mAP:.3f}")
    best, bad = mAP, 0
    torch.save(model.state_dict(), out / "best.pt")

    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time()
        s_loss = s_ce = s_tri = s_acc = n = 0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev, enabled=dev == "cuda"):
                feat, logits = model(x)
                l_ce = ce(logits, y)
                l_tri = batch_hard_triplet(feat.float(), y)
                loss = {"both": l_ce + l_tri, "ce": l_ce, "triplet": l_tri}[args.loss]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            s_loss += loss.item(); s_ce += l_ce.item(); s_tri += l_tri.item()
            s_acc += (logits.argmax(1) == y).float().mean().item(); n += 1
        r1, mAP = retrieval_metrics(embed(model, dl_va, dev), ds_va.labels, va_groups)
        row = dict(epoch=ep, loss=s_loss / n, ce=s_ce / n, tri=s_tri / n, acc=s_acc / n,
                   val_rank1=r1, val_mAP=mAP, lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
        log.append(row)
        print(json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
        if mAP > best:
            best, bad = mAP, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {ep}")
                break

    with open(out / "train_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    json.dump(dict(vars(args), best_val_mAP=best, n_train_ids=len(pid_tr), n_val_ids=len(pid_va),
                   n_train_crops=len(tr), n_val_crops=len(va),
                   crops_per_view={v: sum(r[2] == v for r in tr) for v in ("side", "top")}),
              open(out / "summary.json", "w"), indent=2)

    ep = [r["epoch"] for r in log]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(ep[1:], [r["loss"] for r in log[1:]], label="total")
    ax[0].plot(ep[1:], [r["ce"] for r in log[1:]], label="ID cross-entropy")
    ax[0].plot(ep[1:], [r["tri"] for r in log[1:]], label="triplet")
    ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [r["val_mAP"] for r in log], "o-", label="val mAP")
    ax[1].plot(ep, [r["val_rank1"] for r in log], "s-", label="val rank-1")
    ax[1].set_title("Validation retrieval (val split)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    ax[2].plot(ep[1:], [r["lr"] for r in log[1:]]); ax[2].set_title("Learning rate"); ax[2].set_xlabel("epoch")
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=150)
    print("best val mAP", best)


if __name__ == "__main__":
    main()
