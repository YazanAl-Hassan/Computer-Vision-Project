# Milestone 2 results

Cooperative Multi-Agent Object Tracking (CMAOT) on TeamTrack soccer. Interim report:
[report/Milestone2_Interim_Report.pdf](report/Milestone2_Interim_Report.pdf); method summary:
[report/Methods_and_Pipeline.pdf](report/Methods_and_Pipeline.pdf).

## 1. Re-ID training (PyTorch)
ResNet-18 + BNNeck, ID cross-entropy + batch-hard triplet, AdamW, warm-up + cosine, mixed precision, 25 epochs
(~16 min, RTX 4060). Trained on crops from both the side and drone views.

| | ImageNet init (epoch 0) | Best (epoch 25) |
|---|---|---|
| Validation mAP | 0.232 | **0.605** |
| Validation rank-1 | 0.454 | **0.814** |

![training curves](training/training_curves.png)

Loss ablation (same 10-epoch schedule): cross-entropy only **0.520** mAP, triplet only 0.299,
both 0.468. Cross-entropy alone wins; see the report (Section 4) for why.

![loss ablation](training/loss_ablation/loss_ablation.png)

Logs: [train_log.csv](training/train_log.csv), [train_stdout.log](training/train_stdout.log),
[loss_ablation/](training/loss_ablation/). Weights: [model/reid_best.pt](model/reid_best.pt).

## 2. Multi-agent tracking (test split)
Side panorama: 4 overlapping strip agents (10 clips). Drone view: 2×2 agents (9 clips). 30% overlap, each agent
misses 10% of its detections. MOTA/IDF1 are means over clips, ID switches are totals.

| Configuration | Side MOTA | Side IDF1 | Side ID sw. | Drone MOTA | Drone IDF1 | Drone ID sw. |
|---|---|---|---|---|---|---|
| Single agent, whole view (reference) | 0.855 | 0.848 | 194 | 0.897 | 0.945 | 1 |
| Independent area agents (no communication) | 0.834 | 0.759 | 8582 | 0.849 | 0.704 | 18648 |
| Cooperative, position only | 0.872 | 0.867 | 622 | 0.946 | 0.972 | 55 |
| Cooperative, position + ImageNet appearance | 0.872 | 0.867 | 622 | 0.948 | 0.973 | 48 |
| **Cooperative, position + trained Re-ID (ours)** | 0.872 | 0.867 | 622 | 0.948 | 0.973 | 48 |

![comparison](tracking/config_comparison.png)

![qualitative](tracking/qualitative.png)

Stress test, 40% per-agent miss rate, first 4 test clips per view:

| Configuration | Side MOTA | Side IDF1 | Side ID sw. | Drone MOTA | Drone IDF1 | Drone ID sw. |
|---|---|---|---|---|---|---|
| Single agent, whole view (reference) | 0.582 | 0.659 | 135 | 0.608 | 0.754 | 2 |
| Independent area agents (no communication) | 0.538 | 0.572 | 8511 | 0.542 | 0.540 | 15235 |
| Cooperative, position only | 0.548 | 0.647 | 1216 | 0.730 | 0.843 | 75 |
| Cooperative, position + ImageNet appearance | 0.553 | 0.647 | 1114 | 0.730 | 0.843 | 75 |
| **Cooperative, position + trained Re-ID (ours)** | 0.557 | 0.647 | 1161 | 0.730 | 0.843 | 75 |

## 3. Why the side and drone views are not fused
[analysis/view_check.json](analysis/view_check.json): player IDs are not shared between the views (homography error
with matching IDs is no lower than with shuffled IDs), and the views are not reliably synchronised (team-motion
correlation at lag 0 per test clip: -0.80, -0.93, +0.93, -0.09).

## Reproduce
See the main [README](../README.md). All numbers here come from `run_tracking.py`, `train_reid.py` and
`analysis/check_views.py`.
