# Computer-Vision-Project
Developing a multi-agentic system to correctly analyze football players and identify them from different camera angles.

## CMAOT – Cooperative Multi-Agent Object Tracking for Football (Milestone 2)

**Results, logs, plots and the interim report are in [`results/`](results/README.md).**

Camera (area) agents track players in their own region of a view. A shared appearance agent (a Re-ID network
trained in PyTorch) embeds each player. A coordinator agent links tracks across agents with the Hungarian
algorithm on position + appearance, fixes ID swaps, and sends global IDs back to the agents.

## Dataset
We use **TeamTrack** (Scott et al., CVPRW 2024), downloaded from Kaggle:
https://www.kaggle.com/datasets/atomscott/teamtrack (dataset `atomscott/teamtrack`).

Only the soccer part is used, from the `teamtrack/` folder of that dataset (videos + annotation CSVs, ~2.4 GB):
- `soccer_side`: side panorama, 6500×1000, 25 FPS (46 / 10 / 10 train / val / test clips)
- `soccer_top`: drone view, 3840×2160, 29.97 FPS (42 / 9 / 9 clips)

Citation: A. Scott, I. Uchida, N. Ding, R. Umemoto, R. Bunker, R. Kobayashi, T. Koyama, M. Onishi, Y. Kameda,
K. Fujii, "TeamTrack: A Dataset for Multi-Sport Multi-Object Tracking in Full-pitch Videos", CVPR Workshops 2024.

The two views do not share player IDs and are not reliably synchronised (`analysis/check_views.py`), so each
view is its own multi-agent scenario: side = 4 overlapping strips, drone = 2×2 grid, 30% overlap, and each agent
misses 10% of its detections.

## Setup
```
py -3.12 -m pip install -r requirements.txt
# download from Kaggle (needs a Kaggle account + API token in ~/.kaggle/kaggle.json), then put
# teamtrack/soccer_side and teamtrack/soccer_top in data/teamtrack/ (-> data/teamtrack/soccer_side/train/...)
```

## Run (in order)
```
py -3.12 analysis/check_views.py                 # side/drone consistency check -> analysis/view_check.json
py -3.12 train_reid.py                           # Re-ID training -> runs/reid/{best.pt,train_log.csv,training_curves.png}
py -3.12 train_reid.py --loss ce --epochs 10 --patience 99 --out runs/reid_ablation/ce   # loss ablation (also: triplet, both)
py -3.12 run_tracking.py                         # 5 configurations on the test split -> runs/tracking/
py -3.12 run_tracking.py --p-drop 0.4 --max-clips 4 --out runs/tracking_stress   # stress test
py -3.12 visualize.py                            # qualitative figure
py -3.12 make_report.py                          # report/Milestone2_Interim_Report.{docx,pdf}
py -3.12 -m pytest tests                         # synthetic multi-agent test
```

## Layout
| Path | What |
|---|---|
| `cmaot/data.py` | TeamTrack loading, Re-ID crop cache, PK sampler |
| `cmaot/reid_model.py` | ResNet-18 BNNeck Re-ID net, batch-hard triplet loss |
| `cmaot/tracker.py` | Local ByteTrack-style tracker used by each camera agent |
| `cmaot/agents.py` | AppearanceAgent, CameraAgent, CoordinatorAgent, MessageBus |
| `cmaot/metrics.py` | MOTA, IDF1, ID switches |
| `train_reid.py` | Training pipeline |
| `run_tracking.py` | single / independent / coop_pos / coop_imagenet / coop_reid comparison |
