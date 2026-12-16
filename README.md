# Computer-Vision-Project
Cooperative multi-agent football player tracking across two camera views (side + top). DS14458, Milestone 2.

![demo](results/demo_frame.jpg)

## The agents
| Agent | Does | Its LLM (qwen2.5:7b) decides |
|---|---|---|
| Side camera agent | Detects players in the side view with its own trained YOLO11n | How strict its detector is |
| Top camera agent | Detects players in the drone view with its own trained YOLO11n | How strict its detector is |
| Coordinator agent | Aligns the views (automatic homography), gives each player one number in both views (Hungarian algorithm), recovers hidden players from the top view | How far apart a match may be |

Every ~4 seconds the agents reason and message each other. See [results/agent_messages.json](results/agent_messages.json).

## Results (3 test clips)
| | |
|---|---|
| Side detector / top detector, mAP50 | 0.945 / 0.793 |
| Correct player IDs across the two views | 97.5% / 98.9% / 98.8% |
| How often a player's number changes | 0.4% / 1.0% / 0.6% |
| Homography median error (fully automatic) | 11.4 / 7.6 / 7.4 px |

- Demo video: [results/demo.mp4](results/demo.mp4)
- Interim report: [results/report/Milestone2_Interim_Report.pdf](results/report/Milestone2_Interim_Report.pdf)
- Training logs and plots: [results/side](results/side), [results/top](results/top)

## Run it
1. Download [TeamTrack from Kaggle](https://www.kaggle.com/datasets/atomscott/teamtrack) (Scott et al., CVPR Workshops 2024) and put `soccer_side` and `soccer_top` inside `data/teamtrack/`.
2. Install [Ollama](https://ollama.com) and the LLM: `ollama pull qwen2.5:7b-instruct`
3. Then:
```
pip install -r requirements.txt
python main.py run     # uses the trained models in results/
python main.py train   # only if you want to retrain the two detectors
```
All code is in [main.py](main.py). Every setting is at the top of the file, with its meaning.
