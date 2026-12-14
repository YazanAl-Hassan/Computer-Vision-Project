"""Builds the Milestone 2 interim report (DOCX, and PDF through Word if available) from the run outputs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

R = Path("runs")
OUT = Path("report"); OUT.mkdir(exist_ok=True)
NAMES = {"single": "Single agent, whole view (reference)", "independent": "Independent area agents (no communication)",
         "coop_pos": "Cooperative, position only", "coop_imagenet": "Cooperative, pos. + ImageNet appearance",
         "coop_reid": "Cooperative, pos. + trained Re-ID (ours)"}


def architecture_figure(path):
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#333"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x0, y0, x1, y1, txt="", c="#333"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=c, lw=1.3))
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.08, txt, fontsize=7, ha="center", color=c)

    box(0.1, 3.6, 1.8, 0.8, "Frame t\n+ detections", "#eee")
    box(0.1, 1.9, 1.8, 0.9, "Appearance agent\n(Re-ID ResNet-18,\ntrained, PyTorch)", "#d9ead3")
    for i, y in enumerate([3.5, 2.2, 0.9]):
        box(3.0, y, 2.2, 0.85, f"Camera (area) agent {i + 1 if i < 2 else 'N'}\nown region + local\ntracker", "#cfe2f3")
        arrow(1.9, 4.0, 3.0, y + 0.42)
        arrow(1.9, 2.35, 3.0, y + 0.3, c="#38761d")
        arrow(5.2, y + 0.5, 6.4, 2.45, "msg: id, position, score, emb" if i == 0 else "")
        arrow(6.4, 2.2, 5.2, y + 0.25, "feedback: global id" if i == 2 else "", c="#b45f06")
    box(6.4, 1.7, 1.9, 1.4, "Coordinator agent\nHungarian on\nposition + appearance\nhand-over, recovery,\nswap correction", "#fce5cd")
    arrow(8.3, 2.4, 8.9, 2.4)
    box(8.9, 1.9, 1.0, 1.0, "Global\ntracks", "#eee")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def table(doc, header, rows, size=8.5):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Light Grid Accent 1"
    for c, h in zip(t.rows[0].cells, header):
        c.text = h
    for r in rows:
        for c, v in zip(t.add_row().cells, r):
            c.text = str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)
    return t


def caption(doc, text):
    p = doc.add_paragraph(text); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        r.font.size = Pt(9); r.italic = True


def main():
    arch = OUT / "architecture.png"; architecture_figure(arch)
    log = list(csv.DictReader(open(R / "reid/train_log.csv")))
    rs = json.load(open(R / "reid/summary.json"))
    tr = json.load(open(R / "tracking/results.json"))
    vc = json.load(open("analysis/view_check.json"))
    S, A = tr["summary"], tr["args"]
    first, best = log[0], max(log, key=lambda r: float(r["val_mAP"]))
    last = log[-1]
    lg = tr["agent_logs"]
    tot = {k: sum(a[k] for a in lg) for k in ("cross_camera", "recovered", "new", "swaps_fixed")}
    n_clips = {v: len(tr["per_clip"][v]["coop_reid"]) for v in S}

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2)
    h = doc.add_heading("Cooperative Multi-Agent Object Tracking for Football Match Analysis", 0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph("Milestone 2 – Model Design & Implementation (Interim Report)\n"
                          "DS14458 Computer Vision – Option B: Multi-Agent AI in Computer Vision\n"
                          "Yazan Al-Hassan, Baraa Zepen, Mohammed Salman, Omar Emad")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("1. Summary", 1)
    doc.add_paragraph(
        "We implemented the Cooperative Multi-Agent Object Tracking (CMAOT) system proposed in Milestone 1. "
        "Camera agents each track the players in their own region of the view. A shared appearance agent "
        "provides identity embeddings from a Re-ID network that we trained in PyTorch. A coordinator agent "
        "associates tracks across agents with the Hungarian algorithm on appearance and calibrated position, "
        "and sends global identities back to the camera agents. On the TeamTrack test split, cooperation raises "
        f"IDF1 from {S['side']['independent']['IDF1']:.3f} to {S['side']['coop_reid']['IDF1']:.3f} on the side "
        f"panorama and from {S['top']['independent']['IDF1']:.3f} to {S['top']['coop_reid']['IDF1']:.3f} on the "
        "drone view, compared with agents that do not communicate. Training the Re-ID network raised validation mAP from "
        f"{float(first['val_mAP']):.3f} (ImageNet features) to {float(best['val_mAP']):.3f}.")

    doc.add_heading("2. Data and change since Milestone 1", 1)
    doc.add_paragraph(
        "Milestone 1 proposed SoccerNet-Tracking. SoccerNet only contains the single broadcast camera, while our "
        "method needs several cameras. We therefore moved to TeamTrack (Scott et al., 2024), which films the same "
        "football match (University of Tsukuba, 20 Feb 2022) from two angles: a side panorama (6500×1000 px, "
        "25 FPS) and a drone looking down on the pitch (3840×2160 px, 29.97 FPS). Clips are 30 s long and "
        f"annotated in MOT style with team and player ids. We use the official splits: side view "
        f"46/10/10 clips (train/val/test) and drone view 42/9/9 clips. The ball is excluded.")
    doc.add_paragraph(
        "Before fusing the two angles directly we checked whether they can act as two calibrated, synchronised "
        "cameras (analysis/check_views.py, Table 1). They cannot. (1) Player ids are not shared between the views: "
        "fitting a side→drone homography on players paired by id gives no lower error than with randomly "
        "shuffled ids. (2) The views are not reliably synchronised or fixed: the correlation of each team's "
        "movement between the views changes sign between clips (the drone turned around) and is near zero on "
        "one clip. The drone also drifts during clips. Cross-view association could therefore not be evaluated "
        "against ground truth.")
    table(doc, ["Test clip (s)", "Homography error, same ids (px)", "… shuffled ids (px)",
                "Team-motion corr. at lag 0 (team 0 / team 1)"],
          [[r["clip"].split("_", 2)[2].replace("_", "–"), f"{r['homography_err_same_ids']:.0f}",
            f"{r['homography_err_shuffled_ids']:.0f}",
            f"{r['team_motion_corr_lag0'][0]:+.2f} / {r['team_motion_corr_lag0'][1]:+.2f}"] for r in vc])
    caption(doc, "Table 1 – Side/drone consistency check on the four moments both cameras cover.")
    doc.add_paragraph(
        "We therefore use each angle as its own multi-agent scenario. Each view is covered by several "
        "overlapping area cameras (the area agents named in Milestone 1). The 6500-px side panorama, about as "
        "wide as four HD cameras, is split into 4 vertical strips. The drone image is split into a 2×2 grid. "
        f"Neighbouring regions overlap by {int(A['overlap'] * 100)}%. Each agent "
        f"also misses each detection with probability {A['p_drop']}, to simulate camera-specific occlusion. "
        "Ids are consistent within a view, so every result below is measured against real ground truth. "
        "Detections in this milestone are ground-truth boxes with jitter (σ = 4% of box height) and random "
        "confidences, which isolates the multi-agent association problem.")

    doc.add_heading("3. Model architecture and agent design", 1)
    doc.add_picture(str(arch), width=Cm(13.5))
    caption(doc, "Figure 1 – CMAOT agents and their communication channels.")
    doc.add_heading("3.1 Agent roles", 2)
    for t in [
        "Appearance agent: ResNet-18 (ImageNet initialised) with last-stride 1, average + max pooling, a 256-d "
        "embedding and a BNNeck. It returns L2-normalised embeddings, and all camera agents share it.",
        "Camera (area) agent: keeps only the players whose foot point lies in its region and tracks them in its "
        "own coordinates with a ByteTrack-style tracker. That tracker uses constant-velocity prediction, then "
        "two-stage Hungarian matching (high-confidence boxes first, then low-confidence ones) and a 30-frame "
        "buffer. The matching cost is the better of IoU and a centre-distance similarity, because side-view "
        "players are only about 20×40 px and can move more than their own width per frame. The agent's "
        "calibration (region offset) maps tracks to shared view coordinates.",
        "Coordinator agent: keeps a gallery of global identities (position, velocity, EMA embedding, last seen "
        "frame) and decides which local tracks are the same player.",
    ]:
        doc.add_paragraph(t, style="List Bullet")
    doc.add_heading("3.2 Communication and coordination", 2)
    doc.add_paragraph("Every frame, each camera agent publishes one compact message per track: agent id, local id, "
                      "foot point in shared coordinates, box, score and a 256-d fp16 embedding (about 0.5 kB). "
                      "The coordinator then runs four steps:")
    for t in [
        "Swap correction: if two agents report the same global id at clearly different positions (more than 2× "
        "the gate), the less reliable report is unbound and re-associated. This catches local ID swaps.",
        "Grouping: messages that already carry a global id are grouped by it, which merges the views of a player "
        "standing in an overlap zone.",
        "Association: new local tracks are matched agent by agent with the Hungarian algorithm. The cost is "
        "C = 0.6·C_pos + 0.4·C_app, with C_app = 1 − cosine similarity. C_pos is the foot-point distance divided "
        "by a gate of 1.5× the median player height. For an identity another agent sees in the same frame, this "
        "is a hand-over. For a lost identity, the distance is to its motion-predicted position and the gate "
        "widens with time lost: a recovery. Pairs with C ≥ 1 are rejected, and unmatched tracks start new "
        "identities.",
        "Feedback: the global id is returned to the owning agent and stored on its local track, so stable tracks "
        "skip association in later frames.",
    ]:
        doc.add_paragraph(t, style="List Number")
    doc.add_heading("3.3 Justification", 2)
    doc.add_paragraph(
        "Tracking stays local to each agent and only compact track messages are exchanged, never images. The "
        "system therefore scales with the number of cameras and keeps working if a camera drops out. Position "
        "on a shared plane is the strongest cue between overlapping cameras. Appearance is added for the "
        "ambiguous cases (crowds, re-entry after a miss) where players in the same kit stand close together; a "
        "model trained on football crops separates players better than ImageNet features (Section 4), and "
        "Section 5.1 measures how much this helps the tracking. The "
        "Hungarian algorithm gives the optimal one-to-one assignment, as proposed in Milestone 1. ResNet-18 is "
        "fast enough to embed 22 players per frame on a laptop GPU (RTX 4060).")

    doc.add_heading("4. Training pipeline (PyTorch)", 1)
    doc.add_paragraph(
        f"Crops are taken every {rs['every']}th frame from both views (side {rs['crops_per_view']['side']}, "
        f"drone {rs['crops_per_view']['top']} training crops) and resized to 64×128. Ids are not shared "
        "between views or guaranteed between clips, so an identity is (view, clip, player). This gives "
        f"{rs['n_train_ids']} training identities and {rs['n_val_ids']} validation identities from the "
        "official val split, which covers different minutes of the match. Validation measures rank-1 and mAP "
        "retrieval within each clip, which is exactly the coordinator's task of telling apart the players on "
        "the pitch.")
    table(doc, ["Component", "Choice"], [
        ["Sampling", f"PK batches: P = {rs['p']} identities × K = {rs['k']} crops"],
        ["Loss", "ID cross-entropy (label smoothing 0.1) on BNNeck + batch-hard triplet (margin 0.3)"],
        ["Optimiser", f"AdamW, lr {rs['lr']}, weight decay {rs['wd']}"],
        ["Schedule", f"2-epoch linear warm-up, cosine decay, max {rs['epochs']} epochs"],
        ["Regularisation", "flip, pad + random crop, colour jitter, random erasing"],
        ["Efficiency", "mixed precision (autocast + GradScaler), cached crops, pinned-memory loaders"],
        ["Model selection", f"best validation mAP, early stopping (patience {rs['patience']})"],
    ])
    caption(doc, "Table 2 – Training strategy.")
    doc.add_picture(str(R / "reid/training_curves.png"), width=Cm(15.5))
    caption(doc, "Figure 2 – Training loss, validation retrieval and learning rate (epoch 0 = ImageNet initialisation).")
    doc.add_paragraph(
        f"Training ran {last['epoch']} epochs (about {sum(float(r['sec']) for r in log) / 60:.0f} min on an RTX "
        f"4060). Validation mAP rose from {float(first['val_mAP']):.3f} to {float(best['val_mAP']):.3f} (best at "
        f"epoch {best['epoch']}), and rank-1 from {float(first['val_rank1']):.3f} to {float(best['val_rank1']):.3f}. "
        f"The training ID accuracy stays low ({float(last['acc']):.3f}). This is expected: the same real player "
        "appears in about 40 clips under 40 different (view, clip, player) labels, so the classifier is asked "
        "to separate a player from themselves. The triplet loss and the within-clip retrieval scores, which "
        "is exactly what the coordinator needs, are not affected by this. Validation mAP was still rising "
        "slowly at the last epoch, so a longer schedule may help in Milestone 3.")
    abl = {k: list(csv.DictReader(open(R / f"reid_ablation/{k}/train_log.csv")))
           for k in ("ce", "triplet", "both") if (R / f"reid_ablation/{k}/train_log.csv").exists()}
    if len(abl) == 3:
        lab = {"ce": "ID cross-entropy only", "triplet": "Batch-hard triplet only", "both": "Cross-entropy + triplet (used)"}
        table(doc, ["Loss (10-epoch schedule)", "Val mAP", "Val rank-1"],
              [[lab[k], f"{max(float(r['val_mAP']) for r in v):.3f}", f"{max(float(r['val_rank1']) for r in v):.3f}"]
               for k, v in abl.items()])
        caption(doc, "Table 3 – Loss ablation: identical data, model and 10-epoch schedule; best validation scores.")
        b = {k: max(float(r["val_mAP"]) for r in v) for k, v in abl.items()}
        best_single = max(("ce", "triplet"), key=b.get)
        doc.add_paragraph(
            f"Loss ablation (Table 3): with the same 10-epoch budget, cross-entropy alone reaches mAP "
            f"{b['ce']:.3f}, triplet alone {b['triplet']:.3f} and the combination {b['both']:.3f}"
            + (". The combined objective is best: the ID loss shapes a separable embedding space, and the "
               "triplet loss directly optimises the distance ranking that the coordinator uses."
               if b["both"] >= b[best_single] else
               f". So {'cross-entropy' if best_single == 'ce' else 'the triplet loss'} alone is better within this budget, which goes against the usual "
               "Re-ID recipe we followed. Our explanation is label noise: an identity is (view, clip, player), so "
               "the same real player in two clips carries two labels. Batch-hard mining then selects exactly these "
               "look-alike pairs as the hardest negatives and pushes a player away from themselves, which hurts "
               "the triplet term much more than the softmax over all identities. For Milestone 3 we will retrain "
               "with cross-entropy only, or merge identities across clips, before the final evaluation."))

    doc.add_heading("5. Intermediate results", 1)
    t = table(doc, ["Configuration", "Side MOTA", "Side IDF1", "Side ID sw.", "Side IDs", "Drone MOTA",
                    "Drone IDF1", "Drone ID sw.", "Drone IDs"],
              [[NAMES[c]] + [x for v in ("side", "top") for x in (f"{S[v][c]['MOTA']:.3f}", f"{S[v][c]['IDF1']:.3f}",
                                                                   f"{S[v][c]['IDSW']:.0f}", f"{S[v][c]['Pred_IDs']:.0f}")]
               for c in NAMES], size=8)
    t.columns[0].width = Cm(5)
    caption(doc, f"Table 4 – Test split: side panorama with 4 strip agents ({n_clips['side']} clips, "
                 f"{S['side']['single']['GT_IDs']:.0f} true identities) and drone view with 2×2 agents "
                 f"({n_clips['top']} clips, {S['top']['single']['GT_IDs']:.0f} true identities). MOTA/IDF1 are means "
                 "over clips; ID switches and predicted IDs are totals.")
    doc.add_picture(str(R / "tracking/config_comparison.png"), width=Cm(15))
    caption(doc, "Figure 3 – Configuration comparison on both views.")
    if (R / "tracking/qualitative.png").exists():
        doc.add_picture(str(R / "tracking/qualitative.png"), width=Cm(11.5))
        caption(doc, "Figure 4 – Qualitative output on test clips: tinted areas are the agents' regions, numbers "
                     "are global identities from the coordinator.")
    doc.add_heading("5.1 Analysis", 2)
    Sd, Tp = S["side"], S["top"]
    doc.add_paragraph(
        "Without communication, every time a player crosses from one agent's region into another's, they get a "
        f"new identity. Independent agents produce {Sd['independent']['Pred_IDs']:.0f} identities on the side "
        f"view ({Sd['independent']['IDSW']:.0f} switches) and {Tp['independent']['Pred_IDs']:.0f} on the drone "
        f"view ({Tp['independent']['IDSW']:.0f} switches). With the coordinator, the agents agree on one "
        f"identity per player: over all test clips it made {tot['cross_camera']} cross-agent hand-overs, "
        f"{tot['recovered']} recoveries of lost identities and {tot['swaps_fixed']} swap corrections, and "
        f"created {tot['new']} identities. IDF1 rises to {Sd['coop_reid']['IDF1']:.3f} (side) and "
        f"{Tp['coop_reid']['IDF1']:.3f} (drone). Overlap zones also let one agent cover another agent's misses, "
        f"so missed boxes (FN) fall from {Sd['single']['FN']:.0f} for a single camera to {Sd['coop_reid']['FN']:.0f} on the "
        f"side view. Communication costs about {Sd['coop_reid']['kB_per_frame']:.1f} kB per frame, which is "
        "negligible compared with streaming video.")
    doc.add_paragraph(
        "Ablation of the appearance cue. Position-only coordination already reaches side IDF1 "
        f"{Sd['coop_pos']['IDF1']:.3f} and drone IDF1 {Tp['coop_pos']['IDF1']:.3f}. Adding ImageNet appearance "
        f"gives {Sd['coop_imagenet']['IDF1']:.3f} / {Tp['coop_imagenet']['IDF1']:.3f}, and our trained Re-ID gives "
        f"{Sd['coop_reid']['IDF1']:.3f} / {Tp['coop_reid']['IDF1']:.3f}. On the drone view, appearance removes a "
        f"few switches ({Tp['coop_pos']['IDSW']:.0f} → {Tp['coop_reid']['IDSW']:.0f}). This is an honest "
        "negative result for this setting: area agents of one view share exactly calibrated coordinates, and "
        "most hand-overs happen in overlap zones where both agents see the player at the same position, so "
        "position alone settles almost every assignment. Only "
        f"{tot['recovered']} of the coordinator's decisions were recoveries, which is where appearance can matter. "
        "The trained appearance model is still clearly better at telling players apart (validation mAP "
        f"{float(first['val_mAP']):.2f} → {float(best['val_mAP']):.2f}). It becomes essential when positions "
        "are uncertain: real cameras with imperfect calibration, or re-identification after long absences.")
    stress = R / "tracking_stress/results.json"
    if stress.exists():
        X = json.load(open(stress))
        XS, XA = X["summary"], X["args"]
        t = table(doc, ["Configuration", "Side MOTA", "Side IDF1", "Side ID sw.", "Drone MOTA", "Drone IDF1",
                        "Drone ID sw."],
                  [[NAMES[c]] + [x for v in ("side", "top") for x in (f"{XS[v][c]['MOTA']:.3f}",
                                 f"{XS[v][c]['IDF1']:.3f}", f"{XS[v][c]['IDSW']:.0f}")] for c in NAMES], size=8)
        t.columns[0].width = Cm(5)
        caption(doc, f"Table 5 – Stress test: per-agent miss rate {XA['p_drop']} on the first "
                     f"{XA['max_clips']} test clips of each view.")
        doc.add_paragraph(
            f"Under heavy occlusion (each agent misses {int(XA['p_drop'] * 100)}% of the players it should see), "
            "cooperation still collapses the identity count to the true number of players and beats the single "
            f"camera on the drone view (IDF1 {XS['top']['coop_reid']['IDF1']:.3f} vs "
            f"{XS['top']['single']['IDF1']:.3f}). On the side view, the trained appearance cue lowers ID switches "
            f"slightly compared with position only ({XS['side']['coop_pos']['IDSW']:.0f} → "
            f"{XS['side']['coop_reid']['IDSW']:.0f}). The side view also shows the main weakness of the current "
            "coordinator: with many misses it sometimes creates a second identity for a player in an overlap "
            f"zone, which appears as false positives ({XS['side']['coop_reid']['FP']:.0f}) and extra switches. "
            "Merging such duplicate identities is the first agent-logic improvement planned for Milestone 3.")
    doc.add_heading("5.2 Limitations and plan for Milestone 3", 2)
    for t in [
        "Detection: fine-tune YOLOv8 on TeamTrack (tiled, because players are small) and run the whole system on "
        "real detections instead of jittered ground truth.",
        "True multi-view fusion: the side and drone views are not synchronised and do not share ids "
        "(Section 2). If synchronised, calibrated multi-camera football data becomes available, the coordinator "
        "can be used as it is, with a pitch homography per camera replacing the region offsets.",
        "Evaluation: add HOTA (TrackEval), a sweep over the number of agents, overlap and miss rate, and "
        "per-clip qualitative error analysis.",
        "Agent logic: merge duplicate global identities, use team colour as an extra cue, learn the cost weights.",
        "Demo: an inference script that renders the annotated videos.",
    ]:
        doc.add_paragraph(t, style="List Bullet")

    doc.add_heading("6. Code repository", 1)
    doc.add_paragraph(
        "cmaot/ holds the library: data.py (TeamTrack loading, crop cache, PK sampler), reid_model.py (Re-ID "
        "network, triplet loss), tracker.py (local tracker), agents.py (appearance, camera and coordinator agents, "
        "message bus) and metrics.py (MOTA, IDF1, ID switches). The scripts are train_reid.py (training; logs "
        "and curves in runs/reid/), run_tracking.py (configuration comparison; runs/tracking/), "
        "analysis/check_views.py (Table 1), visualize.py and make_report.py. tests/test_agents.py is a "
        "synthetic end-to-end test of the agents, and README.md lists the commands to reproduce every result.")
    doc.add_heading("References", 1)
    for t in ["A. Scott et al., TeamTrack: A Dataset for Multi-Sport Multi-Object Tracking in Full-pitch Videos, CVPRW 2024.",
              "A. Cioppa et al., SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos, CVPRW 2022.",
              "Y. Zhang et al., ByteTrack: Multi-Object Tracking by Associating Every Detection Box, ECCV 2022.",
              "H. Luo et al., Bag of Tricks and a Strong Baseline for Deep Person Re-identification, CVPRW 2019.",
              "A. Hermans, L. Beyer, B. Leibe, In Defense of the Triplet Loss for Person Re-Identification, 2017.",
              "H. W. Kuhn, The Hungarian Method for the Assignment Problem, 1955.",
              "E. Ristani et al., Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking, ECCVW 2016."]:
        doc.add_paragraph(t, style="List Bullet")

    path = OUT / "Milestone2_Interim_Report.docx"
    doc.save(path)
    print("saved", path)
    try:
        import win32com.client
        word = win32com.client.DispatchEx("Word.Application")  # own hidden instance, never the user's open Word
        word.Visible = False; word.DisplayAlerts = 0
        d = word.Documents.Open(str(path.resolve()))
        d.SaveAs(str(path.with_suffix(".pdf").resolve()), FileFormat=17)
        print("pages:", d.ComputeStatistics(2))
        d.Close(); word.Quit()
    except Exception as e:  # shortcut: PDF only when Word + pywin32 exist, otherwise export the DOCX by hand
        print("PDF export skipped:", e)


if __name__ == "__main__":
    main()
