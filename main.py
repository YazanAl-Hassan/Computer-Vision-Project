"""
Cooperative multi-agent football player tracking with two cameras (side view + drone top view).

    python main.py train                          # train one YOLO detector per view
    python main.py run                            # track the default test clips, save metrics + demo video
    python main.py run 20220220_1_1800_1830       # ...or any other side-view clip(s) you name

How it works
    1. AUTO ALIGNMENT  find which drone frame matches the side clip, and the homography (side pixels -> top pixels)
    2. CAMERA AGENTS   one per view; each detects players in its own frames with its own trained YOLO
    3. COORDINATOR     merges both reports into one numbered track per player (Hungarian algorithm), so a player
                       has the same number in both views, and fills in players hidden from the side camera
    4. LLM REASONING   every few seconds each agent's LLM reads its situation, adjusts its own setting and
                       sends a message to the other agents

Needs Ollama running locally with the LLM pulled:  ollama pull qwen2.5:7b-instruct
"""
import glob, json, re, sys, textwrap, urllib.request
from pathlib import Path

import cv2, numpy as np, torch
from scipy.optimize import linear_sum_assignment as hungarian
from scipy.spatial.distance import cdist
sys.modules["mlflow"] = None  # ultralytics auto-logs to mlflow if it is installed; we don't need that
from ultralytics import YOLO


# =====================================================================================================================
# SETTINGS  -  every important number, with its meaning. "px" = pixels. Distances are in TOP-view pixels unless said
#              otherwise (the top view is the reference; on this pitch 28 px is about 1 metre).
# =====================================================================================================================
DATA = Path("data/teamtrack")       # the Kaggle dataset
OUT = Path("results")               # weights, plots, metrics, video
CACHE = Path("data/yolo")           # training images cut from the videos

TEST_CLIPS = ["20220220_1_1710_1740", "20220220_1_1800_1830", "20220220_1_1890_1920"]
PLAYERS = 22                        # players on the pitch = how many numbers the coordinator may hand out

VIEWS = {
    # crop_top: rows removed from the top of the frame (sky).  tiles: (columns, rows) the frame is split into
    # before detection, because players are too small to detect if the whole 4K / 6.5K frame is shrunk at once.
    "side": dict(crop_top=360, tiles=(3, 1)),
    "top":  dict(crop_top=0,   tiles=(2, 2)),
}
SIDE_WIDTH = 6500                   # width of the side panorama (px)
SIDE_PITCH_ROWS = (380, 1000)       # image rows of the side view where the pitch is (px)
FRAMES_PER_TOP_VIDEO = 900          # each drone file holds 900 frames; consecutive files form one long recording
VIDEO_FPS = 29.97                   # true frame rate of both cameras

# --- detector training -----------------------------------------------------------------------------------------------
YOLO_ARCHITECTURE = "yolo11n.yaml"  # nano model, trained from scratch
EPOCHS = 25
IMAGE_SIZE = 960                    # tiles are resized to this for training and detection
BATCH_SIZE = 8                      # It also lets the model correct itself more often.
FRAMES_PER_CLIP = dict(train=6, val=3)   # how many frames we take from every clip to build the dataset
SKIP_LAST_FRAMES = 30               # don't sample from the very end of a clip

# --- LLM agents ------------------------------------------------------------------------------------------------------
LLM_MODEL = "qwen2.5:7b-instruct"
LLM_URL = "http://localhost:11434/api/chat"
LLM_TIMEOUT_S = 300
THINK_EVERY = 125                   # the agents think and talk once every 125 frames (about 4 seconds)
FIRST_THINK = 24                    # ...starting at this frame, once they have seen something
MAX_MESSAGE_CHARS = 220

CONFIDENCE = dict(start=0.15, low=0.10, high=0.20)   # camera agents: minimum YOLO confidence to accept a player
MATCH_DISTANCE = dict(start=70, low=50, high=100)    # coordinator: max px between a side detection and its track

# --- coordinator: tracking the players -------------------------------------------------------------------------------
RECENT_FRAMES = 5                   # a track seen within this many frames is "recent" and gets matched first
RECENT_RADIUS = 45                  # search radius for a recent player (px)...
RADIUS_GROWTH = 8                   # ...which grows by this much for every frame the player is not seen
LOST_RADIUS = 60                    # search radius for a lost player, grows the same way...
LOST_RADIUS_MAX = 450               # ...up to this
SIDE_RADIUS_GROWTH = 3              # extra px of side-view match distance per unseen frame...
SIDE_GROWTH_FRAMES = 20             # ...for at most this many frames
NEW_PLAYER_MIN_GAP = 40             # a new number is only created this far (px) from every existing player
COAST_FRAMES = 8                    # an unseen player is predicted and still drawn for this many frames
VELOCITY_SMOOTHING = 0.8            # weight of the old velocity when updating a player's velocity
MAX_SPEED = 25                      # px per frame; a faster jump is not a real movement, so velocity is reset
OFFSET_SMOOTHING = 0.7              # weight of the old value when updating a player's top-minus-side offset
MAX_SIDE_STEP = 12                  # px per frame a player may move when only the side camera sees them

# --- coordinator: drawing a player that only the top camera sees -----------------------------------------------------
SIZE_SAMPLES = 2000                 # how many recent side boxes are used to learn "box height at this depth"
MIN_SIZE_SAMPLES = 30               # don't estimate box sizes before we have this many
MIN_BOX_HEIGHT = 15                 # smallest recovered box, in side-view px
BOX_ASPECT = 0.5                    # recovered box width = height * this
MAX_BOX_OVERLAP = 0.2               # don't draw a recovered box if more than 20% of it sits on another player's box

# --- automatic synchronisation + homography --------------------------------------------------------------------------
COARSE_FRAME_STEP = 50              # side frames sampled when searching for the matching moment
COARSE_OFFSET_STEP = 4              # drone frames skipped between candidate moments
COARSE_DISTANCE_CAP = 400           # px; one badly placed player can't add more than this to a candidate's error
CANDIDATES_TO_REFINE = 6            # best coarse candidates that get a precise fit
REFINE_WINDOW = 30                  # search +- this many frames around a coarse candidate...
REFINE_STEP = 6                     # ...in steps of this, then frame by frame around the best one
REFINE_FRAME_STEP = 8               # side frames used to fit the homography
REFINE_ITERATIONS = 14              # rounds of "match players, then re-fit the homography"
REFINE_GATE_START = 350             # px; matches further apart than this are ignored in round 1...
REFINE_GATE_DECAY = 0.8             # ...and the limit shrinks by this factor each round...
REFINE_GATE_MIN = 60                # ...down to this
RANSAC_THRESHOLD = 40               # px; a match further than this from the fitted homography is an outlier
GOOD_ENOUGH_ERROR = 20              # px; stop trying other candidates once the median error is below this
MAX_ALIGN_ERROR = 40                # px; above this the clip is reported as "could not align" and skipped

SEED_FRAME_STEP = 25                # frames sampled to estimate where the pitch is in each view
SEED_SIDE_PERCENTILES = (1, 99)     # percentiles of player positions taken as the pitch edges (side view)
SEED_TOP_PERCENTILES = (0.5, 99.5)  # same for the top view
SEED_FAR_BAND = 0.08                # share of the pitch height treated as "the far touchline"
SEED_NEAR_CORNERS = (250, 500)      # candidate x positions (px) of the near-left corner, mirrored for the right
SEED_ORIENTATIONS = ([0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0])  # the 4 ways the pitch can be flipped

# --- evaluation ------------------------------------------------------------------------------------------------------
EVAL_RADIUS = 40                    # px; a box counts as a ground-truth player if it is this close to them
TRUTH_PAIR_RADIUS = 70              # px; a side and a top ground-truth player are the same person if this close

# --- demo video layout (pixels of the output video) ------------------------------------------------------------------
CANVAS = (1920, 1080)               # output width, height
SIDE_CROP = (380, 900, 1500, 5500)  # part of the side frame that is shown: top, bottom, left, right
SIDE_PANEL_HEIGHT = 250
TOP_PANEL = (305, 1280, 720)        # where the top view goes: y position, width, height
CHAT_X = 1300                       # left edge of the agents' message panel
CHAT_COLORS = [(255, 190, 90), (120, 230, 120), (90, 180, 255)]   # side agent, top agent, coordinator (BGR)
SNAPSHOT_FRAME = 300                # this frame is also saved as results/demo_frame.jpg


# =====================================================================================================================
# DATA AND GEOMETRY HELPERS
# =====================================================================================================================
def files(view, split="*"):
    """All clips of one view -> {clip name: (video path, annotation path)}."""
    out = {}
    for csv in glob.glob(f"{DATA}/soccer_{view}/{split}/annotations/*.csv"):
        name = re.search(r"\d{8}_1_\d{4}_\d{4}", csv)[0]
        out[name] = (csv.replace("annotations", "videos").replace(".csv", ".mp4"), csv)
    return dict(sorted(out.items()))


def boxes_of(csv):
    """Read a TeamTrack annotation file -> one dict per frame: {player id: [x, y, width, height]}. No ball."""
    lines = open(csv).read().splitlines()
    team, player, attr = (line.split(",")[1:] for line in lines[:3])   # the file has 3 header rows
    data = np.genfromtxt(lines[4:], delimiter=",")[:, 1:]
    columns = {}
    for i, (t, p, a) in enumerate(zip(team, player, attr)):
        if t != "BALL":
            columns.setdefault(f"{t}-{p}", {})[a] = i
    idx = {k: [c[a] for a in ("bb_left", "bb_top", "bb_width", "bb_height")] for k, c in columns.items()}
    return [{k: row[i] for k, i in idx.items() if not np.isnan(row[i]).any()} for row in data]
    # result[0]          # frame 1: all 22 players
    # result[0]["0-1"]   # frame 1, team 0, player 1  →  [4007, 539, 27, 42]


def tiles(view, shape):
    """The tiles a frame of this view is split into -> [(x, y, width, height)]."""
    (cols, rows), top = VIEWS[view]["tiles"], VIEWS[view]["crop_top"]
    h, w = (shape[0] - top) // rows, shape[1] // cols
    return [(i * w, top + j * h, w, h) for j in range(rows) for i in range(cols)]
    # Decides where to cut the frame, so the players don't become too small when YOLO resizes it.
    # Returns a list of pieces (x, y, width, height), for example (0, 360, 2166, 640)


def foot(boxes):
    """Bottom-centre of each box: where the player stands. Used for the side view."""
    return np.asarray(boxes)[..., :2] + np.asarray(boxes)[..., 2:] * [0.5, 1.0]


def centre(boxes):
    """Middle of each box. Used for the top view, where the camera looks straight down."""
    return np.asarray(boxes)[..., :2] + np.asarray(boxes)[..., 2:] * 0.5


def warp(points, H):
    """Move points from one view to the other with homography H."""
    return cv2.perspectiveTransform(np.float64(points).reshape(-1, 1, 2), H).reshape(-1, 2)


def overlap(a, b):
    """How much of the smaller box is covered by the other box, from 0 to 1."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max(min(a[2] * a[3], b[2] * b[3]), 1e-9)


# =====================================================================================================================
# TRAINING  -  one detector per view
# =====================================================================================================================
def make_dataset(view): # make_dataset turns the videos into pictures YOLO can learn from.
    # Takes frames, cuts them using tiles(), and saves each piece as an image.
    # The true player boxes come from boxes_of(). We save them in a text file in YOLO's format.
    """Cut frames into tiles and write them in YOLO format (done once, then reused)."""
    root = (CACHE / view).resolve()
    if not (root / "data.yaml").exists():
        for split, n in FRAMES_PER_CLIP.items():
            for sub in ("images", "labels"):
                (root / sub / split).mkdir(parents=True, exist_ok=True)
            for clip, (video, csv) in files(view, split).items():
                gt, cap = boxes_of(csv), cv2.VideoCapture(video)
                for f in np.linspace(0, len(gt) - SKIP_LAST_FRAMES, n).astype(int):   # n frames spread over the clip. Take one frame, and decide where to cut
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f) # Gets the frame from the video
                    ok, img = cap.read()
                    if not ok:
                        continue
                    for t, (tx, ty, tw, th) in enumerate(tiles(view, img.shape)):
                        # YOLO label: class, centre x, centre y, width, height - all as fractions of the tile
                        rows = [f"0 {(x + w / 2 - tx) / tw} {(y + h / 2 - ty) / th} {w / tw} {h / th}"
                                for x, y, w, h in gt[f].values()
                                if tx <= x + w / 2 < tx + tw and ty <= y + h / 2 < ty + th]
                        name = f"{clip}_{f}_{t}"
                        cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), img[ty:ty + th, tx:tx + tw])
                        (root / "labels" / split / f"{name}.txt").write_text("\n".join(rows))
        (root / "data.yaml").write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames: [player]\n")
    return str(root / "data.yaml")


def train():
    for view in VIEWS:
        YOLO(YOLO_ARCHITECTURE).train(data=make_dataset(view), epochs=EPOCHS, imgsz=IMAGE_SIZE, batch=BATCH_SIZE,
                                      workers=2, seed=0, amp=False, project=str(OUT.resolve()), name=view, exist_ok=True)


# =====================================================================================================================
# THE AGENTS
# =====================================================================================================================
class LLMAgent:
    """The reasoning part of an agent. It controls one setting and can send one message to its teammates."""

    def __init__(self, name, role, setting, limits):
        self.name, self.setting, self.message = name, setting, ""
        self.value, self.low, self.high = limits["start"], limits["low"], limits["high"]
        self.system = (f"You are the {name} agent in a cooperative multi-agent system that tracks the {PLAYERS} players of a "
                       f"football match from two cameras. {role} You control `{setting}` (allowed {self.low} to {self.high}). "
                       f"Change it in small steps, or keep it. "
                       f'Reply only with JSON: {{"{setting}": number, "message": "one short sentence to your teammates"}}')

    def think(self, situation):
        """Show the LLM the current situation, apply the value it picks, return what it decided and said."""
        body = dict(model=LLM_MODEL, stream=False, format="json", keep_alive="30m", options=dict(temperature=0, seed=0),
                    messages=[dict(role="system", content=self.system),
                              dict(role="user", content=f"Your current {self.setting} is {self.value}. {situation}")])
        request = urllib.request.Request(LLM_URL, json.dumps(body).encode())
        reply = json.loads(urllib.request.urlopen(request, timeout=LLM_TIMEOUT_S).read())["message"]["content"]
        try:  # the value is clamped, so a strange answer can't push the setting outside its safe range
            answer = json.loads(reply)
            self.value = round(min(max(float(answer[self.setting]), self.low), self.high), 2)
            self.message = str(answer.get("message", ""))[:MAX_MESSAGE_CHARS]
        except (ValueError, TypeError, KeyError):
            self.message = "(invalid reply, keeping current setting)"
        return {"agent": self.name, self.setting: self.value, "message": self.message}


class CameraAgent:
    """Owns one camera: detects players with its own trained YOLO. Its LLM decides how strict the detector is."""

    def __init__(self, view):
        self.view, self.model = view, YOLO(str(OUT / view / "weights" / "best.pt"))
        self.llm = LLMAgent(f"{view}-camera",
                            f"You detect players in your camera. If you see clearly fewer than {PLAYERS} players, lower your threshold "
                            f"to catch more; if you see more than {PLAYERS}, raise it to drop false detections.",
                            "confidence", CONFIDENCE)

    def observe(self, img):
        """Detect on every tile and return all boxes in full-frame coordinates: [[x, y, width, height], ...]."""
        ts = tiles(self.view, img.shape)
        found = self.model.predict([img[y:y + h, x:x + w] for x, y, w, h in ts],
                                   imgsz=IMAGE_SIZE, conf=self.llm.value, verbose=False)
        boxes = np.concatenate([r.boxes.xyxy.cpu().numpy() + [x, y, x, y] for r, (x, y, _, _) in zip(found, ts)])
        boxes[:, 2:] -= boxes[:, :2]   # corners (x1, y1, x2, y2) -> (x, y, width, height)
        return boxes


class Coordinator:
    """
    Owns the player numbers. It keeps one track per player on the top view and updates it from whichever camera
    sees that player, so a player keeps their number when one camera misses them.

    A track is: id (the number shown), p (position), v (velocity), age (frames since last seen), size (box w, h).
    """

    def __init__(self, H):
        self.H, self.Hinv = H, np.linalg.inv(H)
        self.match_distance = MATCH_DISTANCE["start"]   # adjusted by the coordinator's LLM while running
        self.tracks, self.side_boxes_seen = [], []

    def match(self, tracks, points, radius):
        """Hungarian assignment of tracks to detected points -> {track id: point index}. radius(track) = max distance."""
        if not tracks or not len(points):
            return {}
        predicted = [t["p"] + t["v"] * min(t["age"] + 1, COAST_FRAMES) for t in tracks]
        cost = cdist(predicted, points)
        limit = np.array([radius(t) for t in tracks])[:, None]
        rows, cols = hungarian(np.where(cost < limit, cost, 1e6))
        return {tracks[i]["id"]: j for i, j in zip(rows, cols) if cost[i, j] < limit[i]}

    def fuse(self, side, top):
        """
        side, top: the boxes each camera agent detected in this frame.
        Returns (side boxes by number, top boxes by number, numbers whose side box was recovered from the top view).
        """
        top_pts = centre(top) if len(top) else np.zeros((0, 2))
        side_pts = warp(foot(side), self.H) if len(side) else np.zeros((0, 2))   # side players, in top-view coordinates

        # 1) match top detections: recently seen players choose first, then lost players in a growing radius
        recent = [t for t in self.tracks if t["age"] < RECENT_FRAMES]
        on_top = self.match(recent, top_pts, lambda t: RECENT_RADIUS + RADIUS_GROWTH * t["age"])
        free = [j for j in range(len(top_pts)) if j not in on_top.values()]
        lost = [t for t in self.tracks if t["id"] not in on_top]
        found_again = self.match(lost, top_pts[free], lambda t: min(LOST_RADIUS + RADIUS_GROWTH * t["age"], LOST_RADIUS_MAX))
        on_top.update({k: free[j] for k, j in found_again.items()})

        # 2) hand out new numbers, but only until every player has one
        for j, point in enumerate(top_pts):
            if len(self.tracks) < PLAYERS and j not in on_top.values() and \
               all(np.linalg.norm(point - t["p"]) > NEW_PLAYER_MIN_GAP for t in self.tracks):
                self.tracks.append(dict(id=len(self.tracks) + 1, p=point, v=np.zeros(2), age=0, size=top[j][2:]))
                on_top[len(self.tracks)] = j

        # 3) match side detections to the same tracks - this is what gives a player one number in both views
        on_side = self.match(self.tracks, side_pts,
                             lambda t: self.match_distance + SIDE_RADIUS_GROWTH * min(t["age"], SIDE_GROWTH_FRAMES))

        # 4) update each track: from the top camera if it saw the player, else the side camera, else predict.
        #    The homography is a bit off at any given spot, so we learn each player's top-minus-side offset while both
        #    cameras see them and apply it when only the side camera does. Without it the box jumps between the two.
        for t in self.tracks:
            k = t["id"]
            offset = t.get("offset", np.zeros(2))
            if k in on_top and k in on_side:
                t["offset"] = OFFSET_SMOOTHING * offset + (1 - OFFSET_SMOOTHING) * (top_pts[on_top[k]] - side_pts[on_side[k]])
            seen_at = top_pts[on_top[k]] if k in on_top else side_pts[on_side[k]] + offset if k in on_side else None
            if k not in on_top and seen_at is not None:   # side camera alone may only move a player a plausible distance
                step, limit = seen_at - t["p"], MAX_SIDE_STEP * (t["age"] + 1)
                seen_at = t["p"] + step * min(1, limit / max(np.linalg.norm(step), 1e-9))
            if seen_at is None:
                t["p"], t["age"] = t["p"] + t["v"] * (t["age"] < COAST_FRAMES), t["age"] + 1
            else:
                v = (seen_at - t["p"]) / (t["age"] + 1)
                t["v"] = VELOCITY_SMOOTHING * t["v"] + (1 - VELOCITY_SMOOTHING) * v if np.linalg.norm(v) < MAX_SPEED else np.zeros(2)
                t["p"], t["age"] = seen_at, 0
            if k in on_top:
                t["size"] = top[on_top[k]][2:]

        side_out = {k: side[j] for k, j in on_side.items()}
        top_out = {t["id"]: [*(t["p"] - t["size"] / 2), *t["size"]] for t in self.tracks if t["age"] < COAST_FRAMES}

        # 5) players the top camera sees but the side camera doesn't: project them into the side view
        self.side_boxes_seen = (self.side_boxes_seen + list(side_out.values()))[-SIZE_SAMPLES:]
        recovered = set()
        hidden = [t for t in self.tracks if t["id"] in on_top and t["id"] not in side_out]
        if hidden and len(self.side_boxes_seen) > MIN_SIZE_SAMPLES:
            seen = np.array(self.side_boxes_seen)
            height_at = np.polyfit(seen[:, 1] + seen[:, 3], seen[:, 3], 1)   # players lower in the image look taller
            for t, (x, y) in zip(hidden, warp([t["p"] for t in hidden], self.Hinv)):
                h = max(np.polyval(height_at, y), MIN_BOX_HEIGHT)
                w = h * BOX_ASPECT
                box = [x - w / 2, y - h, w, h]
                on_pitch = 0 <= x < SIDE_WIDTH and SIDE_PITCH_ROWS[0] < y < SIDE_PITCH_ROWS[1]
                if on_pitch and all(overlap(box, other) < MAX_BOX_OVERLAP for other in side_out.values()):
                    side_out[t["id"]] = box
                    recovered.add(t["id"])
        return side_out, top_out, recovered


# =====================================================================================================================
# AUTOMATIC SYNCHRONISATION + HOMOGRAPHY
# Idea: at the right moment, and with the right homography, the players of the side view land on top of the players
# of the drone view. So we search for the (moment, homography) pair that makes that true.
# =====================================================================================================================
def homography_seeds(top_pts):
    """Rough first guesses for the homography, from where players have been seen in each view."""
    side = np.concatenate([foot(np.array(list(f.values())))
                           for _, csv in files("side").values() for f in boxes_of(csv)[::SEED_FRAME_STEP] if f])
    far_y, near_y = np.percentile(side[:, 1], SEED_SIDE_PERCENTILES)
    far_row = side[side[:, 1] < far_y + SEED_FAR_BAND * (near_y - far_y), 0]
    far_left, far_right = np.percentile(far_row, SEED_SIDE_PERCENTILES)
    lo, hi = np.percentile(np.concatenate(top_pts), SEED_TOP_PERCENTILES, axis=0)
    top_corners = np.float32([lo, [hi[0], lo[1]], [lo[0], hi[1]], hi])
    for near_x in SEED_NEAR_CORNERS:
        side_corners = np.float32([[near_x, near_y], [SIDE_WIDTH - near_x, near_y], [far_left, far_y], [far_right, far_y]])
        for order in SEED_ORIENTATIONS:
            yield cv2.getPerspectiveTransform(side_corners, np.ascontiguousarray(top_corners[order]))


def auto_align(clip, top_pts, seeds):
    """Returns (median error in px, drone frame that matches side frame 0, homography side -> top)."""
    side_pts = [foot(np.array(list(f.values()))) for f in boxes_of(files("side")[clip][1])]
    n = len(side_pts)

    # all drone frames as one array; frames with fewer players are padded with far-away points
    drone = np.full((len(top_pts), max(len(p) for p in top_pts), 2), 1e5)
    for i, p in enumerate(top_pts):
        drone[i, :len(p)] = p

    # coarse search: every seed homography against every moment of the drone recording
    sample = np.arange(0, n, COARSE_FRAME_STEP)
    candidates = []
    for H in seeds:
        offsets = np.arange(0, len(drone) - n, COARSE_OFFSET_STEP)
        err = np.zeros(len(offsets))
        for f in sample:
            dist = np.linalg.norm(drone[offsets + f][:, :, None] - warp(side_pts[f], H)[None, None], axis=-1)
            err += np.minimum(dist.min(1), COARSE_DISTANCE_CAP).mean(1)
        best_i = int(err.argmin())
        candidates.append((err[best_i] / len(sample), int(offsets[best_i]), H))
    candidates.sort(key=lambda c: c[0])

    def refine(offset, H):
        """Fit the homography for one offset: match players, fit with RANSAC, repeat with a stricter match limit."""
        for it in range(REFINE_ITERATIONS):
            src, dst, errors = [], [], []
            for f in np.arange(0, n, REFINE_FRAME_STEP):
                cost = cdist(warp(side_pts[f], H), top_pts[offset + f])
                r, c = hungarian(cost)
                ok = cost[r, c] < max(REFINE_GATE_START * REFINE_GATE_DECAY ** it, REFINE_GATE_MIN)
                src.append(side_pts[f][r[ok]])
                dst.append(top_pts[offset + f][c[ok]])
                errors += list(cost[r, c])
            fitted = cv2.findHomography(np.concatenate(src), np.concatenate(dst), cv2.RANSAC, RANSAC_THRESHOLD)[0]
            if fitted is None:
                break
            H = fitted
        return float(np.median(errors)), offset, H

    def best_of(offsets, H):
        return min((refine(o, H) for o in offsets), key=lambda r: r[0])

    best, last = (1e9, 0, None), len(drone) - n
    for _, o, H in candidates[:CANDIDATES_TO_REFINE]:
        rough = best_of(range(max(o - REFINE_WINDOW, 0), min(o + REFINE_WINDOW + 1, last), REFINE_STEP), H)
        fine = best_of(range(max(rough[1] - REFINE_STEP, 0), min(rough[1] + REFINE_STEP + 1, last)), rough[2])
        best = min(best, fine, key=lambda r: r[0])
        if best[0] < GOOD_ENOUGH_ERROR:
            break
    return best


# =====================================================================================================================
# RUNNING THE SYSTEM
# =====================================================================================================================
def frames_from(videos, start, n):
    """Yield n frames, starting at frame `start` of a recording that is split over several video files."""
    i = start // FRAMES_PER_TOP_VIDEO
    cap = cv2.VideoCapture(videos[i])
    cap.set(cv2.CAP_PROP_POS_FRAMES, start % FRAMES_PER_TOP_VIDEO)
    for _ in range(n):
        ok, img = cap.read()
        if not ok:   # end of this file, continue in the next one
            i += 1
            cap = cv2.VideoCapture(videos[i])
            ok, img = cap.read()
        yield img


def nearest(boxes, gt, point, radius=EVAL_RADIUS):
    """Which ground-truth player each box belongs to -> {box id: ground-truth id}."""
    if not boxes or not gt:
        return {}
    a, b = list(boxes), list(gt)
    cost = cdist(point([boxes[k] for k in a]), point([gt[k] for k in b]))
    return {a[i]: b[j] for i, j in zip(*hungarian(cost)) if cost[i, j] < radius}


class Scorer:
    """Compares what the system shows with the ground truth, frame by frame."""

    def __init__(self, H):
        self.H, self.last = H, {}
        self.pairs = self.correct = self.gt = self.found = self.found_fused = self.shown = self.switches = 0

    def add(self, side, side_ids, top_ids, recovered, side_gt, top_gt):
        if not side_gt or not top_gt:
            return
        # which ground-truth side player is which ground-truth top player
        a, b = list(side_gt), list(top_gt)
        cost = cdist(warp(foot([side_gt[k] for k in a]), self.H), centre([top_gt[k] for k in b]))
        truth = {a[i]: b[j] for i, j in zip(*hungarian(cost)) if cost[i, j] < TRUTH_PAIR_RADIUS}

        side_match, top_match = nearest(side_ids, side_gt, foot), nearest(top_ids, top_gt, centre)
        for k in side_match.keys() & top_match.keys():        # a number shown in both views: is it the same person?
            if k not in recovered and side_match[k] in truth:
                self.pairs += 1
                self.correct += truth[side_match[k]] == top_match[k]
        for number, player in top_match.items():              # did the number on a real player change?
            self.shown += 1
            self.switches += player in self.last and self.last[player] != number
            self.last[player] = number
        self.gt += len(side_gt)
        self.found += len(nearest(dict(enumerate(side)), side_gt, foot))
        self.found_fused += len(side_match)

    def results(self):
        ratio = lambda part, whole: round(part / max(whole, 1), 4)
        return dict(cross_view_id_accuracy=ratio(self.correct, self.pairs), matched_pairs=self.pairs,
                    side_recall_detector_only=ratio(self.found, self.gt),
                    side_recall_with_top_agent=ratio(self.found_fused, self.gt),
                    id_switch_rate=ratio(self.switches, self.shown))


def draw_box(img, box, number, dashed=False):
    x, y, w, h = map(int, box)
    color = tuple(int(v) for v in np.random.default_rng(number + 3).integers(60, 255, 3))   # fixed color per number
    if dashed:
        dash, step, thick = 6, 12, 3
        for a in range(0, w, step):
            for yy in (y, y + h):
                cv2.line(img, (x + a, yy), (x + min(a + dash, w), yy), color, thick)
        for a in range(0, h, step):
            for xx in (x, x + w):
                cv2.line(img, (xx, y + a), (xx, y + min(a + dash, h)), color, thick)
    else:
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
    cv2.putText(img, str(number), (x - 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)


def render(side_img, top_img, side_ids, top_ids, recovered, agents):
    """One frame of the demo video: side view on top, drone view below, the agents' messages on the right."""
    for k, box in side_ids.items():
        draw_box(side_img, box, k, dashed=k in recovered)
    for k, box in top_ids.items():
        draw_box(top_img, box, k)

    frame = np.zeros((CANVAS[1], CANVAS[0], 3), np.uint8)
    y1, y2, x1, x2 = SIDE_CROP
    frame[:SIDE_PANEL_HEIGHT] = cv2.resize(side_img[y1:y2, x1:x2], (CANVAS[0], SIDE_PANEL_HEIGHT))
    top_y, top_w, top_h = TOP_PANEL
    frame[top_y:top_y + top_h, :top_w] = cv2.resize(top_img, (top_w, top_h))

    def write(text, x, y, scale, color=(255, 255, 255), thick=2):
        cv2.putText(frame, text, (x, y), 0, scale, color, thick)

    write("SIDE VIEW   (solid = seen by side camera, dashed = hidden here, found by top camera)", 10, 24, 0.65)
    write("TOP VIEW (reference)", 10, 290, 0.8)
    y = 310
    write("AGENTS (qwen2.5:7b)", CHAT_X, y, 0.9)
    for agent, color in zip(agents, CHAT_COLORS):
        y += 70
        write(f"{agent.name}   {agent.setting} = {agent.value}", CHAT_X, y, 0.65, color)
        text = (agent.message or "watching...").encode("ascii", "ignore").decode()   # OpenCV can only draw ASCII
        for line in textwrap.wrap(text, 52)[:5]:
            y += 30
            write(line, CHAT_X, y, 0.55, (220, 220, 220), 1)
    return frame


def discussion(side_agent, top_agent, boss, detections, hidden):
    """One round of the agents talking: both cameras report to the coordinator, which reads them and replies."""
    side_avg, top_avg = np.mean(detections, 0)
    c1 = side_agent.llm.think(f"You detected {side_avg:.1f} players per frame recently. Coordinator said: '{boss.message}'")
    c2 = top_agent.llm.think(f"You detected {top_avg:.1f} players per frame recently. Coordinator said: '{boss.message}'")
    c3 = boss.think(f"Side camera sees {side_avg:.1f} players per frame and says: '{c1['message']}' "
                    f"Top camera sees {top_avg:.1f} and says: '{c2['message']}' "
                    f"On average {np.mean(hidden):.1f} players were hidden from the side camera and filled in from the top camera.")
    return [c1, c2, c3]


def track_clip(clip, offset, H, top_videos, top_boxes, record_video):
    """Run all agents over one clip. Returns the clip's metrics; optionally records the demo video."""
    side_agent, top_agent, coord = CameraAgent("side"), CameraAgent("top"), Coordinator(H)
    boss = LLMAgent("coordinator",
                    "You merge the two cameras' reports into one numbered track per player. You set the maximum distance in "
                    "pixels for saying a side detection and a track are the same player. Raise it if many players stay unmatched; "
                    "lower it if almost all are matched, to avoid mixing up players who stand close.",
                    "match_distance", MATCH_DISTANCE)
    side_video, side_csv = files("side")[clip]
    side_gt = boxes_of(side_csv)
    n = len(side_gt)
    scorer, detections, hidden, chat = Scorer(H), [], [], []
    writer = cv2.VideoWriter(str(OUT / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, CANVAS) if record_video else None

    for f, (side_img, top_img) in enumerate(zip(frames_from([side_video], 0, n), frames_from(top_videos, offset, n))):
        if side_img is None or top_img is None:
            break
        side, top = side_agent.observe(side_img), top_agent.observe(top_img)      # each camera agent reports
        side_ids, top_ids, recovered = coord.fuse(side, top)                      # the coordinator assigns the numbers
        detections.append((len(side), len(top)))
        hidden.append(len(recovered))

        if f % THINK_EVERY == FIRST_THINK:                                        # the agents think and talk
            chat += [dict(frame=f, **m) for m in discussion(side_agent, top_agent, boss, detections, hidden)]
            coord.match_distance = boss.value
            detections, hidden = [], []
            if record_video:
                (OUT / "agent_messages.json").write_text(json.dumps(dict(clip=clip, messages=chat), indent=2))

        scorer.add(side, side_ids, top_ids, recovered, side_gt[f], top_boxes[offset + f])
        if writer:
            frame = render(side_img, top_img, side_ids, top_ids, recovered, [side_agent.llm, top_agent.llm, boss])
            writer.write(frame)
            if f == SNAPSHOT_FRAME:
                cv2.imwrite(str(OUT / "demo_frame.jpg"), frame)
    if writer:
        writer.release()
    return dict(frames=n, **scorer.results())


def run(clips):
    tops = files("top")
    top_videos = [video for video, _ in tops.values()]
    top_boxes = []   # ground-truth boxes of the whole drone recording, one dict per frame
    for _, csv in tops.values():
        b = boxes_of(csv)[:FRAMES_PER_TOP_VIDEO]
        top_boxes += b + [{}] * (FRAMES_PER_TOP_VIDEO - len(b))
    top_pts = [centre(np.array(list(f.values()))) if f else np.full((1, 2), 1e5) for f in top_boxes]
    seeds = list(homography_seeds([p for p in top_pts[::SEED_FRAME_STEP] if p[0, 0] < 9e4]))

    report = {}
    for i, clip in enumerate(clips):
        error, offset, H = auto_align(clip, top_pts, seeds)
        print(f"{clip}: side frame 0 = drone frame {offset}, homography median error {error:.1f}px", flush=True)
        if error > MAX_ALIGN_ERROR:
            report[clip] = dict(aligned=False, homography_error_px=error)
            continue
        metrics = track_clip(clip, offset, H, top_videos, top_boxes, record_video=i == 0)   # video of the first clip
        report[clip] = dict(aligned=True, drone_frame_offset=offset, homography_error_px=round(error, 1), **metrics)
        print(json.dumps(report[clip]), flush=True)
        (OUT / "tracking_results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "train":
        train()
    elif command == "run":
        run(sys.argv[2:] or TEST_CLIPS)
    else:
        sys.exit(__doc__)
