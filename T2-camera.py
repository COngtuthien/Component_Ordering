"""
RTSP realtime + 2 YOLO models (slots + parts)
Slot naming is forced by layout:
  Top row (3) left->right:  S1, S2, S3
  Bottom row (2) left->right: S4, S5
Ignore slot class labels from model.

pip install ultralytics opencv-python numpy
"""

import os
import time
import threading
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# ========================
# RTSP / DISPLAY
# ========================
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DISPLAY_W = 1080
DISPLAY_H = 720
DISPLAY_FPS = 30

RECONNECT_DELAY = 1.0
OPENCV_BUFFERSIZE = 1

# Visual smoothing (optional)
SMOOTH_ALPHA = 0.75  # 0=off, 0.7..0.85 smooth

# ========================
# FFmpeg options
# ========================
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|max_delay;300000"
)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

# ========================
# YOLO MODELS
# ========================
BASE_DIR = Path(__file__).resolve().parent
SLOT_MODEL_PATH = BASE_DIR / "T2-slot.pt"
PART_MODEL_PATH = BASE_DIR / "T2-d.pt"

IMGSZ = 640
CONF_SLOT = 0.25
CONF_PART = 0.25
IOU_NMS = 0.70
DEVICE = ""  # "", "cpu", "0"

# Match part->slot
IOU_MATCH_TH = 0.20
ALLOW_MULTI_PART_IN_SLOT = False

SLOTS_ORDER = ["S1", "S2", "S3", "S4", "S5"]
EXPECTED = {"S1": "d1", "S2": "d2", "S3": "d3", "S4": "d4", "S5": "d5"}

# Inference rate (đỡ nặng máy)
PROC_FPS = 12


# ========================
# Helpers
# ========================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def xyxy_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def box_cx(b): return (b[0] + b[2]) * 0.5
def box_cy(b): return (b[1] + b[3]) * 0.5


def ema_blend(prev: Optional[np.ndarray], cur: np.ndarray, alpha: float) -> np.ndarray:
    if prev is None or alpha <= 0.0:
        return cur
    if prev.shape != cur.shape:
        prev = cv2.resize(prev, (cur.shape[1], cur.shape[0]))
    return cv2.addWeighted(prev, alpha, cur, 1.0 - alpha, 0.0)


def load_class_names(model: YOLO, fallback):
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return fallback


def infer_boxes(model: YOLO, img_bgr, conf_th):
    r = model.predict(
        source=img_bgr,
        imgsz=IMGSZ,
        conf=conf_th,
        iou=IOU_NMS,
        device=DEVICE,
        verbose=False
    )[0]

    dets = []
    if r.boxes is None or len(r.boxes) == 0:
        return dets

    xyxy = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    clss = r.boxes.cls.cpu().numpy().astype(int)

    for i in range(len(xyxy)):
        x1, y1, x2, y2 = xyxy[i].tolist()
        dets.append({
            "cls_id": int(clss[i]),
            "conf": float(confs[i]),
            "xyxy": [float(x1), float(y1), float(x2), float(y2)]
        })
    return dets


# ========================
# KEY PART: Force slot order by layout (3 top / 2 bottom)
# ========================
def assign_slots_by_layout_3top2bottom(slot_dets: List[Dict[str, Any]]) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Returns dict: S1..S5 -> det (or None)
    Strategy:
      - Take top 5 by confidence
      - Split into top row (3 smallest cy) and bottom row (2 largest cy)
      - Sort each row by cx left->right
      - Assign S1,S2,S3 and S4,S5
    """
    if not slot_dets:
        return {s: None for s in SLOTS_ORDER}

    cand = sorted(slot_dets, key=lambda d: d["conf"], reverse=True)[:5]
    if len(cand) < 5:
        # still try: sort by cy then cx, assign what we have
        cand_sorted = sorted(cand, key=lambda d: (box_cy(d["xyxy"]), box_cx(d["xyxy"])))
        out = {s: None for s in SLOTS_ORDER}
        for i, d in enumerate(cand_sorted):
            if i < 5:
                out[SLOTS_ORDER[i]] = d
        return out

    # split by cy
    by_cy = sorted(cand, key=lambda d: box_cy(d["xyxy"]))
    top3 = by_cy[:3]
    bot2 = by_cy[3:]

    top3 = sorted(top3, key=lambda d: box_cx(d["xyxy"]))
    bot2 = sorted(bot2, key=lambda d: box_cx(d["xyxy"]))

    return {
        "S1": top3[0],
        "S2": top3[1],
        "S3": top3[2],
        "S4": bot2[0],
        "S5": bot2[1],
    }


# ========================
# Part matching against forced slot boxes
# ========================
def match_parts_to_slots(slot_boxes: Dict[str, List[float]],
                         part_dets: List[Dict[str, Any]],
                         part_names: Dict[int, str]):
    parts = []
    for p in part_dets:
        pname = part_names.get(p["cls_id"], str(p["cls_id"]))
        parts.append({**p, "name": pname})

    slot_result: Dict[str, Dict[str, Any]] = {}
    used_part_idx = set()

    for sname in SLOTS_ORDER:
        sbox = slot_boxes[sname]
        best_iou = 0.0
        best_pi = None

        for pi, p in enumerate(parts):
            if (not ALLOW_MULTI_PART_IN_SLOT) and (pi in used_part_idx):
                continue
            iou = xyxy_iou(sbox, p["xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_pi = pi

        expected_part = EXPECTED.get(sname)

        if best_pi is None or best_iou < IOU_MATCH_TH:
            slot_result[sname] = {
                "status": "EMPTY",
                "expected_part": expected_part,
                "assigned_part": None,
                "iou": float(best_iou),
                "slot_xyxy": sbox,
                "part_xyxy": None
            }
        else:
            assigned_part = parts[best_pi]["name"]
            if not ALLOW_MULTI_PART_IN_SLOT:
                used_part_idx.add(best_pi)
            status = "OK" if assigned_part == expected_part else "WRONG"
            slot_result[sname] = {
                "status": status,
                "expected_part": expected_part,
                "assigned_part": assigned_part,
                "iou": float(best_iou),
                "slot_xyxy": sbox,
                "part_xyxy": parts[best_pi]["xyxy"]
            }

    return slot_result


def draw_overlay(img_bgr: np.ndarray,
                 slot_boxes: Dict[str, List[float]],
                 part_dets: List[Dict[str, Any]],
                 part_names: Dict[int, str],
                 slot_result: Dict[str, Dict[str, Any]]):
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    # parts (blue)
    for p in part_dets:
        x1, y1, x2, y2 = p["xyxy"]
        x1 = int(clamp(round(x1), 0, w - 1))
        y1 = int(clamp(round(y1), 0, h - 1))
        x2 = int(clamp(round(x2), 0, w - 1))
        y2 = int(clamp(round(y2), 0, h - 1))
        pname = part_names.get(p["cls_id"], str(p["cls_id"]))
        label = f"{pname} {p['conf']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(out, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # slots + status
    for sname in SLOTS_ORDER:
        b = slot_boxes[sname]
        x1, y1, x2, y2 = b
        x1i = int(clamp(round(x1), 0, w - 1))
        y1i = int(clamp(round(y1), 0, h - 1))
        x2i = int(clamp(round(x2), 0, w - 1))
        y2i = int(clamp(round(y2), 0, h - 1))

        r = slot_result[sname]
        status = r["status"]
        assigned = r["assigned_part"]
        expected = r["expected_part"]
        iou = r["iou"]

        if status == "OK":
            color = (0, 255, 0)
            label = f"{sname}: OK ({assigned}) IoU={iou:.2f}"
        elif status == "EMPTY":
            color = (0, 255, 255)
            label = f"{sname}: EMPTY (need {expected})"
        else:
            color = (0, 0, 255)
            label = f"{sname}: WRONG (got {assigned}, need {expected}) IoU={iou:.2f}"

        cv2.rectangle(out, (x1i, y1i), (x2i, y2i), color, 3)
        cv2.rectangle(out, (x1i, max(0, y1i - 22)), (x1i + 420, y1i), color, -1)
        cv2.putText(out, label, (x1i + 4, max(16, y1i - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    return out


# ========================
# RTSP capture latest-only
# ========================
def open_rtsp(url: str, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(url)

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, OPENCV_BUFFERSIZE)
    except Exception:
        pass

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class Node:
    def __init__(self):
        self.lock = threading.Lock()
        self.raw: Optional[np.ndarray] = None
        self.raw_ts: Optional[float] = None
        self.raw_count: int = 0

        self.annot: Optional[np.ndarray] = None
        self.annot_ts: Optional[float] = None


def capture_worker(url: str, node: Node, stop: threading.Event):
    cap = None
    count = 0
    print(f"[CAP] Connecting: {url}")

    while not stop.is_set():
        if cap is None or (not cap.isOpened()):
            if cap is not None:
                cap.release()
            cap = open_rtsp(url, DEFAULT_WIDTH, DEFAULT_HEIGHT)
            if not cap.isOpened():
                print(f"[CAP] ❌ Open failed. Retry {RECONNECT_DELAY:.1f}s")
                time.sleep(RECONNECT_DELAY)
                continue
            print("[CAP] ✅ Connected")

        ret, frame = cap.read()
        if not ret or frame is None:
            print("[CAP] ⚠️ Read failed. Reconnecting…")
            cap.release()
            cap = None
            time.sleep(RECONNECT_DELAY)
            continue

        count += 1
        ts = time.time()
        with node.lock:
            node.raw = frame
            node.raw_ts = ts
            node.raw_count = count

    if cap is not None:
        cap.release()
    print("[CAP] Stopped")


def infer_worker(node: Node, stop: threading.Event,
                slot_model: YOLO, part_model: YOLO,
                part_names: Dict[int, str]):
    period = 1.0 / float(PROC_FPS) if PROC_FPS > 0 else 0.0
    next_t = time.time()
    last_seen = 0

    while not stop.is_set():
        now = time.time()
        if period > 0 and now < next_t:
            time.sleep(0.001)
            continue
        next_t = now + period

        with node.lock:
            frame = None if node.raw is None else node.raw.copy()
            raw_ts = node.raw_ts
            raw_count = node.raw_count

        if frame is None:
            continue
        if raw_count == last_seen:
            continue
        last_seen = raw_count

        # detect slots & force layout naming
        slot_dets = infer_boxes(slot_model, frame, CONF_SLOT)
        slot_map = assign_slots_by_layout_3top2bottom(slot_dets)

        # need 5 slot boxes to check properly; if missing, just display placeholders
        if any(slot_map[s] is None for s in SLOTS_ORDER):
            out = frame.copy()
            cv2.putText(out, "Not enough slots detected (need 5).", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, "Not enough slots detected (need 5).", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            with node.lock:
                node.annot = out
                node.annot_ts = raw_ts
            continue

        slot_boxes = {s: slot_map[s]["xyxy"] for s in SLOTS_ORDER}

        # detect parts & match
        part_dets = infer_boxes(part_model, frame, CONF_PART)
        slot_result = match_parts_to_slots(slot_boxes, part_dets, part_names)

        out = draw_overlay(frame, slot_boxes, part_dets, part_names, slot_result)

        counts = {"OK": 0, "WRONG": 0, "EMPTY": 0}
        for s in SLOTS_ORDER:
            counts[slot_result[s]["status"]] += 1
        line = f"OK={counts['OK']} WRONG={counts['WRONG']} EMPTY={counts['EMPTY']} | parts={len(part_dets)}"
        cv2.putText(out, line, (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, line, (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

        with node.lock:
            node.annot = out
            node.annot_ts = raw_ts


def main():
    CAMERA_URL = "rtsp://admin:BWKUYM@192.168.1.144:554/ch1/main"

    if not SLOT_MODEL_PATH.exists():
        raise FileNotFoundError(f"Slot model not found: {SLOT_MODEL_PATH}")
    if not PART_MODEL_PATH.exists():
        raise FileNotFoundError(f"Part model not found: {PART_MODEL_PATH}")

    slot_model = YOLO(str(SLOT_MODEL_PATH))
    part_model = YOLO(str(PART_MODEL_PATH))

    # part names used for labels
    part_names = load_class_names(part_model, {0: "d1", 1: "d2", 2: "d3", 3: "d4", 4: "d5"})

    stop = threading.Event()
    node = Node()

    tcap = threading.Thread(target=capture_worker, args=(CAMERA_URL, node, stop), daemon=True)
    tinf = threading.Thread(target=infer_worker, args=(node, stop, slot_model, part_model, part_names), daemon=True)
    tcap.start()
    tinf.start()

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)

    prev_disp = None
    disp_period = 1.0 / float(DISPLAY_FPS) if DISPLAY_FPS > 0 else 0.0

    try:
        while True:
            loop_start = time.time()
            with node.lock:
                frame = None if node.annot is None else node.annot.copy()
                raw_ts = node.raw_ts
                raw_count = node.raw_count

            if frame is None:
                blank = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
                cv2.putText(blank, "Waiting frames...", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3, cv2.LINE_AA)
                cv2.imshow("Camera", blank)
            else:
                frame_disp = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
                frame_disp = ema_blend(prev_disp, frame_disp, SMOOTH_ALPHA)
                prev_disp = frame_disp

                if raw_ts is not None:
                    age_ms = (time.time() - raw_ts) * 1000.0
                    info = f"raw={raw_count} age={age_ms:.0f}ms | PROC_FPS={PROC_FPS}"
                else:
                    info = f"raw={raw_count}"

                cv2.putText(frame_disp, info, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame_disp, info, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.imshow("Camera", frame_disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if disp_period > 0:
                dt = time.time() - loop_start
                if dt < disp_period:
                    time.sleep(disp_period - dt)

    finally:
        stop.set()
        tcap.join(timeout=1.0)
        tinf.join(timeout=1.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
