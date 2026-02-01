"""
T1 Realtime Checker (RTSP + 2 YOLO models)
- Model 1: T1-box.pt detect box1..box5 (keep best per class)
- Model 2: T1-lk.pt  detect lk1, lk2, lk3 (keep all)  <-- lowercase
- Decide per box: EMPTY / OK / WRONG using IoU(part_box, box_box)
- Special: box3..box5 match ONLY lk3 and do 1-1 assignment (greedy IoU)

No saving images/csv/json. Just show realtime window.

Requirements:
  pip install ultralytics opencv-python numpy
"""

import os
import time
import threading
from pathlib import Path
from typing import List, Optional, Dict, Any

import cv2
import numpy as np
from ultralytics import YOLO

# ========================
# CAMERA CONFIG
# ========================
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DISPLAY_W = 1080
DISPLAY_H = 720

RECONNECT_DELAY = 1.0
READ_FAIL_SLEEP = 0.01
OPENCV_BUFFERSIZE = 1

# ========================
# FFMPEG OPTIONS (RTSP stability)
# ========================
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|max_delay;500000"
)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

# ========================
# YOLO CONFIG
# ========================
BASE_DIR = Path(__file__).resolve().parent
BOX_MODEL_PATH = BASE_DIR / "T1-box.pt"
LK_MODEL_PATH = BASE_DIR / "T1-lk.pt"

IMGSZ = 640
CONF_BOX = 0.25
CONF_LK = 0.25
IOU_NMS = 0.70
DEVICE = ""  # ""=auto, "cpu", "0", ...

IOU_MATCH_TH = 0.20

# Expected mapping (lowercase!)
EXPECTED = {
    "box1": "lk1",
    "box2": "lk2",
    "box3": "lk3",
    "box4": "lk3",
    "box5": "lk3",
}
LK3_BOXES = {"box3", "box4", "box5"}


# ========================
# UTILS
# ========================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def xyxy_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def load_class_names(model: YOLO, fallback):
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return fallback


def infer_boxes(model: YOLO, img_bgr, conf_th):
    """Return list of dets: {cls_id, conf, xyxy}"""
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


def pick_best_per_class(dets, class_names):
    """Keep best (highest conf) detection per class name."""
    best = {}
    for d in dets:
        name = class_names.get(d["cls_id"], str(d["cls_id"]))
        if (name not in best) or (d["conf"] > best[name]["conf"]):
            best[name] = d
    return best


def greedy_assign(boxes, parts):
    """
    Greedy maximum IoU matching 1-1 between boxes and parts.
    boxes: list of (box_name, box_det)
    parts: list of (part_idx, part_det)
    Returns: dict box_name -> (part_idx or None, best_iou)
    """
    pairs = []
    for bname, bdet in boxes:
        for pi, pdet in parts:
            iou = xyxy_iou(bdet["xyxy"], pdet["xyxy"])
            pairs.append((iou, bname, pi))
    pairs.sort(key=lambda x: x[0], reverse=True)

    used_boxes = set()
    used_parts = set()
    assign = {bname: (None, 0.0) for bname, _ in boxes}

    for iou, bname, pi in pairs:
        if iou < IOU_MATCH_TH:
            break
        if bname in used_boxes or pi in used_parts:
            continue
        assign[bname] = (pi, float(iou))
        used_boxes.add(bname)
        used_parts.add(pi)

    return assign


def match_lk_to_boxes(box_best, lk_dets, lk_names):
    """
    Special logic:
      - box1,box2: match with ANY lk by best IoU (then check class correctness)
      - box3..5: match ONLY with lk3 detections and do 1-1 assignment (greedy IoU)
    """
    lk_list = []
    for p in lk_dets:
        pname = lk_names.get(p["cls_id"], str(p["cls_id"]))
        lk_list.append({**p, "name": pname})

    lk_by_idx = {i: lk_list[i] for i in range(len(lk_list))}
    lk3_parts = [(i, lk_by_idx[i]) for i in lk_by_idx if lk_by_idx[i]["name"] == "lk3"]
    all_parts = [(i, lk_by_idx[i]) for i in lk_by_idx]

    results = {}

    lk3_boxes = [(bname, bdet) for bname, bdet in box_best.items() if bname in LK3_BOXES]
    lk3_assign = greedy_assign(lk3_boxes, lk3_parts) if lk3_boxes else {}

    for bname, bdet in box_best.items():
        expected = EXPECTED.get(bname)

        assigned_name = None
        assigned_xyxy = None
        best_iou = 0.0

        if bname in LK3_BOXES:
            pi, iou = lk3_assign.get(bname, (None, 0.0))
            best_iou = float(iou)
            if pi is not None and best_iou >= IOU_MATCH_TH:
                assigned_name = lk_by_idx[pi]["name"]  # should be lk3
                assigned_xyxy = lk_by_idx[pi]["xyxy"]
        else:
            best_pi = None
            for pi, pdet in all_parts:
                iou = xyxy_iou(bdet["xyxy"], pdet["xyxy"])
                if iou > best_iou:
                    best_iou = float(iou)
                    best_pi = pi
            if best_pi is not None and best_iou >= IOU_MATCH_TH:
                assigned_name = lk_by_idx[best_pi]["name"]
                assigned_xyxy = lk_by_idx[best_pi]["xyxy"]

        if assigned_name is None:
            status = "EMPTY"
        else:
            status = "OK" if (expected is not None and assigned_name == expected) else "WRONG"

        results[bname] = {
            "status": status,
            "expected_part": expected,
            "assigned_part": assigned_name,
            "iou": float(best_iou),
            "box_xyxy": bdet["xyxy"],
            "part_xyxy": assigned_xyxy
        }

    return results


def draw_results(img_bgr, box_best, lk_dets, box_names, lk_names, box_result):
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    # Draw LK parts (blue)
    for p in lk_dets:
        x1, y1, x2, y2 = p["xyxy"]
        x1 = int(clamp(round(x1), 0, w - 1))
        y1 = int(clamp(round(y1), 0, h - 1))
        x2 = int(clamp(round(x2), 0, w - 1))
        y2 = int(clamp(round(y2), 0, h - 1))
        pname = lk_names.get(p["cls_id"], str(p["cls_id"]))
        label = f"{pname} {p['conf']:.2f}"

        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (255, 0, 0), -1)
        cv2.putText(out, label, (x1 + 3, y_text + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    # Draw boxes + status
    for bname, bdet in box_best.items():
        x1, y1, x2, y2 = bdet["xyxy"]
        x1 = int(clamp(round(x1), 0, w - 1))
        y1 = int(clamp(round(y1), 0, h - 1))
        x2 = int(clamp(round(x2), 0, w - 1))
        y2 = int(clamp(round(y2), 0, h - 1))

        res = box_result.get(bname, {})
        status = res.get("status", "UNKNOWN")
        assigned = res.get("assigned_part", None)
        expected = res.get("expected_part", None)
        iou = res.get("iou", 0.0)

        if status == "OK":
            color = (0, 255, 0)
        elif status == "EMPTY":
            color = (0, 255, 255)
        else:
            color = (0, 0, 255)

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)

        if status == "EMPTY":
            label = f"{bname}: EMPTY (need {expected})"
        elif status == "OK":
            label = f"{bname}: OK ({assigned}) IoU={iou:.2f}"
        else:
            label = f"{bname}: WRONG (got {assigned}, need {expected}) IoU={iou:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, y_text), (x1 + tw + 6, y_text + th + 6), color, -1)
        cv2.putText(out, label, (x1 + 3, y_text + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    return out


# ========================
# CAMERA THREAD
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


class SharedFrame:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame: Optional[np.ndarray] = None
        self.ts: Optional[float] = None
        self.count: int = 0


def camera_worker(url: str, shared: SharedFrame, stop_event: threading.Event):
    print(f"[CAM] Connecting: {url}")
    cap = None
    c = 0

    while not stop_event.is_set():
        if cap is None or (not cap.isOpened()):
            if cap is not None:
                cap.release()
            cap = open_rtsp(url, DEFAULT_WIDTH, DEFAULT_HEIGHT)
            if not cap.isOpened():
                print(f"[CAM] ❌ Open failed. Retry in {RECONNECT_DELAY:.1f}s")
                time.sleep(RECONNECT_DELAY)
                continue
            print("[CAM] ✅ Connected")

        ret, frame = cap.read()
        if not ret or frame is None:
            print("[CAM] ⚠️ Read failed. Reconnecting…")
            cap.release()
            cap = None
            time.sleep(RECONNECT_DELAY)
            continue

        c += 1
        ts = time.time()
        with shared.lock:
            shared.frame = frame
            shared.ts = ts
            shared.count = c

        time.sleep(READ_FAIL_SLEEP)

    if cap is not None:
        cap.release()
    print("[CAM] Stopped")


# ========================
# MAIN
# ========================
def main():
    CAMERA_URL = "rtsp://admin:BWKUYM@192.168.1.144:554/ch1/main"

    if not BOX_MODEL_PATH.exists():
        raise FileNotFoundError(f"Box model not found: {BOX_MODEL_PATH}")
    if not LK_MODEL_PATH.exists():
        raise FileNotFoundError(f"LK model not found: {LK_MODEL_PATH}")

    box_model = YOLO(str(BOX_MODEL_PATH))
    lk_model = YOLO(str(LK_MODEL_PATH))

    box_names = load_class_names(box_model, {0: "box1", 1: "box2", 2: "box3", 3: "box4", 4: "box5"})
    # LK names lowercase!
    lk_names = load_class_names(lk_model, {0: "lk1", 1: "lk2", 2: "lk3"})

    shared = SharedFrame()
    stop_event = threading.Event()
    t = threading.Thread(target=camera_worker, args=(CAMERA_URL, shared, stop_event), daemon=True)
    t.start()

    cv2.namedWindow("T1 Realtime", cv2.WINDOW_NORMAL)

    last_count = 0
    try:
        while True:
            with shared.lock:
                frame = None if shared.frame is None else shared.frame.copy()
                ts = shared.ts
                cnt = shared.count

            if frame is None:
                blank = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
                cv2.putText(blank, "Waiting camera...", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3, cv2.LINE_AA)
                cv2.imshow("T1 Realtime", blank)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            if cnt == last_count:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            last_count = cnt

            # detect
            box_dets = infer_boxes(box_model, frame, CONF_BOX)
            box_best = pick_best_per_class(box_dets, box_names)

            lk_dets = infer_boxes(lk_model, frame, CONF_LK)

            box_result = match_lk_to_boxes(box_best, lk_dets, lk_names)

            out = draw_results(frame, box_best, lk_dets, box_names, lk_names, box_result)

            counts = {"OK": 0, "WRONG": 0, "EMPTY": 0}
            for _, r in box_result.items():
                counts[r["status"]] = counts.get(r["status"], 0) + 1

            age_ms = (time.time() - ts) * 1000.0 if ts is not None else 0.0
            head = f"frame={cnt} age={age_ms:.0f}ms | OK={counts['OK']} WRONG={counts['WRONG']} EMPTY={counts['EMPTY']} | lk={len(lk_dets)} boxes={len(box_best)}"
            cv2.putText(out, head, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, head, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

            out_disp = cv2.resize(out, (DISPLAY_W, DISPLAY_H))
            cv2.imshow("T1 Realtime", out_disp)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        stop_event.set()
        t.join(timeout=2.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
