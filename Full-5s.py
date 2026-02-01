# stage_4cams_t1_t2_sidebar_complete.py
# 4 RTSP cameras, per-camera inference threads
# - Cam1: T1 status for box1, box2
# - Cam2: T1 status for box3, box4, box5
# - Cam3: T2 status for S1, S2, S3
# - Cam4: T2 status for S4, S5
# Status shown in a sidebar (NOT on bounding boxes).
# NEW: If ALL statuses stay OK continuously for STAGE_OK_SECONDS, show "STAGE COMPLETE".

import os
import time
import threading
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# ========================
# RTSP / DISPLAY CONFIG
# ========================
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720

DISPLAY_W = 1080
DISPLAY_H = 720
SIDEBAR_W = 420

DISPLAY_FPS = 30
RECONNECT_DELAY = 1.0
OPENCV_BUFFERSIZE = 1

# Inference throttling
PROC_FPS_T1 = 12
PROC_FPS_T2 = 12

# Visual smoothing on displayed frames (EMA). 0=off, 0.7..0.85 smooth
SMOOTH_ALPHA = 0.78

# Draw boxes? (status text stays in sidebar)
DRAW_BOXES = True

# ===== NEW: stage complete condition =====
STAGE_OK_SECONDS = 5.0  # giữ OK liên tục đủ 5s

# ========================
# FFmpeg options (RTSP stability)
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
# MODELS / YOLO CONFIG
# ========================
BASE_DIR = Path(__file__).resolve().parent

# T1
T1_BOX_MODEL_PATH = BASE_DIR / "T1-box.pt"
T1_LK_MODEL_PATH  = BASE_DIR / "T1-lk.pt"

# T2
T2_SLOT_MODEL_PATH = BASE_DIR / "T2-slot.pt"
T2_PART_MODEL_PATH = BASE_DIR / "T2-d.pt"

IMGSZ = 640
IOU_NMS = 0.70
DEVICE = ""  # ""=auto, "cpu", "0", ...

# T1 thresholds
CONF_BOX = 0.25
CONF_LK  = 0.25
IOU_MATCH_T1 = 0.20
T1_EXPECTED = {
    "box1": "lk1",
    "box2": "lk2",
    "box3": "lk3",
    "box4": "lk3",
    "box5": "lk3",
}
T1_LK3_BOXES = {"box3", "box4", "box5"}

# T2 thresholds
CONF_SLOT = 0.25
CONF_PART = 0.25
IOU_MATCH_T2 = 0.20
ALLOW_MULTI_PART_IN_SLOT = False
T2_SLOTS_ORDER = ["S1", "S2", "S3", "S4", "S5"]
T2_EXPECTED = {"S1": "d1", "S2": "d2", "S3": "d3", "S4": "d4", "S5": "d5"}


# ========================
# COMMON UTILS
# ========================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def xyxy_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union

def load_class_names(model: YOLO, fallback: Dict[int, str]) -> Dict[int, str]:
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return fallback

def infer_boxes(model: YOLO, img_bgr: np.ndarray, conf_th: float):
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

def pick_best_per_class(dets, class_names: Dict[int, str]):
    best = {}
    for d in dets:
        name = class_names.get(d["cls_id"], str(d["cls_id"]))
        if (name not in best) or (d["conf"] > best[name]["conf"]):
            best[name] = d
    return best

def ema_blend(prev: Optional[np.ndarray], cur: np.ndarray, alpha: float) -> np.ndarray:
    if prev is None or alpha <= 0.0:
        return cur
    if prev.shape != cur.shape:
        prev = cv2.resize(prev, (cur.shape[1], cur.shape[0]))
    return cv2.addWeighted(prev, alpha, cur, 1.0 - alpha, 0.0)

def status_color(status: str) -> Tuple[int, int, int]:
    # BGR
    if status == "OK":
        return (0, 200, 0)
    if status == "WRONG":
        return (0, 0, 255)
    if status == "EMPTY":
        return (0, 220, 220)
    if status == "MISSING":
        return (180, 180, 180)
    if status == "ERR":
        return (0, 120, 255)
    return (200, 200, 200)

def make_sidebar(title: str,
                 lines: List[Tuple[str, str]],
                 h: int,
                 w: int = SIDEBAR_W,
                 stage_complete: bool = False,
                 ok_progress: float = 0.0) -> np.ndarray:
    """
    lines: list of (label, status) e.g. ("box1", "EMPTY")
    stage_complete: if True, show STAGE COMPLETE
    ok_progress: seconds of continuous OK (for this stage), used for progress display
    """
    panel = np.zeros((h, w, 3), dtype=np.uint8)
    panel[:] = (22, 22, 22)

    y = 35
    cv2.putText(panel, title, (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    y += 25
    cv2.line(panel, (10, y), (w - 10, y), (80, 80, 80), 1)
    y += 28

    for name, st in lines:
        col = status_color(st)
        cv2.rectangle(panel, (12, y - 16), (28, y), col, -1)
        cv2.putText(panel, f"{name:>4} : {st}", (40, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
        y += 34

    # progress / complete section
    y += 10
    cv2.line(panel, (10, y), (w - 10, y), (80, 80, 80), 1)
    y += 30

    if stage_complete:
        cv2.putText(panel, "STAGE COMPLETE", (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 220, 0), 3, cv2.LINE_AA)
    else:
        # show progress bar and time
        t = clamp(ok_progress, 0.0, STAGE_OK_SECONDS)
        frac = 0.0 if STAGE_OK_SECONDS <= 0 else (t / STAGE_OK_SECONDS)

        cv2.putText(panel, f"OK hold: {t:.1f}/{STAGE_OK_SECONDS:.0f}s", (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2, cv2.LINE_AA)
        y += 20

        bar_x1, bar_y1 = 12, y + 10
        bar_x2, bar_y2 = w - 12, y + 28
        cv2.rectangle(panel, (bar_x1, bar_y1), (bar_x2, bar_y2), (70, 70, 70), 2)

        fill_w = int((bar_x2 - bar_x1 - 4) * frac)
        if fill_w > 0:
            cv2.rectangle(panel, (bar_x1 + 2, bar_y1 + 2),
                          (bar_x1 + 2 + fill_w, bar_y2 - 2), (0, 200, 0), -1)

    return panel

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


# ========================
# T1 LOGIC (box + lk)
# ========================
def t1_greedy_assign(boxes, parts, iou_th: float):
    pairs = []
    for bname, bdet in boxes:
        for pi, pdet in parts:
            iou = xyxy_iou(bdet["xyxy"], pdet["xyxy"])
            pairs.append((iou, bname, pi))
    pairs.sort(key=lambda x: x[0], reverse=True)

    used_boxes, used_parts = set(), set()
    assign = {bname: (None, 0.0) for bname, _ in boxes}

    for iou, bname, pi in pairs:
        if iou < iou_th:
            break
        if bname in used_boxes or pi in used_parts:
            continue
        assign[bname] = (pi, float(iou))
        used_boxes.add(bname)
        used_parts.add(pi)

    return assign

def t1_match_lk_to_boxes(box_best: Dict[str, Any], lk_dets: List[Dict[str, Any]], lk_names: Dict[int, str]):
    lk_list = []
    for p in lk_dets:
        pname = lk_names.get(p["cls_id"], str(p["cls_id"]))
        lk_list.append({**p, "name": pname})

    lk_by_idx = {i: lk_list[i] for i in range(len(lk_list))}
    lk3_parts = [(i, lk_by_idx[i]) for i in lk_by_idx if lk_by_idx[i]["name"] == "lk3"]
    all_parts = [(i, lk_by_idx[i]) for i in lk_by_idx]

    results = {}

    lk3_boxes = [(bname, bdet) for bname, bdet in box_best.items() if bname in T1_LK3_BOXES]
    lk3_assign = t1_greedy_assign(lk3_boxes, lk3_parts, IOU_MATCH_T1) if lk3_boxes else {}

    for bname, bdet in box_best.items():
        expected = T1_EXPECTED.get(bname)

        assigned_name = None
        best_iou = 0.0

        if bname in T1_LK3_BOXES:
            pi, iou = lk3_assign.get(bname, (None, 0.0))
            best_iou = float(iou)
            if pi is not None and best_iou >= IOU_MATCH_T1:
                assigned_name = lk_by_idx[pi]["name"]
        else:
            best_pi = None
            for pi, pdet in all_parts:
                iou = xyxy_iou(bdet["xyxy"], pdet["xyxy"])
                if iou > best_iou:
                    best_iou = float(iou)
                    best_pi = pi
            if best_pi is not None and best_iou >= IOU_MATCH_T1:
                assigned_name = lk_by_idx[best_pi]["name"]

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
        }

    return results

def t1_draw_boxes(img: np.ndarray, box_best: Dict[str, Any]):
    out = img.copy()
    h, w = out.shape[:2]
    for bname, bdet in box_best.items():
        x1, y1, x2, y2 = bdet["xyxy"]
        x1 = int(clamp(round(x1), 0, w - 1))
        y1 = int(clamp(round(y1), 0, h - 1))
        x2 = int(clamp(round(x2), 0, w - 1))
        y2 = int(clamp(round(y2), 0, h - 1))
        cv2.rectangle(out, (x1, y1), (x2, y2), (80, 80, 255), 2)
        cv2.putText(out, bname, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ========================
# T2 LOGIC (slot forced order + parts)
# ========================
def box_cx(b): return (b[0] + b[2]) * 0.5
def box_cy(b): return (b[1] + b[3]) * 0.5

def t2_assign_slots_by_layout_3top2bottom(slot_dets: List[Dict[str, Any]]) -> Dict[str, Optional[Dict[str, Any]]]:
    if not slot_dets:
        return {s: None for s in T2_SLOTS_ORDER}

    cand = sorted(slot_dets, key=lambda d: d["conf"], reverse=True)[:5]
    if len(cand) < 5:
        cand_sorted = sorted(cand, key=lambda d: (box_cy(d["xyxy"]), box_cx(d["xyxy"])))
        out = {s: None for s in T2_SLOTS_ORDER}
        for i, d in enumerate(cand_sorted):
            if i < 5:
                out[T2_SLOTS_ORDER[i]] = d
        return out

    by_cy = sorted(cand, key=lambda d: box_cy(d["xyxy"]))
    top3 = sorted(by_cy[:3], key=lambda d: box_cx(d["xyxy"]))
    bot2 = sorted(by_cy[3:], key=lambda d: box_cx(d["xyxy"]))

    return {"S1": top3[0], "S2": top3[1], "S3": top3[2], "S4": bot2[0], "S5": bot2[1]}

def t2_match_parts_to_slots(slot_boxes: Dict[str, List[float]],
                           part_dets: List[Dict[str, Any]],
                           part_names: Dict[int, str]):
    parts = []
    for p in part_dets:
        pname = part_names.get(p["cls_id"], str(p["cls_id"]))
        parts.append({**p, "name": pname})

    slot_result: Dict[str, Dict[str, Any]] = {}
    used_part_idx = set()

    for sname in T2_SLOTS_ORDER:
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

        expected_part = T2_EXPECTED.get(sname)

        if best_pi is None or best_iou < IOU_MATCH_T2:
            slot_result[sname] = {
                "status": "EMPTY",
                "expected_part": expected_part,
                "assigned_part": None,
                "iou": float(best_iou),
                "slot_xyxy": sbox,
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
            }

    return slot_result

def t2_draw_boxes(img: np.ndarray, slot_boxes: Dict[str, List[float]]):
    out = img.copy()
    h, w = out.shape[:2]
    for sname in T2_SLOTS_ORDER:
        b = slot_boxes[sname]
        x1, y1, x2, y2 = b
        x1 = int(clamp(round(x1), 0, w - 1))
        y1 = int(clamp(round(y1), 0, h - 1))
        x2 = int(clamp(round(x2), 0, w - 1))
        y2 = int(clamp(round(y2), 0, h - 1))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(out, sname, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ========================
# PIPELINES PER CAMERA
# ========================
def pipeline_t1(frame: np.ndarray,
                box_model: YOLO, lk_model: YOLO,
                box_names: Dict[int, str], lk_names: Dict[int, str],
                only_boxes: List[str]) -> Tuple[np.ndarray, Dict[str, str]]:
    box_dets = infer_boxes(box_model, frame, CONF_BOX)
    box_best = pick_best_per_class(box_dets, box_names)

    lk_dets = infer_boxes(lk_model, frame, CONF_LK)
    box_result = t1_match_lk_to_boxes(box_best, lk_dets, lk_names)

    vis = t1_draw_boxes(frame, box_best) if DRAW_BOXES else frame.copy()

    status_map: Dict[str, str] = {}
    for b in only_boxes:
        if b in box_result:
            status_map[b] = box_result[b]["status"]
        else:
            status_map[b] = "MISSING"

    return vis, status_map

def pipeline_t2(frame: np.ndarray,
                slot_model: YOLO, part_model: YOLO,
                part_names: Dict[int, str],
                only_slots: List[str]) -> Tuple[np.ndarray, Dict[str, str]]:
    slot_dets = infer_boxes(slot_model, frame, CONF_SLOT)
    slot_map = t2_assign_slots_by_layout_3top2bottom(slot_dets)

    if any(slot_map[s] is None for s in T2_SLOTS_ORDER):
        vis = frame.copy()
        status_map = {s: "MISSING" for s in only_slots}
        return vis, status_map

    slot_boxes = {s: slot_map[s]["xyxy"] for s in T2_SLOTS_ORDER}

    part_dets = infer_boxes(part_model, frame, CONF_PART)
    slot_result = t2_match_parts_to_slots(slot_boxes, part_dets, part_names)

    vis = t2_draw_boxes(frame, slot_boxes) if DRAW_BOXES else frame.copy()

    status_map: Dict[str, str] = {}
    for s in only_slots:
        status_map[s] = slot_result[s]["status"] if s in slot_result else "MISSING"

    return vis, status_map


# ========================
# MULTI-CAM THREADING
# ========================
class CamNode:
    def __init__(self):
        self.lock = threading.Lock()
        self.raw: Optional[np.ndarray] = None
        self.raw_ts: Optional[float] = None
        self.raw_count: int = 0

        self.disp: Optional[np.ndarray] = None
        self.disp_ts: Optional[float] = None


def capture_worker(url: str, node: CamNode, stop: threading.Event, cam_idx: int):
    cap = None
    count = 0
    print(f"[CAP cam{cam_idx}] Connecting: {url}")

    while not stop.is_set():
        if cap is None or (not cap.isOpened()):
            if cap is not None:
                cap.release()
            cap = open_rtsp(url, DEFAULT_WIDTH, DEFAULT_HEIGHT)
            if not cap.isOpened():
                print(f"[CAP cam{cam_idx}] ❌ Open failed. Retry {RECONNECT_DELAY:.1f}s")
                time.sleep(RECONNECT_DELAY)
                continue
            print(f"[CAP cam{cam_idx}] ✅ Connected")

        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"[CAP cam{cam_idx}] ⚠️ Read failed. Reconnecting…")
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
    print(f"[CAP cam{cam_idx}] Stopped")


def infer_worker(cam_idx: int,
                node: CamNode,
                stop: threading.Event,
                mode: str,
                title: str,
                keys: List[str],
                t1_models=None, t2_models=None):
    """
    mode: "T1" or "T2"
    keys: subset to show on sidebar (box1.. or S1..)
    """
    last_seen = 0
    period = 1.0 / float(PROC_FPS_T1 if mode == "T1" else PROC_FPS_T2)
    next_t = time.time()

    prev_disp = None

    # ===== NEW: stage-complete timer state per cam =====
    ok_start_ts: Optional[float] = None
    stage_complete = False

    while not stop.is_set():
        now = time.time()
        if now < next_t:
            time.sleep(0.001)
            continue
        next_t = now + period

        with node.lock:
            frame = None if node.raw is None else node.raw.copy()
            raw_ts = node.raw_ts
            raw_count = node.raw_count

        if frame is None or raw_count == last_seen:
            continue
        last_seen = raw_count

        try:
            if mode == "T1":
                box_model, lk_model, box_names, lk_names = t1_models
                vis, status_map = pipeline_t1(frame, box_model, lk_model, box_names, lk_names, keys)
            else:
                slot_model, part_model, part_names = t2_models
                vis, status_map = pipeline_t2(frame, slot_model, part_model, part_names, keys)
        except Exception as e:
            vis = frame.copy()
            status_map = {k: "ERR" for k in keys}
            cv2.putText(vis, f"Infer error: {str(e)[:60]}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

        # ===== NEW: update stage complete logic =====
        all_ok = all(status_map.get(k) == "OK" for k in keys)
        now2 = time.time()

        if all_ok:
            if ok_start_ts is None:
                ok_start_ts = now2
            if (now2 - ok_start_ts) >= STAGE_OK_SECONDS:
                stage_complete = True
        else:
            ok_start_ts = None
            stage_complete = False

        ok_progress = 0.0 if ok_start_ts is None else (now2 - ok_start_ts)

        # Resize for display
        vis_disp = cv2.resize(vis, (DISPLAY_W, DISPLAY_H))

        # Sidebar
        lines = [(k, status_map.get(k, "MISSING")) for k in keys]
        panel = make_sidebar(title, lines, DISPLAY_H, SIDEBAR_W,
                             stage_complete=stage_complete, ok_progress=ok_progress)

        composed = np.hstack([vis_disp, panel])

        # Smooth UI (optional)
        composed = ema_blend(prev_disp, composed, SMOOTH_ALPHA)
        prev_disp = composed

        # Header info
        age_ms = (time.time() - raw_ts) * 1000.0 if raw_ts is not None else 0.0
        info = f"raw={raw_count} age={age_ms:.0f}ms | {mode}"
        cv2.putText(composed, info, (18, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(composed, info, (18, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        # ===== NEW: also stamp on image area (optional, easy to see) =====
        if stage_complete:
            x = 20
            y = DISPLAY_H - 30
            cv2.putText(composed, "STAGE COMPLETE", (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(composed, "STAGE COMPLETE", (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 220, 0), 3, cv2.LINE_AA)

        with node.lock:
            node.disp = composed
            node.disp_ts = raw_ts


# ========================
# MAIN
# ========================
def main():
    CAMERA_URLS = [
        "rtsp://admin:CPSFLT@192.168.1.160:554/ch1/main",  # Camera 1
        "rtsp://admin:DVCLRQ@192.168.1.116:554/ch1/main",  # Camera 2
        "rtsp://admin:BWKUYM@192.168.1.144:554/ch1/main",  # Camera 3
        "rtsp://admin:KXILGD@192.168.1.152:554/ch1/main",  # Camera 4
    ]

    for p in [T1_BOX_MODEL_PATH, T1_LK_MODEL_PATH, T2_SLOT_MODEL_PATH, T2_PART_MODEL_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Model not found: {p}")

    # load models once
    box_model  = YOLO(str(T1_BOX_MODEL_PATH))
    lk_model   = YOLO(str(T1_LK_MODEL_PATH))
    slot_model = YOLO(str(T2_SLOT_MODEL_PATH))
    part_model = YOLO(str(T2_PART_MODEL_PATH))

    box_names = load_class_names(box_model, {0: "box1", 1: "box2", 2: "box3", 3: "box4", 4: "box5"})
    lk_names  = load_class_names(lk_model,  {0: "lk1", 1: "lk2", 2: "lk3"})  # lowercase
    part_names = load_class_names(part_model, {0: "d1", 1: "d2", 2: "d3", 3: "d4", 4: "d5"})

    nodes = [CamNode() for _ in range(4)]
    stop = threading.Event()

    # capture threads
    cap_threads = []
    for i, url in enumerate(CAMERA_URLS, start=1):
        t = threading.Thread(target=capture_worker, args=(url, nodes[i-1], stop, i), daemon=True)
        t.start()
        cap_threads.append(t)

    # inference threads mapping
    t1_pack = (box_model, lk_model, box_names, lk_names)
    t2_pack = (slot_model, part_model, part_names)

    inf_cfg = [
        ("T1", "CAM1 - T1 (box1, box2)", ["box1", "box2"], t1_pack, None),
        ("T1", "CAM2 - T1 (box3, box4, box5)", ["box3", "box4", "box5"], t1_pack, None),
        ("T2", "CAM3 - T2 (S1, S2, S3)", ["S1", "S2", "S3"], None, t2_pack),
        ("T2", "CAM4 - T2 (S4, S5)", ["S4", "S5"], None, t2_pack),
    ]

    inf_threads = []
    for cam_idx in range(1, 5):
        mode, title, keys, t1m, t2m = inf_cfg[cam_idx - 1]
        t = threading.Thread(
            target=infer_worker,
            args=(cam_idx, nodes[cam_idx - 1], stop, mode, title, keys, t1m, t2m),
            daemon=True
        )
        t.start()
        inf_threads.append(t)

    # windows
    win_names = [f"Stage Cam {i}" for i in range(1, 5)]
    for wn in win_names:
        cv2.namedWindow(wn, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(wn, DISPLAY_W + SIDEBAR_W, DISPLAY_H)

    # place windows (optional)
    try:
        cv2.moveWindow(win_names[0], 20, 40)
        cv2.moveWindow(win_names[1], 40 + DISPLAY_W + SIDEBAR_W, 40)
        cv2.moveWindow(win_names[2], 20, 80 + DISPLAY_H)
        cv2.moveWindow(win_names[3], 40 + DISPLAY_W + SIDEBAR_W, 80 + DISPLAY_H)
    except Exception:
        pass

    disp_period = 1.0 / float(DISPLAY_FPS) if DISPLAY_FPS > 0 else 0.0

    try:
        while True:
            loop_start = time.time()

            for i in range(4):
                with nodes[i].lock:
                    frame = None if nodes[i].disp is None else nodes[i].disp.copy()

                if frame is None:
                    blank = np.zeros((DISPLAY_H, DISPLAY_W + SIDEBAR_W, 3), dtype=np.uint8)
                    cv2.putText(blank, f"{win_names[i]}: Waiting...", (30, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3, cv2.LINE_AA)
                    cv2.imshow(win_names[i], blank)
                else:
                    cv2.imshow(win_names[i], frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if disp_period > 0:
                dt = time.time() - loop_start
                if dt < disp_period:
                    time.sleep(disp_period - dt)

    finally:
        stop.set()
        for t in cap_threads:
            t.join(timeout=1.0)
        for t in inf_threads:
            t.join(timeout=1.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
