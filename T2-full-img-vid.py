# Code2/T2.py
# Two-model pipeline (Images + Videos):
#   - T2-slot.pt: detect slots S1..S5
#   - T2-d.pt   : detect parts d1..d5
# Matching by IoU(part, slot):
#   EMPTY / OK / WRONG per slot
#
# Input:
#   ./Images-2
#   ./Videos
# Output:
#   ./Result-img (annotated images + results_images_check.csv/json)
#   ./Result-vid (annotated videos + results_videos_check.csv/json)
#
# Requirements:
#   pip install ultralytics opencv-python

from pathlib import Path
import json
import csv
import time

import cv2
from ultralytics import YOLO

# =========================
# PATHS (fixed in code)
# =========================
BASE_DIR = Path(__file__).resolve().parent

SLOT_MODEL_PATH = BASE_DIR / "T2-slot.pt"  # S1..S5
PART_MODEL_PATH = BASE_DIR / "T2-d.pt"     # d1..d5

IMAGES_DIR = BASE_DIR / "Images"
VIDEOS_DIR = BASE_DIR / "Videos"

OUT_IMG_DIR = BASE_DIR / "Result-img"
OUT_VID_DIR = BASE_DIR / "Result-vid"

# =========================
# SETTINGS
# =========================
IMGSZ = 640
DEVICE = ""  # ""=auto, "cpu", "0", ...

# per-model conf
CONF_SLOT = 0.25
CONF_PART = 0.25

# model internal NMS IoU (không phải IoU match)
IOU_NMS = 0.70

# Matching settings
IOU_MATCH_TH = 0.20          # IoU(part, slot) >= this -> part considered in slot
ALLOW_MULTI_PART_IN_SLOT = False  # False: 1 part chỉ được gán cho tối đa 1 slot

SAVE_ANNOTATED_IMAGES = True
SAVE_ANNOTATED_VIDEOS = True

# JSON for videos can be huge -> set stride if needed (e.g., 5 means save 1/5 frames to JSON)
VIDEO_JSON_STRIDE = 1

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm", ".m4v"}

# Mapping: slot -> correct part
EXPECTED = {"S1": "d1", "S2": "d2", "S3": "d3", "S4": "d4", "S5": "d5"}


# =========================
# Utils
# =========================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def list_files(folder: Path, exts: set[str]):
    if not folder.exists():
        return []
    files = []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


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


def load_class_names(model: YOLO, fallback: dict[int, str]):
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return fallback


def infer_boxes(model: YOLO, img_bgr, conf_th: float):
    """Return list of dets: {cls_id, conf, xyxy}."""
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
            "det_index": i,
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


def match_parts_to_slots(slot_best, part_dets, part_names):
    """
    slot_best: dict slot_name -> det (one per slot)
    part_dets: list of part dets
    Return slot_result dict.
    """
    parts = []
    for p in part_dets:
        pname = part_names.get(p["cls_id"], str(p["cls_id"]))
        parts.append({**p, "name": pname})

    used_part_idx = set()
    slot_result = {}

    for sname, sdet in slot_best.items():
        sbox = sdet["xyxy"]
        best_iou = 0.0
        best_pi = None

        for pi, p in enumerate(parts):
            if (not ALLOW_MULTI_PART_IN_SLOT) and (pi in used_part_idx):
                continue
            iou = xyxy_iou(sbox, p["xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_pi = pi

        expected_part = EXPECTED.get(sname, None)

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

            status = "OK" if (expected_part is not None and assigned_part == expected_part) else "WRONG"
            slot_result[sname] = {
                "status": status,
                "expected_part": expected_part,
                "assigned_part": assigned_part,
                "iou": float(best_iou),
                "slot_xyxy": sbox,
                "part_xyxy": parts[best_pi]["xyxy"]
            }

    return slot_result


def draw_overlay(img_bgr, slot_best, part_dets, slot_names, part_names, slot_result):
    """Draw parts + slots + per-slot status."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    # Draw parts (BLUE)
    for p in part_dets:
        x1, y1, x2, y2 = p["xyxy"]
        x1 = int(clamp(round(x1), 0, w - 1))
        y1 = int(clamp(round(y1), 0, h - 1))
        x2 = int(clamp(round(x2), 0, w - 1))
        y2 = int(clamp(round(y2), 0, h - 1))

        pname = part_names.get(p["cls_id"], str(p["cls_id"]))
        label = f"{pname} {p['conf']:.2f}"

        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (255, 0, 0), -1)
        cv2.putText(out, label, (x1 + 3, y_text + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    # Draw slots + status (OK=GREEN, EMPTY=YELLOW, WRONG=RED)
    for sname, sdet in slot_best.items():
        x1, y1, x2, y2 = sdet["xyxy"]
        x1 = int(clamp(round(x1), 0, w - 1))
        y1 = int(clamp(round(y1), 0, h - 1))
        x2 = int(clamp(round(x2), 0, w - 1))
        y2 = int(clamp(round(y2), 0, h - 1))

        res = slot_result.get(sname, {})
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
            label = f"{sname}: EMPTY (need {expected})"
        elif status == "OK":
            label = f"{sname}: OK ({assigned}) IoU={iou:.2f}"
        else:
            label = f"{sname}: WRONG (got {assigned}, need {expected}) IoU={iou:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, y_text), (x1 + tw + 6, y_text + th + 6), color, -1)
        cv2.putText(out, label, (x1 + 3, y_text + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    return out


# =========================
# Processing: Images
# =========================
def process_images(slot_model, part_model, slot_names, part_names):
    ensure_dir(OUT_IMG_DIR)

    images = list_files(IMAGES_DIR, IMAGE_EXTS)
    if not images:
        print(f"[IMAGES] No images found in: {IMAGES_DIR}")
        return

    csv_path = OUT_IMG_DIR / "results_images_check.csv"
    json_path = OUT_IMG_DIR / "results_images_check.json"
    all_json = []

    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "image",
            "slot", "status", "expected_part", "assigned_part", "match_iou",
            "slot_x1", "slot_y1", "slot_x2", "slot_y2"
        ])

        for idx, img_path in enumerate(images, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[IMAGES][WARN] Cannot read: {img_path}")
                continue

            h, w = img.shape[:2]

            slot_dets = infer_boxes(slot_model, img, CONF_SLOT)
            slot_best = pick_best_per_class(slot_dets, slot_names)

            part_dets = infer_boxes(part_model, img, CONF_PART)

            slot_result = match_parts_to_slots(slot_best, part_dets, part_names)

            # CSV rows (per slot detected)
            for sname, res in slot_result.items():
                sx1, sy1, sx2, sy2 = res["slot_xyxy"]
                writer.writerow([
                    img_path.name,
                    sname, res["status"], res["expected_part"],
                    (res["assigned_part"] or ""),
                    f"{res['iou']:.6f}",
                    f"{sx1:.3f}", f"{sy1:.3f}", f"{sx2:.3f}", f"{sy2:.3f}"
                ])

            # JSON per image
            all_json.append({
                "image": img_path.name,
                "path": str(img_path),
                "width": w,
                "height": h,
                "slots_detected": list(slot_best.keys()),
                "num_parts_detected": len(part_dets),
                "slot_results": slot_result
            })

            # Annotated image
            if SAVE_ANNOTATED_IMAGES:
                ann = draw_overlay(img, slot_best, part_dets, slot_names, part_names, slot_result)
                cv2.imwrite(str(OUT_IMG_DIR / img_path.name), ann)

            counts = {"OK": 0, "WRONG": 0, "EMPTY": 0}
            for _, r in slot_result.items():
                counts[r["status"]] = counts.get(r["status"], 0) + 1

            print(f"[IMAGES][{idx}/{len(images)}] {img_path.name} | OK={counts['OK']} WRONG={counts['WRONG']} EMPTY={counts['EMPTY']}")

    with open(json_path, "w", encoding="utf-8") as fjson:
        json.dump(all_json, fjson, ensure_ascii=False, indent=2)

    print(f"[IMAGES] DONE -> {OUT_IMG_DIR}")
    print(f"[IMAGES] CSV : {csv_path}")
    print(f"[IMAGES] JSON: {json_path}")


# =========================
# Processing: Videos
# =========================
def process_videos(slot_model, part_model, slot_names, part_names):
    ensure_dir(OUT_VID_DIR)

    videos = list_files(VIDEOS_DIR, VIDEO_EXTS)
    if not videos:
        print(f"[VIDEOS] No videos found in: {VIDEOS_DIR}")
        return

    csv_path = OUT_VID_DIR / "results_videos_check.csv"
    json_path = OUT_VID_DIR / "results_videos_check.json"
    all_json = []

    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "video", "frame_index",
            "slot", "status", "expected_part", "assigned_part", "match_iou"
        ])

        for vid_i, vid_path in enumerate(videos, start=1):
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                print(f"[VIDEOS][WARN] Cannot open: {vid_path}")
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 30.0

            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) else -1

            out_video_path = OUT_VID_DIR / f"{vid_path.stem}_annotated.mp4"
            writer_vid = None
            if SAVE_ANNOTATED_VIDEOS:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer_vid = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))

            vid_json = {
                "video": vid_path.name,
                "path": str(vid_path),
                "fps": fps,
                "width": w,
                "height": h,
                "frame_count": frame_count,
                "frames": []
            }

            frame_idx = 0
            t_start = time.perf_counter()

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # run 2 models
                slot_dets = infer_boxes(slot_model, frame, CONF_SLOT)
                slot_best = pick_best_per_class(slot_dets, slot_names)

                part_dets = infer_boxes(part_model, frame, CONF_PART)

                slot_result = match_parts_to_slots(slot_best, part_dets, part_names)

                # CSV rows per slot
                for sname, res in slot_result.items():
                    writer.writerow([
                        vid_path.name, frame_idx,
                        sname, res["status"], res["expected_part"],
                        (res["assigned_part"] or ""),
                        f"{res['iou']:.6f}"
                    ])

                # JSON per frame (stride to reduce size)
                if VIDEO_JSON_STRIDE <= 1 or (frame_idx % VIDEO_JSON_STRIDE == 0):
                    vid_json["frames"].append({
                        "frame_index": frame_idx,
                        "slot_results": slot_result
                    })

                # write annotated frame
                if SAVE_ANNOTATED_VIDEOS and writer_vid is not None:
                    ann = draw_overlay(frame, slot_best, part_dets, slot_names, part_names, slot_result)
                    writer_vid.write(ann)

                frame_idx += 1
                if frame_idx % 30 == 0:
                    print(f"[VIDEOS][{vid_i}/{len(videos)}] {vid_path.name}: processed {frame_idx} frames...")

            t_end = time.perf_counter()
            cap.release()
            if writer_vid is not None:
                writer_vid.release()

            vid_json["processed_frames"] = frame_idx
            vid_json["elapsed_sec"] = float(t_end - t_start)
            all_json.append(vid_json)

            print(f"[VIDEOS][{vid_i}/{len(videos)}] DONE {vid_path.name}: {frame_idx} frames -> {out_video_path}")

    with open(json_path, "w", encoding="utf-8") as fjson:
        json.dump(all_json, fjson, ensure_ascii=False, indent=2)

    print(f"[VIDEOS] DONE -> {OUT_VID_DIR}")
    print(f"[VIDEOS] CSV : {csv_path}")
    print(f"[VIDEOS] JSON: {json_path}")


def main():
    # checks
    if not SLOT_MODEL_PATH.exists():
        raise FileNotFoundError(f"Slot model not found: {SLOT_MODEL_PATH}")
    if not PART_MODEL_PATH.exists():
        raise FileNotFoundError(f"Part model not found: {PART_MODEL_PATH}")

    # load models
    slot_model = YOLO(str(SLOT_MODEL_PATH))
    part_model = YOLO(str(PART_MODEL_PATH))

    slot_names = load_class_names(slot_model, {0: "S1", 1: "S2", 2: "S3", 3: "S4", 4: "S5"})
    part_names = load_class_names(part_model, {0: "d1", 1: "d2", 2: "d3", 3: "d4", 4: "d5"})

    # run
    process_images(slot_model, part_model, slot_names, part_names)
    process_videos(slot_model, part_model, slot_names, part_names)

    print("\nALL DONE.")


if __name__ == "__main__":
    main()
