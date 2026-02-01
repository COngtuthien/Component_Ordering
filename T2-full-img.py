# Code2/T2.py
# Two-model pipeline:
#   - T2-slot.pt: detect slots S1..S5
#   - T2-d.pt   : detect parts d1..d5
# Use IoU(part_box, slot_box) to decide:
#   EMPTY / OK / WRONG per slot
#
# Input : ./Images-2
# Output: ./Result-img (annotated images + results_check.csv + results_check.json)
#
# Requirements:
#   pip install ultralytics opencv-python

from pathlib import Path
import json
import csv
import cv2
from ultralytics import YOLO

# =========================
# PATHS (fixed in code)
# =========================
BASE_DIR = Path(__file__).resolve().parent
SLOT_MODEL_PATH = BASE_DIR / "T2-slot.pt"  # S1..S5
PART_MODEL_PATH = BASE_DIR / "T2-d.pt"     # d1..d5
IMAGES_DIR = BASE_DIR / "Images"
OUT_DIR = BASE_DIR / "Result-img"

# =========================
# INFERENCE SETTINGS
# =========================
IMGSZ = 640
CONF_SLOT = 0.25
CONF_PART = 0.25
IOU_NMS = 0.70         # model internal IoU (if used by backend)
DEVICE = ""            # ""=auto, "cpu", "0", ...

# Matching settings
IOU_MATCH_TH = 0.20    # IoU(part, slot) >= this -> consider "inside slot"
ALLOW_MULTI_PART_IN_SLOT = False  # if True, will pick best IoU as assigned

SAVE_ANNOTATED = True

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Mapping: slot -> correct part
# S1 -> d1, ... S5 -> d5
EXPECTED = {"S1": "d1", "S2": "d2", "S3": "d3", "S4": "d4", "S5": "d5"}


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def list_images(folder: Path):
    if not folder.exists():
        return []
    files = []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    return sorted(files)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def xyxy_iou(a, b):
    """IoU of two boxes in xyxy float format."""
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
    """Read model.names; else use fallback dict."""
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return fallback


def infer_boxes(model: YOLO, img_bgr, conf_th):
    """Return list of detections: {cls_id, conf, xyxy}."""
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
    """
    Keep only best (highest conf) detection per class name.
    Returns dict: name -> det
    """
    best = {}
    for d in dets:
        name = class_names.get(d["cls_id"], str(d["cls_id"]))
        if (name not in best) or (d["conf"] > best[name]["conf"]):
            best[name] = d
    return best


def match_parts_to_slots(slot_best, part_dets, slot_names, part_names):
    """
    slot_best: dict slot_name -> det (one per slot class)
    part_dets: list of part dets (can be multiple)
    Returns:
      slot_result: dict slot_name -> {
         status, expected_part, assigned_part, iou, slot_xyxy, part_xyxy(optional)
      }
    """
    # Precompute part names
    parts = []
    for p in part_dets:
        pname = part_names.get(p["cls_id"], str(p["cls_id"]))
        parts.append({**p, "name": pname})

    # For each slot, find best matching part by IoU
    slot_result = {}
    used_part_idx = set()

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
            # No part assigned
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


def draw_results(img_bgr, slot_best, part_dets, slot_names, part_names, slot_result):
    """Draw slots, parts, and per-slot status."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    # Draw parts in BLUE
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

    # Draw slots + status in GREEN/RED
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

        # color by status
        if status == "OK":
            color = (0, 255, 0)
        elif status == "EMPTY":
            color = (0, 255, 255)  # yellow
        else:
            color = (0, 0, 255)    # red

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)

        # label line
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


def main():
    # ---- checks ----
    if not SLOT_MODEL_PATH.exists():
        raise FileNotFoundError(f"Slot model not found: {SLOT_MODEL_PATH}")
    if not PART_MODEL_PATH.exists():
        raise FileNotFoundError(f"Part model not found: {PART_MODEL_PATH}")
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Images folder not found: {IMAGES_DIR}")

    ensure_dir(OUT_DIR)

    # ---- load models ----
    slot_model = YOLO(str(SLOT_MODEL_PATH))
    part_model = YOLO(str(PART_MODEL_PATH))

    slot_names = load_class_names(slot_model, {0: "S1", 1: "S2", 2: "S3", 3: "S4", 4: "S5"})
    part_names = load_class_names(part_model, {0: "d1", 1: "d2", 2: "d3", 3: "d4", 4: "d5"})

    images = list_images(IMAGES_DIR)
    if not images:
        print(f"No images found in: {IMAGES_DIR}")
        return

    csv_path = OUT_DIR / "results_check.csv"
    json_path = OUT_DIR / "results_check.json"
    all_json = []

    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "image",
            "slot", "slot_box_x1", "slot_box_y1", "slot_box_x2", "slot_box_y2",
            "status", "expected_part", "assigned_part", "match_iou"
        ])

        for idx, img_path in enumerate(images, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Cannot read image: {img_path}")
                continue

            h, w = img.shape[:2]

            # 1) detect slots and pick best per class (S1..S5)
            slot_dets = infer_boxes(slot_model, img, CONF_SLOT)
            slot_best = pick_best_per_class(slot_dets, slot_names)

            # 2) detect parts (d1..d5) (keep all)
            part_dets = infer_boxes(part_model, img, CONF_PART)

            # 3) match by IoU and decide EMPTY/OK/WRONG
            slot_result = match_parts_to_slots(slot_best, part_dets, slot_names, part_names)

            # Save CSV rows per slot (only slots detected in this image)
            for sname, res in slot_result.items():
                sx1, sy1, sx2, sy2 = res["slot_xyxy"]
                writer.writerow([
                    img_path.name,
                    sname, f"{sx1:.3f}", f"{sy1:.3f}", f"{sx2:.3f}", f"{sy2:.3f}",
                    res["status"], res["expected_part"],
                    (res["assigned_part"] if res["assigned_part"] is not None else ""),
                    f"{res['iou']:.6f}"
                ])

            # JSON per image
            all_json.append({
                "image": img_path.name,
                "path": str(img_path),
                "width": w,
                "height": h,
                "slots_detected": list(slot_best.keys()),
                "num_parts_detected": len(part_dets),
                "slot_results": slot_result,
                "parts": [
                    {
                        "class_name": part_names.get(p["cls_id"], str(p["cls_id"])),
                        "conf": p["conf"],
                        "xyxy": p["xyxy"]
                    } for p in part_dets
                ]
            })

            # Annotated image
            if SAVE_ANNOTATED:
                ann = draw_results(img, slot_best, part_dets, slot_names, part_names, slot_result)
                cv2.imwrite(str(OUT_DIR / img_path.name), ann)

            # Summary for console
            counts = {"OK": 0, "WRONG": 0, "EMPTY": 0}
            for sname, r in slot_result.items():
                counts[r["status"]] = counts.get(r["status"], 0) + 1

            print(f"[{idx}/{len(images)}] {img_path.name} | OK={counts['OK']} WRONG={counts['WRONG']} EMPTY={counts['EMPTY']} | parts={len(part_dets)} slots={len(slot_best)}")

    with open(json_path, "w", encoding="utf-8") as fjson:
        json.dump(all_json, fjson, ensure_ascii=False, indent=2)

    print("\nDONE")
    print(f"Annotated images saved to: {OUT_DIR}")
    print(f"CSV saved:  {csv_path}")
    print(f"JSON saved: {json_path}")


if __name__ == "__main__":
    main()
