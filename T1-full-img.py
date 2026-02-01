# Code2/T1_check.py
# Two-model pipeline:
#   - T1-box.pt: detect box1..box5
#   - T1-lk.pt : detect LK1,LK2,LK3
# Decide per box: EMPTY / OK / WRONG using IoU(part_box, box_box)
#
# Mapping:
#   box1 -> LK1
#   box2 -> LK2
#   box3 -> LK3
#   box4 -> LK3
#   box5 -> LK3   (typically 3 LK3 instances)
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
BOX_MODEL_PATH  = BASE_DIR / "T1-box.pt"   # box1..box5
LK_MODEL_PATH   = BASE_DIR / "T1-lk.pt"    # LK1,LK2,LK3
IMAGES_DIR      = BASE_DIR / "Images-2"
OUT_DIR         = BASE_DIR / "Result-img"

# =========================
# INFERENCE SETTINGS
# =========================
IMGSZ = 640
CONF_BOX = 0.25
CONF_LK  = 0.25
IOU_NMS  = 0.70
DEVICE   = ""     # ""=auto, "cpu", "0", ...

# Matching settings
IOU_MATCH_TH = 0.20
SAVE_ANNOTATED = True

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Expected mapping
EXPECTED = {
    "box1": "LK1",
    "box2": "LK2",
    "box3": "LK3",
    "box4": "LK3",
    "box5": "LK3",
}

# For LK3 assignment group
LK3_BOXES = {"box3", "box4", "box5"}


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
    Returns dict: class_name -> det
    """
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
    Returns:
      assign: dict box_name -> (part_idx or None, best_iou)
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


def match_lk_to_boxes(box_best, lk_dets, box_names, lk_names):
    """
    Special logic:
      - box1,box2: match with ANY lk by best IoU (then check class correctness)
      - box3..5: match ONLY with LK3 detections and do 1-1 assignment (greedy by IoU)
    """
    # Decorate LK dets with name
    lk_list = []
    for p in lk_dets:
        pname = lk_names.get(p["cls_id"], str(p["cls_id"]))
        lk_list.append({**p, "name": pname})

    # Indexable list
    lk_by_idx = {i: lk_list[i] for i in range(len(lk_list))}

    # Split LK3 and non-LK3
    lk3_parts = [(i, lk_by_idx[i]) for i in lk_by_idx if lk_by_idx[i]["name"] == "LK3"]
    all_parts = [(i, lk_by_idx[i]) for i in lk_by_idx]

    results = {}

    # ----- group assignment for box3..5 using LK3 only -----
    lk3_boxes = [(bname, bdet) for bname, bdet in box_best.items() if bname in LK3_BOXES]
    if lk3_boxes:
        lk3_assign = greedy_assign(lk3_boxes, lk3_parts)
    else:
        lk3_assign = {}

    # ----- for each box, decide -----
    for bname, bdet in box_best.items():
        expected = EXPECTED.get(bname)

        # default
        assigned_name = None
        assigned_xyxy = None
        best_iou = 0.0

        if bname in LK3_BOXES:
            # use LK3-only assignment
            pi, iou = lk3_assign.get(bname, (None, 0.0))
            best_iou = float(iou)
            if pi is not None and best_iou >= IOU_MATCH_TH:
                assigned_name = lk_by_idx[pi]["name"]   # should be LK3
                assigned_xyxy = lk_by_idx[pi]["xyxy"]
        else:
            # box1, box2: find best IoU among ALL LK detections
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

    # Draw LK parts in BLUE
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


def main():
    if not BOX_MODEL_PATH.exists():
        raise FileNotFoundError(f"Box model not found: {BOX_MODEL_PATH}")
    if not LK_MODEL_PATH.exists():
        raise FileNotFoundError(f"LK model not found: {LK_MODEL_PATH}")
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Images folder not found: {IMAGES_DIR}")

    ensure_dir(OUT_DIR)

    box_model = YOLO(str(BOX_MODEL_PATH))
    lk_model  = YOLO(str(LK_MODEL_PATH))

    # Fallback names if model doesn't provide .names
    box_names = load_class_names(box_model, {0: "box1", 1: "box2", 2: "box3", 3: "box4", 4: "box5"})
    lk_names  = load_class_names(lk_model,  {0: "LK1", 1: "LK2", 2: "LK3"})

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
            "box", "box_x1", "box_y1", "box_x2", "box_y2",
            "status", "expected_part", "assigned_part", "match_iou"
        ])

        for idx, img_path in enumerate(images, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Cannot read image: {img_path}")
                continue

            h, w = img.shape[:2]

            # 1) detect boxes and pick best per class (box1..box5)
            box_dets = infer_boxes(box_model, img, CONF_BOX)
            box_best = pick_best_per_class(box_dets, box_names)

            # 2) detect LK (keep all)
            lk_dets = infer_boxes(lk_model, img, CONF_LK)

            # 3) match & decide
            box_result = match_lk_to_boxes(box_best, lk_dets, box_names, lk_names)

            # CSV rows per detected box
            for bname, res in box_result.items():
                bx1, by1, bx2, by2 = res["box_xyxy"]
                writer.writerow([
                    img_path.name,
                    bname, f"{bx1:.3f}", f"{by1:.3f}", f"{bx2:.3f}", f"{by2:.3f}",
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
                "boxes_detected": list(box_best.keys()),
                "num_lk_detected": len(lk_dets),
                "box_results": box_result,
                "lks": [
                    {
                        "class_name": lk_names.get(p["cls_id"], str(p["cls_id"])),
                        "conf": p["conf"],
                        "xyxy": p["xyxy"]
                    } for p in lk_dets
                ]
            })

            # Annotated image
            if SAVE_ANNOTATED:
                ann = draw_results(img, box_best, lk_dets, box_names, lk_names, box_result)
                cv2.imwrite(str(OUT_DIR / img_path.name), ann)

            # Console summary
            counts = {"OK": 0, "WRONG": 0, "EMPTY": 0}
            for _, r in box_result.items():
                counts[r["status"]] = counts.get(r["status"], 0) + 1

            print(f"[{idx}/{len(images)}] {img_path.name} | OK={counts['OK']} WRONG={counts['WRONG']} EMPTY={counts['EMPTY']} | lks={len(lk_dets)} boxes={len(box_best)}")

    with open(json_path, "w", encoding="utf-8") as fjson:
        json.dump(all_json, fjson, ensure_ascii=False, indent=2)

    print("\nDONE")
    print(f"Annotated images saved to: {OUT_DIR}")
    print(f"CSV saved:  {csv_path}")
    print(f"JSON saved: {json_path}")


if __name__ == "__main__":
    main()
