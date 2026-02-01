# Code2/T2.py
# Batch inference YOLO (box detector) for all images in ./Images-2
# Save annotated images + results_box.csv + results_box.json into ./Result-img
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
BASE_DIR = Path(__file__).resolve().parent           # .../Code2
MODEL_PATH = BASE_DIR / "T1-box.pt"                 # <-- model: detect box1..box5
IMAGES_DIR = BASE_DIR / "Images-T1"                  # input images
OUT_DIR = BASE_DIR / "Result-img-T1"                   # output folder

# =========================
# INFERENCE SETTINGS
# =========================
IMGSZ = 640
CONF = 0.25
IOU = 0.70
DEVICE = ""   # ""=auto, "cpu", "0", "0,1", ...

SAVE_ANNOTATED = True

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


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


def draw_boxes(img_bgr, detections, class_names):
    """Draw bbox + label onto image."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        x1 = int(clamp(round(x1), 0, w - 1))
        y1 = int(clamp(round(y1), 0, h - 1))
        x2 = int(clamp(round(x2), 0, w - 1))
        y2 = int(clamp(round(y2), 0, h - 1))

        cls_id = det["cls_id"]
        conf = det["conf"]
        cname = class_names.get(cls_id, str(cls_id))
        label = f"{cname} {conf:.2f}"

        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_text = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (0, 255, 0), -1)
        cv2.putText(out, label, (x1 + 3, y_text + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

    return out


def load_class_names(model: YOLO):
    """Get class names from model; fallback to box1..box5."""
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    # fallback if not found in model
    return {0: "box1", 1: "box2", 2: "box3", 3: "box4", 4: "box5"}


def main():
    # ---------- checks ----------
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Images folder not found: {IMAGES_DIR}")

    ensure_dir(OUT_DIR)

    # ---------- load model ----------
    model = YOLO(str(MODEL_PATH))
    class_names = load_class_names(model)

    # ---------- collect images ----------
    images = list_images(IMAGES_DIR)
    if not images:
        print(f"No images found in: {IMAGES_DIR}")
        return

    # ---------- output files ----------
    csv_path = OUT_DIR / "results_box.csv"
    json_path = OUT_DIR / "results_box.json"
    all_json = []

    # ---------- run inference ----------
    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "image", "width", "height",
            "det_index", "class_id", "class_name", "conf",
            "x1", "y1", "x2", "y2",
            "xc", "yc", "w_box", "h_box"
        ])

        for idx, img_path in enumerate(images, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Cannot read image: {img_path}")
                continue

            h, w = img.shape[:2]

            r = model.predict(
                source=img,
                imgsz=IMGSZ,
                conf=CONF,
                iou=IOU,
                device=DEVICE,
                verbose=False
            )[0]

            dets = []
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)

                for di in range(len(xyxy)):
                    x1, y1, x2, y2 = xyxy[di].tolist()
                    conf = float(confs[di])
                    cls_id = int(clss[di])

                    xc = (x1 + x2) * 0.5
                    yc = (y1 + y2) * 0.5
                    bw = (x2 - x1)
                    bh = (y2 - y1)

                    det = {
                        "det_index": di,
                        "cls_id": cls_id,
                        "class_name": class_names.get(cls_id, str(cls_id)),
                        "conf": conf,
                        "xyxy": [x1, y1, x2, y2],
                        "xywh_center": [xc, yc, bw, bh]
                    }
                    dets.append(det)

                    writer.writerow([
                        img_path.name, w, h,
                        di, cls_id, det["class_name"], f"{conf:.6f}",
                        f"{x1:.3f}", f"{y1:.3f}", f"{x2:.3f}", f"{y2:.3f}",
                        f"{xc:.3f}", f"{yc:.3f}", f"{bw:.3f}", f"{bh:.3f}"
                    ])

            all_json.append({
                "image": img_path.name,
                "path": str(img_path),
                "width": w,
                "height": h,
                "num_detections": len(dets),
                "detections": dets
            })

            if SAVE_ANNOTATED:
                ann = draw_boxes(img, dets, class_names)
                cv2.imwrite(str(OUT_DIR / img_path.name), ann)

            print(f"[{idx}/{len(images)}] {img_path.name}: {len(dets)} detections")

    with open(json_path, "w", encoding="utf-8") as fjson:
        json.dump(all_json, fjson, ensure_ascii=False, indent=2)

    print("\nDONE")
    print(f"Annotated images saved to: {OUT_DIR}")
    print(f"CSV saved:  {csv_path}")
    print(f"JSON saved: {json_path}")


if __name__ == "__main__":
    main()
