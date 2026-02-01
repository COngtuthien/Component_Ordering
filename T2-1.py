# Code2/T2.py
# Batch inference YOLO for:
#   - ./Images  -> annotated images to ./Result-img
#   - ./Videos  -> annotated videos to ./Result-vid
# Also saves CSV + JSON summaries for images and videos.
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
BASE_DIR = Path(__file__).resolve().parent      # .../Code2
MODEL_PATH = BASE_DIR / "T2-slot.pt"

IMAGES_DIR = BASE_DIR / "Images-2"
//VIDEOS_DIR = BASE_DIR / "Videos"

OUT_IMG_DIR = BASE_DIR / "Result-img"
//OUT_VID_DIR = BASE_DIR / "Result-vid"

# =========================
# SETTINGS
# =========================
IMGSZ = 640
CONF = 0.25
IOU = 0.70
DEVICE = ""   # ""=auto, "cpu", "0", "0,1", ...

SAVE_ANNOTATED_IMAGES = True
SAVE_ANNOTATED_VIDEOS = True

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
//VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm", ".m4v"}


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

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_text = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (0, 255, 0), -1)
        cv2.putText(
            out,
            label,
            (x1 + 3, y_text + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return out


def infer_one_image(model: YOLO, img_bgr, class_names):
    """Return detections list for one image."""
    r = model.predict(
        source=img_bgr,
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

            dets.append({
                "det_index": di,
                "cls_id": cls_id,
                "class_name": class_names.get(cls_id, str(cls_id)),
                "conf": conf,
                "xyxy": [x1, y1, x2, y2],
                "xywh_center": [xc, yc, bw, bh]
            })
    return dets


def load_class_names(model: YOLO):
    """Get class names from model; fallback to S1..S5."""
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return {0: "S1", 1: "S2", 2: "S3", 3: "S4", 4: "S5"}


def process_images(model: YOLO, class_names: dict[int, str]):
    ensure_dir(OUT_IMG_DIR)

    images = list_files(IMAGES_DIR, IMAGE_EXTS)
    if not images:
        print(f"[IMAGES] No images found in: {IMAGES_DIR}")
        return

    csv_path = OUT_IMG_DIR / "results_images.csv"
    json_path = OUT_IMG_DIR / "results_images.json"
    all_json = []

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
                print(f"[IMAGES][WARN] Cannot read: {img_path}")
                continue

            h, w = img.shape[:2]
            dets = infer_one_image(model, img, class_names)

            # write rows
            for det in dets:
                x1, y1, x2, y2 = det["xyxy"]
                xc, yc, bw, bh = det["xywh_center"]
                writer.writerow([
                    img_path.name, w, h,
                    det["det_index"], det["cls_id"], det["class_name"], f"{det['conf']:.6f}",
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

            if SAVE_ANNOTATED_IMAGES:
                ann = draw_boxes(img, dets, class_names)
                cv2.imwrite(str(OUT_IMG_DIR / img_path.name), ann)

            print(f"[IMAGES][{idx}/{len(images)}] {img_path.name}: {len(dets)} detections")

    with open(json_path, "w", encoding="utf-8") as fjson:
        json.dump(all_json, fjson, ensure_ascii=False, indent=2)

    print(f"[IMAGES] DONE -> {OUT_IMG_DIR}")
    print(f"[IMAGES] CSV : {csv_path}")
    print(f"[IMAGES] JSON: {json_path}")


# def process_videos(model: YOLO, class_names: dict[int, str]):
#     ensure_dir(OUT_VID_DIR)

#     videos = list_files(VIDEOS_DIR, VIDEO_EXTS)
#     if not videos:
#         print(f"[VIDEOS] No videos found in: {VIDEOS_DIR}")
#         return

#     csv_path = OUT_VID_DIR / "results_videos.csv"
#     json_path = OUT_VID_DIR / "results_videos.json"
#     all_json = []

#     with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
#         writer = csv.writer(fcsv)
#         writer.writerow([
#             "video", "frame_index", "width", "height",
#             "det_index", "class_id", "class_name", "conf",
#             "x1", "y1", "x2", "y2"
#         ])

#         for vid_i, vid_path in enumerate(videos, start=1):
#             cap = cv2.VideoCapture(str(vid_path))
#             if not cap.isOpened():
#                 print(f"[VIDEOS][WARN] Cannot open: {vid_path}")
#                 continue

#             fps = cap.get(cv2.CAP_PROP_FPS)
#             if not fps or fps <= 0:
#                 fps = 30.0
#             w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#             h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#             frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) else -1

#             # output video writer
#             out_video_path = OUT_VID_DIR / f"{vid_path.stem}_annotated.mp4"
#             fourcc = cv2.VideoWriter_fourcc(*"mp4v")
#             writer_vid = None
#             if SAVE_ANNOTATED_VIDEOS:
#                 writer_vid = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))

#             vid_json = {
#                 "video": vid_path.name,
#                 "path": str(vid_path),
#                 "fps": fps,
#                 "width": w,
#                 "height": h,
#                 "frame_count": frame_count,
#                 "frames": []
#             }

#             frame_idx = 0
#             t_start = time.perf_counter()

#             while True:
#                 ret, frame = cap.read()
#                 if not ret:
#                     break

#                 dets = infer_one_image(model, frame, class_names)

#                 # write CSV rows
#                 for det in dets:
#                     x1, y1, x2, y2 = det["xyxy"]
#                     writer.writerow([
#                         vid_path.name, frame_idx, w, h,
#                         det["det_index"], det["cls_id"], det["class_name"], f"{det['conf']:.6f}",
#                         f"{x1:.3f}", f"{y1:.3f}", f"{x2:.3f}", f"{y2:.3f}"
#                     ])

#                 # write JSON per frame (can be big for long videos)
#                 vid_json["frames"].append({
#                     "frame_index": frame_idx,
#                     "num_detections": len(dets),
#                     "detections": dets
#                 })

#                 # save annotated frame to output video
#                 if SAVE_ANNOTATED_VIDEOS and writer_vid is not None:
#                     ann = draw_boxes(frame, dets, class_names)
#                     writer_vid.write(ann)

#                 frame_idx += 1
#                 if frame_idx % 30 == 0:
#                     print(f"[VIDEOS][{vid_i}/{len(videos)}] {vid_path.name}: processed {frame_idx} frames...")

#             t_end = time.perf_counter()
#             cap.release()
#             if writer_vid is not None:
#                 writer_vid.release()

#             vid_json["processed_frames"] = frame_idx
#             vid_json["elapsed_sec"] = float(t_end - t_start)
#             all_json.append(vid_json)

#             print(f"[VIDEOS][{vid_i}/{len(videos)}] DONE {vid_path.name}: {frame_idx} frames -> {out_video_path}")

#     with open(json_path, "w", encoding="utf-8") as fjson:
#         json.dump(all_json, fjson, ensure_ascii=False, indent=2)

#     print(f"[VIDEOS] DONE -> {OUT_VID_DIR}")
#     print(f"[VIDEOS] CSV : {csv_path}")
#     print(f"[VIDEOS] JSON: {json_path}")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    class_names = load_class_names(model)

    # Run both
    process_images(model, class_names)
    //process_videos(model, class_names)

    print("\nALL DONE.")


if __name__ == "__main__":
    main()
