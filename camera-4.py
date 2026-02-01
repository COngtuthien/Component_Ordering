"""
RTSP Camera Reader (OpenCV + FFmpeg) - 4 cams
- Multi-threaded RTSP capture (one thread per camera)
- Low-latency FFmpeg options (TCP + timeout)
- Auto reconnect
- Show 4 windows (one per camera)

Requirements:
  pip install opencv-python numpy
"""

import os
import cv2
import time
import threading
import numpy as np
from typing import List, Optional

# ========================
# CONFIG
# ========================
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720

DISPLAY_W = 1080
DISPLAY_H = 720

RECONNECT_DELAY = 1.0
READ_FAIL_SLEEP = 0.02  # nhỏ hơn 0.05 cho mượt hơn chút
OPENCV_BUFFERSIZE = 1

# ========================
# FFmpeg options
# ========================
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|max_delay;500000"
)

try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass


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


def camera_thread_worker(
    url: str,
    idx: int,
    frames_buffer: List[Optional[np.ndarray]],
    frame_timestamps: List[Optional[float]],
    frame_counters: List[int],
    lock: threading.Lock,
    stop_event: threading.Event,
    width: int,
    height: int,
):
    print(f"[Camera {idx+1}] Connecting: {url}")

    cap = None
    frame_count = 0

    while not stop_event.is_set():
        if cap is None or (not cap.isOpened()):
            if cap is not None:
                cap.release()
            cap = open_rtsp(url, width, height)
            if not cap.isOpened():
                print(f"[Camera {idx+1}] ❌ Open failed. Reconnect in {RECONNECT_DELAY:.1f}s")
                time.sleep(RECONNECT_DELAY)
                continue
            print(f"[Camera {idx+1}] ✅ Connected")

        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"[Camera {idx+1}] ⚠️ Read failed. Reconnecting…")
            cap.release()
            cap = None
            time.sleep(RECONNECT_DELAY)
            continue

        frame_count += 1
        ts = time.time()

        with lock:
            frames_buffer[idx] = frame
            frame_timestamps[idx] = ts
            frame_counters[idx] = frame_count

        time.sleep(READ_FAIL_SLEEP)

    if cap is not None:
        cap.release()
    print(f"[Camera {idx+1}] Stopped")


class CameraReader:
    def __init__(self, urls: List[str], width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT):
        self.urls = urls
        self.num_cameras = len(urls)
        self.width = width
        self.height = height

        self.frames_buffer: List[Optional[np.ndarray]] = [None] * self.num_cameras
        self.frame_timestamps: List[Optional[float]] = [None] * self.num_cameras
        self.frame_counters: List[int] = [0] * self.num_cameras

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.threads: List[threading.Thread] = []

    def start(self):
        for idx, url in enumerate(self.urls):
            t = threading.Thread(
                target=camera_thread_worker,
                args=(
                    url, idx,
                    self.frames_buffer, self.frame_timestamps, self.frame_counters,
                    self.lock, self.stop_event,
                    self.width, self.height
                ),
                daemon=True
            )
            t.start()
            self.threads.append(t)

        time.sleep(1.0)

    def stop(self):
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=2.0)

    def get_frames(self) -> List[Optional[np.ndarray]]:
        with self.lock:
            return [f.copy() if isinstance(f, np.ndarray) else None for f in self.frames_buffer]

    def get_stats(self):
        with self.lock:
            return {
                "timestamps": list(self.frame_timestamps),
                "counters": list(self.frame_counters),
            }


def main():
    # ====== 4 RTSP CAMERAS ======
    CAMERA_URLS = [
        "rtsp://admin:CPSFLT@192.168.1.160:554/ch1/main",  # Camera 1
        "rtsp://admin:DVCLRQ@192.168.1.116:554/ch1/main",  # Camera 2
        "rtsp://admin:BWKUYM@192.168.1.144:554/ch1/main",  # Camera 3
        "rtsp://admin:KXILGD@192.168.1.152:554/ch1/main",  # Camera 4
    ]

    reader = CameraReader(CAMERA_URLS, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT)
    reader.start()

    win_names = [f"Camera {i+1}" for i in range(len(CAMERA_URLS))]
    for wn in win_names:
        cv2.namedWindow(wn, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(wn, DISPLAY_W, DISPLAY_H)

    try:
        while True:
            frames = reader.get_frames()
            stats = reader.get_stats()

            for i, frame in enumerate(frames):
                if frame is None:
                    blank = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
                    cv2.putText(blank, f"Camera {i+1}: No frame", (30, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3, cv2.LINE_AA)
                    cv2.imshow(win_names[i], blank)
                    continue

                frame_disp = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))

                ts = stats["timestamps"][i]
                cnt = stats["counters"][i]
                if ts is not None:
                    age_ms = (time.time() - ts) * 1000.0
                    text = f"cam={i+1} frame={cnt} age={age_ms:.0f}ms"
                else:
                    text = f"cam={i+1} frame={cnt}"

                cv2.putText(frame_disp, text, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame_disp, text, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.imshow(win_names[i], frame_disp)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        reader.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
