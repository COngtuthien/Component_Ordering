"""
RTSP Camera Reader (OpenCV + FFmpeg) - VS Code friendly
- Multi-threaded RTSP capture (one thread per camera)
- Low-latency FFmpeg options (TCP + timeout)
- Auto reconnect when stream drops
- Optional frame sync (timestamp tolerance)

Requirements:
  pip install opencv-python numpy
Notes:
  - Works best when OpenCV build has FFmpeg enabled.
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

# If you want to show at a fixed UI size (doesn't change camera stream)
DISPLAY_W = 1080
DISPLAY_H = 720

# For multi-cam "sync"
SYNC_TOLERANCE = 0.2   # seconds
SYNC_TIMEOUT = 5.0     # seconds

# Reconnect behavior
RECONNECT_DELAY = 1.0  # seconds
READ_FAIL_SLEEP = 0.05

# OpenCV buffer (small = low latency)
OPENCV_BUFFERSIZE = 1

# ========================
# FFmpeg options (VERY important for RTSP stability)
# ========================
# These options are consumed by OpenCV's FFmpeg backend (if available).
# rtsp_transport=tcp: more stable than udp in many LAN setups
# stimeout: microseconds (5_000_000 = 5s)
# max_delay: microseconds (smaller -> lower latency)
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|max_delay;500000"
)

# Optional: disable OpenCL to avoid random issues on some machines
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass


def open_rtsp(url: str, width: int, height: int) -> cv2.VideoCapture:
    """
    Try to open RTSP stream using FFmpeg backend.
    On some systems, CAP_FFMPEG works best; on others auto backend is fine.
    We'll try CAP_FFMPEG first, then fallback.
    """
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(url)  # fallback auto backend

    # These may not affect RTSP stream resolution (camera decides),
    # but buffersize usually helps latency.
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, OPENCV_BUFFERSIZE)
    except Exception:
        pass

    # Some cameras ignore these; harmless to set.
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
    print(f"[Camera {idx}] Connecting: {url}")

    cap = None
    frame_count = 0

    while not stop_event.is_set():
        # Ensure cap opened
        if cap is None or (not cap.isOpened()):
            if cap is not None:
                cap.release()
            cap = open_rtsp(url, width, height)
            if not cap.isOpened():
                print(f"[Camera {idx}] ❌ Open failed. Reconnect in {RECONNECT_DELAY:.1f}s")
                time.sleep(RECONNECT_DELAY)
                continue
            print(f"[Camera {idx}] ✅ Connected")

        # Read frame
        ret, frame = cap.read()
        if not ret or frame is None:
            # Stream dropped / timeout / decode fail
            print(f"[Camera {idx}] ⚠️ Read failed. Reconnecting…")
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

        # Tiny sleep to avoid 100% CPU in some cases
        time.sleep(READ_FAIL_SLEEP)

    if cap is not None:
        cap.release()
    print(f"[Camera {idx}] Stopped")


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

        # Give threads time to fetch initial frames
        time.sleep(1.0)

    def stop(self):
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=2.0)

    def get_frames(self) -> List[Optional[np.ndarray]]:
        with self.lock:
            # copy() to avoid race with writer thread
            return [f.copy() if isinstance(f, np.ndarray) else None for f in self.frames_buffer]

    def get_stats(self):
        with self.lock:
            return {
                "timestamps": list(self.frame_timestamps),
                "counters": list(self.frame_counters),
            }

    def wait_for_sync(self, timeout: float = SYNC_TIMEOUT, tolerance: float = SYNC_TOLERANCE):
        start = time.time()
        while time.time() - start < timeout:
            with self.lock:
                if any(ts is None for ts in self.frame_timestamps):
                    pass
                else:
                    dt = max(self.frame_timestamps) - min(self.frame_timestamps)
                    if dt <= tolerance:
                        return self.get_frames()
            time.sleep(0.01)
        return self.get_frames()


def main():
    # ====== PUT YOUR RTSP URLS HERE ======
    CAMERA_URLS = [
        "rtsp://admin:KXILGD@192.168.1.152:554/ch1/main",
        # add more:
        # "rtsp://user:pass@192.168.1.xxx:554/....",
    ]

    reader = CameraReader(CAMERA_URLS, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT)
    reader.start()

    win_names = [f"Camera {i}" for i in range(len(CAMERA_URLS))]
    for wn in win_names:
        cv2.namedWindow(wn, cv2.WINDOW_NORMAL)

    try:
        while True:
            frames = reader.get_frames()
            stats = reader.get_stats()

            for i, frame in enumerate(frames):
                if frame is None:
                    # show placeholder if not ready
                    blank = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
                    cv2.putText(blank, "No frame", (30, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3, cv2.LINE_AA)
                    cv2.imshow(win_names[i], blank)
                    continue

                # Resize for display only
                frame_disp = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))

                # Overlay debug info
                ts = stats["timestamps"][i]
                cnt = stats["counters"][i]
                if ts is not None:
                    age_ms = (time.time() - ts) * 1000.0
                    text = f"cam={i} frame={cnt} age={age_ms:.0f}ms"
                else:
                    text = f"cam={i} frame={cnt}"

                cv2.putText(frame_disp, text, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame_disp, text, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.imshow(win_names[i], frame_disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        reader.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
