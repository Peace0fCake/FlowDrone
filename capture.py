# Connects to the video stream (RTMP, scrcpy pipe, or file) and yields (frame, timestamp) pairs

import cv2
import time


def frame_count(source):
    """Return total frame count for a file source, or None for a live stream."""
    cap = cv2.VideoCapture(source)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n if n > 0 else None


def fps(source):
    """Return the FPS reported by the source, or None if unavailable."""
    cap = cv2.VideoCapture(source)
    f = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return f if f > 0 else None


def connect(source):
    """Yield (frame, timestamp_s) from an OpenCV-compatible source."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open stream: {source}")

    is_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    start   = time.time()
    frame_n = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # For files use frame position for stable timestamps;
            # for live streams use wall clock.
            if is_file:
                ts = frame_n / (cap.get(cv2.CAP_PROP_FPS) or 30)
            else:
                ts = time.time() - start
            frame_n += 1
            yield frame, ts
    finally:
        cap.release()
