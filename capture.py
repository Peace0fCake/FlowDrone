# Connects to the video stream (RTMP, scrcpy pipe, or file) and yields (frame, timestamp) pairs

import threading
import time
import cv2
import config


class _StreamReader:
    """
    Daemon thread that drains OpenCV's internal buffer continuously, keeping
    only the latest frame. Prevents stale-frame buildup on live streams where
    the pipeline is slower than the incoming bitrate.
    Reconnects automatically on read failure up to config.RECONNECT_ATTEMPTS times.
    Sets stop_event on fatal failure so the caller can exit cleanly.
    """

    def __init__(self, url, stop_event):
        self.url        = url
        self.stop_event = stop_event
        self._lock      = threading.Lock()
        self._frame     = None
        self._ts        = None
        self._start     = time.time()
        self._thread    = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open(self):
        # cv2.VideoCapture on an RTMP URL blocks in C until a publisher appears
        # (or forever).  Run it in a daemon thread so we can impose a timeout
        # and remain able to check stop_event between reconnect attempts.
        result = {"cap": None, "timed_out": False}

        def _do():
            c = cv2.VideoCapture(self.url)
            if c.isOpened():
                if result["timed_out"]:
                    c.release()  # nobody wants it anymore
                else:
                    result["cap"] = c
            else:
                c.release()

        t = threading.Thread(target=_do, daemon=True)
        t.start()
        t.join(timeout=5.0)
        if t.is_alive():
            result["timed_out"] = True  # tell _do() to drop the cap if it ever opens
        return result["cap"]

    def _run(self):
        attempts = 0
        cap = self._open()

        while not self.stop_event.is_set():
            if cap is None:
                if attempts >= config.RECONNECT_ATTEMPTS:
                    self.stop_event.set()
                    return
                time.sleep(config.RECONNECT_DELAY_S)
                cap = self._open()
                attempts += 1
                continue

            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                continue

            attempts = 0
            ts = time.time() - self._start
            with self._lock:
                self._frame = frame
                self._ts    = ts

        if cap is not None:
            cap.release()

    def latest(self):
        """Return (frame, timestamp) or (None, None) if no frame yet."""
        with self._lock:
            return self._frame, self._ts


def connect_live(url, stop_event):
    """
    Yield (frame, timestamp_s) from a live RTMP stream.
    Uses _StreamReader internally so the caller always gets the most recent frame
    rather than a buffered one. Yields at approximately the stream framerate.
    Stops when stop_event is set or the stream fails permanently.
    """
    reader = _StreamReader(url, stop_event)

    last_ts = None
    while not stop_event.is_set():
        frame, ts = reader.latest()
        if frame is None or ts == last_ts:
            time.sleep(0.005)
            continue
        last_ts = ts
        yield frame, ts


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


_LIVE_PREFIXES = ('rtmp://', 'rtsp://', 'http://', 'https://', 'udp://', 'tcp://')


def connect(source):
    """Yield (frame, timestamp_s) from an OpenCV-compatible source."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open stream: {source}")

    # Detect file vs live stream by URL scheme, not by CAP_PROP_FRAME_COUNT —
    # some containers (and re-encoded DJI clips) return 0 for frame count even
    # though the source is a normal video file, which would cause a fall-through
    # to wall-clock time and wildly incorrect speed estimates.
    is_file = not str(source).lower().startswith(_LIVE_PREFIXES)

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"  source FPS (metadata): {video_fps:.3f}")

    start        = time.time()
    frame_counter = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if is_file:
                # Frame index divided by FPS is exact for constant-frame-rate video,
                # fully deterministic, and immune to VFR/PTS rounding issues.
                ts = frame_counter / video_fps
            else:
                ts = time.time() - start
            frame_counter += 1
            yield frame, ts
    finally:
        cap.release()
