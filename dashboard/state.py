import base64
import threading
import time

import cv2


class PipelineState:
    """
    Thread-safe singleton shared between the pipeline threads and the Flask server.
    The pipeline writes via set_* methods; Flask reads via properties.
    """

    def __init__(self):
        self._lock              = threading.Lock()
        self._jpeg_frame        = None      # latest annotated frame as JPEG bytes
        self._raw_jpeg_frame    = None      # latest raw (pre-YOLO) frame from recorder
        self._last_raw_ts       = 0.0       # wall-clock time of last raw frame push
        self._recorder_frames   = 0         # total frames received by recorder
        self._active_tracks     = []        # list of dicts from TrackManager.active
        self._completed_tracks  = []        # list of dicts, richer than storage records
        self._stats             = {
            "frame_idx":     0,
            "total_frames":  0,
            "flagged_count": 0,
            "flow_reliable": True,
            "flow_error":    0.0,
            "feature_count": 0,
            "queue_depth":   0,
            "mode":          "file",
            "source":        "",
        }
        self._pipeline_running  = False
        self._last_recording_path = None
        self.stop_event         = threading.Event()
        self.pipeline_thread    = None
        # Set by the dashboard (Reset button), consumed by the live flow thread to
        # re-baseline the homography after the drone is repositioned.
        self._homography_reset  = threading.Event()

    # ------------------------------------------------------------------
    # Writers (called from pipeline threads)
    # ------------------------------------------------------------------

    def set_frame(self, jpeg_bytes):
        with self._lock:
            self._jpeg_frame = jpeg_bytes

    def set_raw_frame(self, jpeg_bytes):
        """Called by recorder thread every N frames — raw stream before YOLO."""
        with self._lock:
            self._raw_jpeg_frame  = jpeg_bytes
            self._last_raw_ts     = time.time()
            self._recorder_frames += 1

    def set_stats(self, frame_idx, flagged_count, flow_reliable,
                  flow_error, feature_count, queue_depth=0, mode=None, source=None):
        with self._lock:
            self._stats["frame_idx"]     = frame_idx
            self._stats["flagged_count"] = flagged_count
            self._stats["flow_reliable"] = flow_reliable
            self._stats["flow_error"]    = round(float(flow_error), 3)
            self._stats["feature_count"] = feature_count
            self._stats["queue_depth"]   = queue_depth
            if mode is not None:
                self._stats["mode"]   = mode
            if source is not None:
                self._stats["source"] = source

    def set_active_tracks(self, track_manager):
        tracks = []
        for tid, v in track_manager.active.items():
            crop_b64 = _encode_crop(v.reference_crop)
            last_ts = v.timestamps[-1] if v.timestamps else v.entry_timestamp
            tracks.append({
                "track_id":        int(tid),
                "dominant_class":  v.dominant_class_name,
                "current_speed":   round(v._kalman.x, 1),
                "avg_speed":       round(v.rolling_avg_speed(), 1) if v.rolling_avg_speed() is not None else None,
                "max_speed_kmh":   round(v.max_sustained_speed(), 1) if v.max_sustained_speed() is not None else None,
                "track_length":    v.track_length,
                "flagged":         v.flagged,
                "entry_timestamp": round(v.entry_timestamp, 2),
                "last_timestamp":  round(last_ts, 2),
                "smooth_speeds":   [round(s, 1) for s in v.smooth_speeds[-20:]],
                "positions":       [[round(p[0], 2), round(p[1], 2)] for p in v.positions[-20:]],
                "crop_jpeg_b64":   crop_b64,
                "live":            True,
            })
        with self._lock:
            self._active_tracks = tracks

    def add_completed_track(self, vehicle):
        avg = vehicle.rolling_avg_speed()
        max_sustained = vehicle.max_sustained_speed()
        crop_b64 = _encode_crop(vehicle.reference_crop)
        exit_ts = vehicle.timestamps[-1] if vehicle.timestamps else vehicle.entry_timestamp
        record = {
            "track_id":         vehicle.track_id,
            "dominant_class":   vehicle.dominant_class_name,
            "avg_speed_kmh":    round(avg, 1) if avg is not None else None,
            "max_speed_kmh":    round(max_sustained, 1) if max_sustained is not None else None,
            "speed_confidence": vehicle.speed_confidence,
            "track_length":     vehicle.track_length,
            "entry_timestamp":  round(vehicle.entry_timestamp, 2),
            "last_timestamp":   round(exit_ts, 2),
            "entry_x_m":        round(vehicle.entry_position[0], 2),
            "entry_y_m":        round(vehicle.entry_position[1], 2),
            "flagged":          vehicle.flagged,
            "reidentified":     vehicle.reidentified,
            "crop_jpeg_b64":    crop_b64,
            "raw_speeds":       [round(s, 1) for s in vehicle.raw_speeds],
            "smooth_speeds":    [round(s, 1) for s in vehicle.smooth_speeds],
            "positions":        [[round(p[0], 2), round(p[1], 2)] for p in vehicle.positions],
            "live":             False,
        }
        with self._lock:
            self._completed_tracks.append(record)

    def set_total_frames(self, n):
        """Total frame count of the source video (0 for unbounded live streams)."""
        with self._lock:
            self._stats["total_frames"] = int(n or 0)

    def request_homography_reset(self):
        """Ask the live flow thread to re-baseline on its next frame."""
        self._homography_reset.set()

    def consume_homography_reset(self):
        """Return True (once) if a reset was requested, clearing the flag."""
        if self._homography_reset.is_set():
            self._homography_reset.clear()
            return True
        return False

    def set_running(self, running):
        with self._lock:
            self._pipeline_running = running

    def set_last_recording(self, path):
        with self._lock:
            self._last_recording_path = path

    def reset_tracks(self):
        with self._lock:
            self._active_tracks    = []
            self._completed_tracks = []
            self._recorder_frames  = 0
            self._last_raw_ts      = 0.0
            self._stats["total_frames"] = 0

    # ------------------------------------------------------------------
    # Readers (called from Flask thread)
    # ------------------------------------------------------------------

    @property
    def jpeg_frame(self):
        with self._lock:
            return self._jpeg_frame

    @property
    def raw_jpeg_frame(self):
        with self._lock:
            return self._raw_jpeg_frame

    @property
    def stream_active(self):
        """True if a raw frame arrived within the last 2 seconds."""
        with self._lock:
            return (time.time() - self._last_raw_ts) < 2.0

    @property
    def recorder_frames(self):
        with self._lock:
            return self._recorder_frames

    @property
    def stats(self):
        with self._lock:
            return dict(self._stats)

    @property
    def active_tracks(self):
        with self._lock:
            return list(self._active_tracks)

    @property
    def completed_tracks(self):
        with self._lock:
            return list(self._completed_tracks)

    @property
    def pipeline_running(self):
        with self._lock:
            return self._pipeline_running

    @property
    def last_recording_path(self):
        with self._lock:
            return self._last_recording_path


# Shared singleton — imported by main.py and server.py
pipeline_state = PipelineState()


def _encode_crop(crop):
    if crop is None:
        return None
    try:
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return base64.b64encode(buf).decode("ascii") if ok else None
    except Exception:
        return None
