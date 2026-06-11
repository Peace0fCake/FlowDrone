# Per-vehicle data, speed calculation, Kalman smoothing, and re-ID

import math
import cv2
import numpy as np
import config

CLASS_NAMES = {
    0: "pedestrian", 1: "people",    2: "bicycle",
    3: "car",        4: "van",       5: "truck",
    6: "tricycle",   7: "awning-tricycle", 8: "bus", 9: "motor",
}


class _KalmanSpeed:
    """1-D Kalman filter for smoothing noisy per-frame speed measurements."""

    def __init__(self, process_noise=0.5, measurement_noise=3.0):
        self.x = 0.0   # state estimate (speed)
        self.P = 1.0   # estimate uncertainty
        self.Q = process_noise
        self.R = measurement_noise

    def update(self, z):
        # Predict
        P_pred = self.P + self.Q
        # Update
        K = P_pred / (P_pred + self.R)
        self.x = self.x + K * (z - self.x)
        self.P = (1.0 - K) * P_pred
        return self.x


class Vehicle:
    """All data associated with one tracked vehicle from entry to exit."""

    def __init__(self, track_id, class_id, timestamp, world_pos):
        self.track_id       = track_id
        self.class_counts   = {class_id: 1}
        self.reference_crop = None          # first clean crop above min-area threshold
        self.positions      = [world_pos]   # list of (x_m, y_m)
        self.timestamps     = [timestamp]
        self.raw_speeds     = []            # per-frame km/h before smoothing
        self.smooth_speeds  = []            # Kalman-smoothed km/h
        self.entry_timestamp = timestamp
        self.entry_position  = world_pos
        self.track_length   = 1
        self.flagged        = False
        self.reidentified   = False
        self._kalman        = _KalmanSpeed()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def dominant_class(self):
        return max(self.class_counts, key=self.class_counts.get)

    @property
    def dominant_class_name(self):
        return CLASS_NAMES.get(self.dominant_class, str(self.dominant_class))

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(self, class_id, timestamp, world_pos, crop_candidate=None):
        self.class_counts[class_id] = self.class_counts.get(class_id, 0) + 1
        self.positions.append(world_pos)
        self.timestamps.append(timestamp)
        self.track_length += 1

        # Save reference crop once the bbox is large enough (set in TrackManager)
        if self.reference_crop is None and crop_candidate is not None:
            self.reference_crop = crop_candidate

        # Speed from last two positions
        if len(self.positions) >= 2:
            p0, p1 = self.positions[-2], self.positions[-1]
            dt = self.timestamps[-1] - self.timestamps[-2]
            if dt > 0:
                dist_m = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                speed_kmh = (dist_m / dt) * 3.6
                self.raw_speeds.append(speed_kmh)
                self.smooth_speeds.append(self._kalman.update(speed_kmh))

        # Flag check
        avg = self.rolling_avg_speed()
        if avg is not None:
            self.flagged = avg > config.SPEED_LIMIT_KMH * (1 + config.SPEED_LIMIT_MARGIN)

    # ------------------------------------------------------------------
    # Speed reporting
    # ------------------------------------------------------------------

    def rolling_avg_speed(self):
        """
        Average of Kalman-smoothed speeds after warmup.
        Uses all available points up to frame 15, then a fixed trailing window.
        Returns None until warmup is complete.
        """
        valid = self.smooth_speeds[config.SPEED_WARMUP_FRAMES:]
        if not valid:
            return None
        if len(self.smooth_speeds) <= 15:
            window = valid                           # expand window while track is young
        else:
            window = valid[-config.SPEED_WINDOW_SIZE:]  # fixed trailing window
        return sum(window) / len(window)

    @property
    def speed_confidence(self):
        """Qualitative confidence based on track length."""
        if self.track_length < config.MIN_TRACK_LENGTH:
            return "low"
        if self.track_length < 20:
            return "medium"
        return "high"

    def display_speed(self):
        avg = self.rolling_avg_speed()
        return f"{avg:.0f} km/h" if avg is not None else None


# ---------------------------------------------------------------------------
# TrackManager
# ---------------------------------------------------------------------------

class TrackManager:
    """
    Bridges ByteTrack output to Vehicle objects.
    Handles new/existing tracks, crop extraction, re-ID, and track closure.
    """

    _MIN_CROP_AREA = 1500   # pixels², below this skip reference crop

    def __init__(self):
        self.active = {}   # tracker_id -> Vehicle
        self.closed = []   # list of (close_timestamp, Vehicle) for re-ID window

    def update(self, sv_detections, timestamp, world_positions, frame):
        """
        sv_detections : supervision Detections with tracker_id assigned by ByteTrack
        world_positions: dict {tracker_id: (x_m, y_m)} from homography.project_detections
        frame          : current BGR frame for crop extraction
        """
        if sv_detections.tracker_id is None:
            self._expire_closed(timestamp)
            return

        seen_ids = set()

        for i, tid in enumerate(sv_detections.tracker_id):
            tid = int(tid)
            seen_ids.add(tid)

            cls_id    = int(sv_detections.class_id[i])
            world_pos = world_positions.get(tid)
            if world_pos is None:
                continue

            crop = self._extract_crop(frame, sv_detections.xyxy[i])

            if tid not in self.active:
                # New track: attempt re-ID first
                matched = self._attempt_reid(crop, timestamp)
                if matched is not None:
                    vehicle = matched
                    vehicle.reidentified = True
                else:
                    vehicle = Vehicle(tid, cls_id, timestamp, world_pos)
                self.active[tid] = vehicle
            else:
                self.active[tid].update(cls_id, timestamp, world_pos, crop)

        # Close disappeared tracks
        for tid in list(self.active.keys()):
            if tid not in seen_ids:
                vehicle = self.active.pop(tid)
                self.closed.append((timestamp, vehicle))

        self._expire_closed(timestamp)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_crop(self, frame, box, margin=10):
        x1, y1, x2, y2 = map(int, box)
        if (x2 - x1) * (y2 - y1) < self._MIN_CROP_AREA:
            return None
        h, w = frame.shape[:2]
        return frame[
            max(0, y1 - margin): min(h, y2 + margin),
            max(0, x1 - margin): min(w, x2 + margin),
        ].copy()

    def _attempt_reid(self, crop, timestamp):
        if crop is None or not self.closed:
            return None
        best_score = config.REID_SIMILARITY_THRESHOLD
        best_vehicle = None
        for _, vehicle in self.closed:
            if vehicle.reference_crop is None:
                continue
            score = _histogram_similarity(crop, vehicle.reference_crop)
            if score > best_score:
                best_score = score
                best_vehicle = vehicle
        return best_vehicle

    def _expire_closed(self, timestamp):
        cutoff = timestamp - config.REID_TIME_WINDOW_S
        self.closed = [(t, v) for t, v in self.closed if t > cutoff]

    def completed_vehicles(self):
        """Closed tracks long enough to trust."""
        return [v for _, v in self.closed if v.track_length >= config.MIN_TRACK_LENGTH]


# ---------------------------------------------------------------------------
# Standalone helpers
# ---------------------------------------------------------------------------

def _histogram_similarity(img1, img2):
    try:
        size = (64, 64)
        i1 = cv2.resize(img1, size)
        i2 = cv2.resize(img2, size)
        h1 = cv2.calcHist([i1], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        h2 = cv2.calcHist([i2], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        return float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    except Exception:
        return 0.0
