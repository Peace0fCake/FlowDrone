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


def rolling_avg_speed(smooth_speeds):
    """Average of Kalman-smoothed speeds after warmup: all points up to frame 15,
    then a fixed trailing window. Returns None until warmup is complete. Pure
    function so the dashboard can re-derive it from a saved track's stored series."""
    valid = smooth_speeds[config.SPEED_WARMUP_FRAMES:]
    if not valid:
        return None
    window = valid if len(smooth_speeds) <= 15 else valid[-config.SPEED_WINDOW_SIZE:]
    return sum(window) / len(window)


def speed_confidence(track_length):
    """Qualitative speed confidence from track length."""
    if track_length < config.MIN_TRACK_LENGTH:
        return "low"
    if track_length < 20:
        return "medium"
    return "high"


def max_sustained_speed(speeds, times, window_s):
    """
    Highest speed sustained over a moving `window_s`-second window: the maximum,
    over every such window, of the mean speed within it. `speeds` and `times` are
    parallel lists (one timestamp per speed sample); returns None if empty.

    The window is clamped to the track's own duration, so a vehicle visible for
    less than `window_s` (common from altitude — cars cross frame in 2-4 s) still
    yields its best sustained speed (over its whole span) instead of nothing,
    while longer tracks get the strict `window_s` sustained peak that ignores
    brief spikes.

    Two pointers sweep the (monotonic) timestamps while a prefix-sum gives each
    window's mean in O(1), so the whole scan is O(n). Pure function so both the
    live pipeline and the dashboard's backfill of older runs can share it.
    """
    n = len(speeds)
    if n < 2 or len(times) != n:
        return None
    span = times[-1] - times[0]
    if span <= 0:
        return None
    win = min(window_s, span)            # short tracks: best over their full span

    prefix = [0.0]
    for s in speeds:
        prefix.append(prefix[-1] + s)

    best = None
    j = 0
    for i in range(n):
        if j < i:
            j = i
        while j < n and times[j] - times[i] < win:
            j += 1
        if j >= n:                       # no full window starts at i or later
            break
        mean = (prefix[j + 1] - prefix[i]) / (j - i + 1)
        if best is None or mean > best:
            best = mean
    return best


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
        self.speed_timestamps = []          # timestamp of each smooth_speeds sample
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

                # Hard speed ceiling — discard physically implausible single-frame spikes
                if speed_kmh > config.MAX_PLAUSIBLE_SPEED_KMH:
                    speed_kmh = None

                # Spike suppression — discard if N× above current rolling average
                if speed_kmh is not None:
                    avg = self.rolling_avg_speed()
                    if avg is not None and avg > 0 and speed_kmh > avg * config.SPEED_SPIKE_FACTOR:
                        speed_kmh = None

                if speed_kmh is not None:
                    self.raw_speeds.append(speed_kmh)
                    self.smooth_speeds.append(self._kalman.update(speed_kmh))
                    self.speed_timestamps.append(self.timestamps[-1])

        # Flag check — based on the fastest speed sustained over SPEED_FLAG_WINDOW_S
        # seconds. Requires a minimum observation span first, so a brief noisy
        # fragment can't trip the limit; once tripped it stays set (the sustained
        # max only grows).
        sustained = self.max_sustained_speed()
        span = (self.speed_timestamps[-1] - self.speed_timestamps[0]
                if len(self.speed_timestamps) >= 2 else 0.0)
        if sustained is not None and span >= config.SPEED_MIN_FLAG_SPAN_S:
            self.flagged = sustained > config.SPEED_LIMIT_KMH * (1 + config.SPEED_LIMIT_MARGIN)

    # ------------------------------------------------------------------
    # Speed reporting
    # ------------------------------------------------------------------

    def rolling_avg_speed(self):
        """
        Average of Kalman-smoothed speeds after warmup.
        Uses all available points up to frame 15, then a fixed trailing window.
        Returns None until warmup is complete.
        """
        return rolling_avg_speed(self.smooth_speeds)

    def max_sustained_speed(self, window_s=None):
        """
        Highest speed the vehicle held continuously for at least `window_s`
        seconds. Returns None until the track spans one window. See the module
        function `max_sustained_speed` for the algorithm.
        """
        window_s = config.SPEED_FLAG_WINDOW_S if window_s is None else window_s
        return max_sustained_speed(
            self.smooth_speeds[config.SPEED_WARMUP_FRAMES:],
            self.speed_timestamps[config.SPEED_WARMUP_FRAMES:],
            window_s,
        )

    @property
    def speed_confidence(self):
        """Qualitative confidence based on track length."""
        return speed_confidence(self.track_length)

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

    _MIN_CROP_AREA = 700    # pixels², below this skip reference crop. Kept low so
                            # vehicles seen from high altitude (~30-50px boxes) still
                            # capture a usable thumbnail for the detail panel.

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
                matched = self._attempt_reid(crop, timestamp, world_pos, cls_id)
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

    def _attempt_reid(self, crop, timestamp, world_pos=None, class_id=None):
        if not self.closed:
            return None
        if crop is None and world_pos is None:
            return None

        best_score = config.REID_SIMILARITY_THRESHOLD
        best_vehicle = None

        for close_ts, vehicle in self.closed:
            dt = max(timestamp - close_ts, 1e-6)
            last_pos = vehicle.positions[-1] if vehicle.positions else None
            avg_speed = vehicle.rolling_avg_speed()
            track_parked = avg_speed is not None and avg_speed < config.REID_PARKED_THRESHOLD_KMH

            # ── Position-based gates (only when world coords are available) ──
            if world_pos is not None and last_pos is not None:
                actual_dist = math.hypot(
                    world_pos[0] - last_pos[0],
                    world_pos[1] - last_pos[1],
                )

                # Parked-zone fast path ─────────────────────────────────────
                # A stationary track with a close same-class detection is almost
                # certainly the same vehicle. Use a relaxed histogram bar (or none
                # if crops are unavailable) to prevent fragmentation of parked cars.
                if (track_parked
                        and actual_dist <= config.REID_PARKED_PROXIMITY_M
                        and class_id is not None
                        and class_id in vehicle.class_counts):
                    if crop is not None and vehicle.reference_crop is not None:
                        hist = _histogram_similarity(crop, vehicle.reference_crop)
                        relaxed = config.REID_SIMILARITY_THRESHOLD * 0.6
                        if hist >= relaxed and hist > best_score:
                            best_score = hist
                            best_vehicle = vehicle
                    else:
                        # No crops — position + class is sufficient for a stationary vehicle
                        if 0.99 > best_score:
                            best_score = 0.99
                            best_vehicle = vehicle
                    continue  # skip remaining gates for this candidate

                # Acceleration gate ─────────────────────────────────────────
                # Maximum distance reachable given last known speed + extreme accel.
                v0 = (vehicle.smooth_speeds[-1] / 3.6) if vehicle.smooth_speeds else 0.0
                max_dist = v0 * dt + 0.5 * config.REID_MAX_ACCEL_MS2 * dt ** 2
                if actual_dist > max_dist:
                    continue  # physically impossible

                # Deceleration gate ─────────────────────────────────────────
                # Mirror of the accel gate: a track moving at v0 can't reappear
                # almost where it vanished — that needs impossible braking. This is
                # the key guard against merging a moving vehicle onto a slow/parked
                # one nearby, a bad match that would corrupt the original's speed and
                # let a real speeder slip past the flag. Only bites fast tracks
                # (min_dist is 0 for slow ones), so it never over-fragments parked cars.
                min_dist = max(0.0, v0 * dt - 0.5 * config.REID_MAX_ACCEL_MS2 * dt ** 2)
                if actual_dist < min_dist:
                    continue

                # Speed-state consistency ───────────────────────────────────
                # A parked track that implies fast movement outside its proximity
                # zone must be a false match (different vehicle on nearby road).
                if track_parked:
                    implied_kmh = (actual_dist / dt) * 3.6
                    if implied_kmh > config.REID_PARKED_THRESHOLD_KMH * 3:
                        continue

            # ── Histogram similarity (normal threshold) ──────────────────
            if vehicle.reference_crop is None or crop is None:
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
