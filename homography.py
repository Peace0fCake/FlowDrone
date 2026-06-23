# Static camera-to-ground projection + Lucas-Kanade optical flow for drone motion compensation

import math
import numpy as np
import cv2
import config

_LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)
_FEATURE_PARAMS = dict(
    maxCorners=config.FLOW_MAX_FEATURES,
    qualityLevel=config.FLOW_QUALITY,
    minDistance=config.FLOW_MIN_DISTANCE,
    blockSize=7,
)


def build_pixel_to_world(width, height):
    """
    Returns a function pixel_to_world(u, v) -> (x_m, y_m) using ray-plane
    intersection. Projects any image pixel onto the flat ground plane (Z=0)
    given the camera height, tilt, and FOV.
    """
    fx = (width / 2.0) / math.tan(math.radians(config.CAMERA_HFOV_DEG / 2.0))
    fy = fx
    cx_img = width / 2.0
    cy_img = height / 2.0

    # alpha: angle from vertical (0 = nadir, 45 = 45deg tilted toward horizon)
    alpha = math.radians(90.0 - config.CAMERA_TILT_DEG)
    ca, sa = math.cos(alpha), math.sin(alpha)

    # Camera axes in world frame (X right, Y forward, Z up):
    #   X_cam = (1, 0, 0)
    #   Y_cam = (0, -ca, -sa)   [down in image]
    #   Z_cam = (0,  sa, -ca)   [optical axis]
    R = np.array([
        [1,   0,   0  ],
        [0,  -ca,  sa ],
        [0,  -sa, -ca ],
    ], dtype=np.float64)

    h = config.DRONE_ALTITUDE_M

    def pixel_to_world(u, v):
        d_cam = np.array([(u - cx_img) / fx, (v - cy_img) / fy, 1.0])
        d_world = R @ d_cam
        if abs(d_world[2]) < 1e-6 or d_world[2] > 0:
            return None  # ray parallel to or pointing away from ground
        t = -h / d_world[2]
        return (t * d_world[0], t * d_world[1])

    return pixel_to_world


def build_world_to_pixel(width, height):
    """
    Returns a function world_to_pixel(X_m, Y_m) -> (u, v) in the stabilised
    (reference) frame.  Inverse of build_pixel_to_world.
    Returns None for points at or beyond the visible horizon.
    """
    fx     = (width / 2.0) / math.tan(math.radians(config.CAMERA_HFOV_DEG / 2.0))
    fy     = fx
    cx_img = width / 2.0
    cy_img = height / 2.0
    alpha  = math.radians(90.0 - config.CAMERA_TILT_DEG)
    ca, sa = math.cos(alpha), math.sin(alpha)
    h      = config.DRONE_ALTITUDE_M

    # Inverse of pixel_to_world:  d_cam = R^T @ [X, Y, -h]
    # d_cam[2] = sa*Y + ca*h  (positive when point is in front of camera)
    def world_to_pixel(X, Y):
        dz = sa * Y + ca * h
        if dz <= 0:
            return None
        dx = X
        dy = sa * h - ca * Y
        return (fx * dx / dz + cx_img, fy * dy / dz + cy_img)

    return world_to_pixel


class FlowTracker:
    """
    Tracks sparse background features frame-to-frame with Lucas-Kanade.
    Maintains a cumulative homography H_cumulative that maps a pixel in the
    current frame back to where it was in the launch frame, compensating for
    drone translation and rotation.
    """

    def __init__(self):
        self.prev_gray = None
        self.prev_pts = None
        self.H_cumulative = np.eye(3, dtype=np.float64)
        self.mean_error = 0.0

    def update(self, frame):
        """
        Process a new frame. Returns H_cumulative (3x3).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self._reinitialize(gray)
            return self.H_cumulative

        if self.prev_pts is None or len(self.prev_pts) < config.FLOW_MIN_FEATURES:
            self._reinitialize(gray)
            return self.H_cumulative

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_pts, None, **_LK_PARAMS
        )

        mask = status.ravel() == 1
        good_prev = self.prev_pts[mask]
        good_next = next_pts[mask]

        if len(good_prev) < config.FLOW_MIN_FEATURES:
            self._reinitialize(gray)
            return self.H_cumulative

        # Estimate inter-frame homography: maps current pixel → previous pixel
        H_inter, inliers = cv2.findHomography(good_next, good_prev, cv2.RANSAC, 3.0)

        if H_inter is not None:
            self.H_cumulative = self.H_cumulative @ H_inter

            if inliers is not None:
                inlier_mask = inliers.ravel() == 1
                if inlier_mask.any():
                    diff = good_prev[inlier_mask] - good_next[inlier_mask]
                    self.mean_error = float(np.mean(np.linalg.norm(diff, axis=1)))

        if self.mean_error > config.RECAL_ERROR_THRESHOLD:
            self._reinitialize(gray)
            return self.H_cumulative

        self.prev_pts = good_next.reshape(-1, 1, 2)
        self.prev_gray = gray
        return self.H_cumulative

    def _reinitialize(self, gray):
        self.prev_pts = cv2.goodFeaturesToTrack(gray, **_FEATURE_PARAMS)
        self.prev_gray = gray
        self.mean_error = 0.0

    def reset(self):
        """Re-baseline the tracker: zero the cumulative transform and drop tracked
        features so the next frame becomes the new ground reference. Use after the
        drone is repositioned, when accumulated flow no longer matches reality."""
        self.prev_gray = None
        self.prev_pts = None
        self.H_cumulative = np.eye(3, dtype=np.float64)
        self.mean_error = 0.0

    @property
    def is_reliable(self):
        return (
            self.prev_pts is not None
            and len(self.prev_pts) >= config.FLOW_MIN_FEATURES
            and self.mean_error < config.RECAL_ERROR_THRESHOLD
        )


def project_detections(sv_detections, H_flow, pixel_to_world_fn):
    """
    Projects detection ground contact points to world coordinates (metres).
    Ground contact point = centre of the bottom edge of the bounding box.
    Applies H_flow to compensate for drone movement before projecting.

    Returns dict {tracker_id: (x_m, y_m)}.
    """
    result = {}
    if sv_detections.tracker_id is None or len(sv_detections) == 0:
        return result

    for i, tid in enumerate(sv_detections.tracker_id):
        x1, y1, x2, y2 = sv_detections.xyxy[i]
        px = (x1 + x2) / 2.0
        py = float(y2)

        # Warp pixel back to initial-frame coordinates
        pt = H_flow @ np.array([px, py, 1.0])
        pt /= pt[2]

        world = pixel_to_world_fn(pt[0], pt[1])
        if world is not None:
            result[int(tid)] = world

    return result


def drone_ground_xy(H_flow, pixel_to_world_fn, width, height):
    """
    Estimate the drone's ground track in world metres (launch-frame coordinates).

    Maps the current image-centre pixel back to the launch frame via H_flow
    (current → launch) and projects it onto the ground plane. As the drone
    translates, this centre-of-view ground point sweeps with it, so the change
    over time approximates the drone's ground motion. Returns (x_m, y_m) or None
    if the ray misses the ground (e.g. centre above the horizon).
    """
    pt = H_flow @ np.array([width / 2.0, height / 2.0, 1.0])
    if abs(pt[2]) < 1e-9:
        return None
    return pixel_to_world_fn(pt[0] / pt[2], pt[1] / pt[2])
