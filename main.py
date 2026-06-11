# Entry point — wires the full pipeline: capture → flow → detect → project → track → store

from collections import defaultdict, deque
from pathlib import Path
import warnings
import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning, module="supervision")
from ultralytics.utils.plotting import Annotator, colors

import capture
import config
import detector
import homography as hom
import tracks as trk
import storage

_FLAGGED_COLOR = (0, 0, 255)   # BGR red for speed violators
_GRID_COLOR    = (0, 160, 0)   # dim green so grid doesn't overpower detections

# Trail history — visual only, separate from Vehicle.positions which is for physics
# maps tracker_id -> deque of (cx, cy) pixel centres
_trail_history = defaultdict(lambda: deque(maxlen=30))


def _draw_grid(vis, world_to_pixel_fn, H_flow):
    """Project a metric ground-plane grid into the current frame."""
    spacing = config.GRID_SPACING_M
    extent  = 60          # metres to draw in each direction; horizon clips the rest
    n_pts   = 80          # samples per line (more = smoother perspective curves)
    h_vis, w_vis = vis.shape[:2]
    clamp   = max(w_vis, h_vis) * 2   # reject wildly off-screen points

    try:
        H_inv = np.linalg.inv(H_flow)
    except np.linalg.LinAlgError:
        return

    def to_current(X, Y):
        stab = world_to_pixel_fn(X, Y)
        if stab is None:
            return None
        p = H_inv @ np.array([stab[0], stab[1], 1.0])
        if abs(p[2]) < 1e-9:
            return None
        x, y = p[0] / p[2], p[1] / p[2]
        if abs(x) > clamp or abs(y) > clamp:
            return None
        return (int(x), int(y))

    coords_along = np.linspace(-extent, extent, n_pts)
    grid_lines   = np.arange(-extent, extent + spacing, spacing)

    # Lines of constant Y (run left-right across the ground)
    for y_val in grid_lines:
        pts = [to_current(x, y_val) for x in coords_along]
        pts = [p for p in pts if p is not None]
        for i in range(len(pts) - 1):
            cv2.line(vis, pts[i], pts[i + 1], _GRID_COLOR, 1, cv2.LINE_AA)
        if pts:
            mid = pts[len(pts) // 2]
            cv2.putText(vis, f"{y_val:.0f}m", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, _GRID_COLOR, 1, cv2.LINE_AA)

    # Lines of constant X (run forward-backward)
    for x_val in grid_lines:
        pts = [to_current(x_val, y) for y in coords_along]
        pts = [p for p in pts if p is not None]
        for i in range(len(pts) - 1):
            cv2.line(vis, pts[i], pts[i + 1], _GRID_COLOR, 1, cv2.LINE_AA)
        if pts:
            mid = pts[len(pts) // 2]
            cv2.putText(vis, f"{x_val:.0f}m", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, _GRID_COLOR, 1, cv2.LINE_AA)


def _draw_frame(frame, detections, track_manager):
    annotator = Annotator(frame, line_width=2)

    if detections.tracker_id is not None:
        for i, tid in enumerate(detections.tracker_id):
            tid_int  = int(tid)
            box      = detections.xyxy[i]
            cls_id   = int(detections.class_id[i])
            vehicle  = track_manager.active.get(tid_int)

            # Trail — update history and draw polyline
            x1, y1, x2, y2 = box
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            _trail_history[tid_int].append((cx, cy))
            trail = _trail_history[tid_int]
            if len(trail) > 1:
                pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
                color = _FLAGGED_COLOR if (vehicle and vehicle.flagged) else colors(cls_id, bgr=True)
                cv2.polylines(annotator.im, [pts], isClosed=False, color=color, thickness=2)

            # Box + label via Ultralytics annotator
            speed  = vehicle.display_speed() if vehicle else None
            conf   = float(detections.confidence[i]) if detections.confidence is not None else None
            label  = f"#{tid_int} {trk.CLASS_NAMES.get(cls_id, str(cls_id))}"
            if conf is not None:
                label += f"  {conf:.0%}"
            if speed:
                label += f"  {speed}"
            box_color = _FLAGGED_COLOR if (vehicle and vehicle.flagged) else colors(cls_id, bgr=True)
            annotator.box_label(box, label, color=box_color)

    return annotator.result()


def run(source, video_out, storage_path):
    """Process one video file or stream end-to-end."""
    _trail_history.clear()

    total  = capture.frame_count(source)
    stream = capture.connect(source)
    if total:
        stream = tqdm(stream, total=total, unit="fr",
                      desc=Path(source).name, dynamic_ncols=True)

    flow_tracker  = hom.FlowTracker()
    track_manager = trk.TrackManager()
    byte_track    = sv.ByteTrack()

    # Temporarily override storage paths so storage.setup() writes to the right place
    _orig_storage = config.STORAGE_PATH
    _orig_video   = config.VIDEO_OUT
    config.STORAGE_PATH = storage_path
    config.VIDEO_OUT    = video_out

    store = storage.setup()

    pixel_to_world  = None
    world_to_pixel  = None
    out_size        = None
    frame_idx       = 0
    saved_ids       = set()
    last_detections = sv.Detections.empty()
    writer          = None

    try:
        for frame, timestamp in stream:

            if pixel_to_world is None:
                h, w = frame.shape[:2]
                pixel_to_world = hom.build_pixel_to_world(w, h)
                world_to_pixel = hom.build_world_to_pixel(w, h)
                if video_out:
                    import os
                    os.makedirs(os.path.dirname(video_out) or ".", exist_ok=True)
                    out_size = config.VIDEO_OUT_SIZE if config.VIDEO_OUT_SIZE else (w, h)
                    writer = cv2.VideoWriter(
                        video_out,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        30,
                        out_size,
                    )

            H_flow = flow_tracker.update(frame)

            if frame_idx % config.FRAME_SKIP == 0:
                raw = detector.run(frame)
                last_detections = byte_track.update_with_detections(raw)
                world_positions = hom.project_detections(last_detections, H_flow, pixel_to_world)
                track_manager.update(last_detections, timestamp, world_positions, frame)

            for vehicle in track_manager.completed_vehicles():
                if vehicle.track_id not in saved_ids:
                    storage.save_vehicle(store, vehicle)
                    saved_ids.add(vehicle.track_id)

            if config.DISPLAY or writer:
                vis = frame.copy()
                if config.GRID_ENABLED and world_to_pixel is not None:
                    _draw_grid(vis, world_to_pixel, H_flow)
                vis = _draw_frame(vis, last_detections, track_manager)

                flow_ok   = "OK" if flow_tracker.is_reliable else "RECAL"
                flagged_n = sum(1 for v in track_manager.active.values() if v.flagged)
                cv2.putText(
                    vis,
                    f"frame {frame_idx}  |  tracks {len(track_manager.active)}"
                    f"  |  flagged {flagged_n}  |  flow {flow_ok}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                if writer:
                    out_frame = cv2.resize(vis, out_size) if out_size else vis
                    writer.write(out_frame)
                if config.DISPLAY:
                    cv2.imshow("FlowDrone", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            frame_idx += 1

    finally:
        for vehicle in track_manager.active.values():
            if vehicle.track_id not in saved_ids and vehicle.track_length >= config.MIN_TRACK_LENGTH:
                storage.save_vehicle(store, vehicle)

        if writer:
            writer.release()
        storage.close(store)
        cv2.destroyAllWindows()

        config.STORAGE_PATH = _orig_storage
        config.VIDEO_OUT    = _orig_video

    print(f"  {len(saved_ids)} tracks -> {storage_path}")
    if video_out:
        print(f"  video  -> {video_out}")


if __name__ == "__main__":
    samples = sorted(Path("Samples").glob("*.mp4"))
    if not samples:
        raise SystemExit("No .mp4 files found in Samples/")

    for video in samples:
        stem     = video.stem
        out_dir  = Path("output") / stem
        run(
            source      = str(video),
            video_out   = str(out_dir / "annotated.mp4") if config.VIDEO_OUT else None,
            storage_path= str(out_dir / "tracks.json"),
        )
