# Entry point — wires the full pipeline: capture → flow → detect → project → track → store

from collections import defaultdict, deque
from pathlib import Path
import json
import os
import queue
import threading
import time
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
import recorder
import tracks as trk
import storage
import transcode
from dashboard.state import pipeline_state

_FLAGGED_COLOR = (0, 0, 255)
_GRID_COLOR    = (0, 160, 0)

_trail_history = defaultdict(lambda: deque(maxlen=30))


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

# Safety factor applied to the visible ground footprint when sizing the grid.
# 2.0 = draw grid lines out to twice the half-extent of what's on screen, so the
# reference grid still surrounds vehicles that approach from well beyond the frame.
_GRID_MARGIN = 2.0


def _draw_grid(vis, world_to_pixel_fn, pixel_to_world_fn, H_flow):
    spacing = config.GRID_SPACING_M
    h_vis, w_vis = vis.shape[:2]
    clamp   = max(w_vis, h_vis) * 2

    try:
        H_inv = np.linalg.inv(H_flow)
    except np.linalg.LinAlgError:
        return

    # Discover the ground area actually visible by back-projecting a coarse lattice
    # of frame pixels to world coordinates (current frame -> stabilised -> ground),
    # then grow that bounding box by _GRID_MARGIN so the grid extends past the edges.
    xs, ys = [], []
    for u in np.linspace(0, w_vis, 9):
        for v in np.linspace(0, h_vis, 9):
            stab = H_flow @ np.array([u, v, 1.0])      # current frame -> stabilised
            if abs(stab[2]) < 1e-9:
                continue
            wpt = pixel_to_world_fn(stab[0] / stab[2], stab[1] / stab[2])
            if wpt is not None:
                xs.append(wpt[0])
                ys.append(wpt[1])

    if xs:
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        hx = max(max(xs) - cx, cx - min(xs)) * _GRID_MARGIN
        hy = max(max(ys) - cy, cy - min(ys)) * _GRID_MARGIN
        x_min, x_max = cx - hx, cx + hx
        y_min, y_max = cy - hy, cy + hy
    else:
        x_min, x_max = y_min, y_max = -60.0, 60.0       # fallback to old fixed extent

    # Snap the box outward to whole grid cells so labels land on round metre values.
    x_min, x_max = np.floor(x_min / spacing) * spacing, np.ceil(x_max / spacing) * spacing
    y_min, y_max = np.floor(y_min / spacing) * spacing, np.ceil(y_max / spacing) * spacing

    # Sample density scales with span (≈ one point every 4 m) so distant lines stay
    # smooth without over-sampling small grids; clamped to keep the cost bounded.
    n_pts_x = int(np.clip((x_max - x_min) / 4.0, 60, 260))
    n_pts_y = int(np.clip((y_max - y_min) / 4.0, 60, 260))
    coords_x = np.linspace(x_min, x_max, n_pts_x)
    coords_y = np.linspace(y_min, y_max, n_pts_y)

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

    # Lines of constant Y (running along X)
    for y_val in np.arange(y_min, y_max + spacing, spacing):
        pts = [to_current(x, y_val) for x in coords_x]
        pts = [p for p in pts if p is not None]
        for i in range(len(pts) - 1):
            cv2.line(vis, pts[i], pts[i + 1], _GRID_COLOR, 1, cv2.LINE_AA)
        if pts:
            mid = pts[len(pts) // 2]
            cv2.putText(vis, f"{y_val:.0f}m", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, _GRID_COLOR, 1, cv2.LINE_AA)

    # Lines of constant X (running along Y)
    for x_val in np.arange(x_min, x_max + spacing, spacing):
        pts = [to_current(x_val, y) for y in coords_y]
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
            tid_int = int(tid)
            box     = detections.xyxy[i]
            cls_id  = int(detections.class_id[i])
            vehicle = track_manager.active.get(tid_int)

            x1, y1, x2, y2 = box
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            _trail_history[tid_int].append((cx, cy))
            trail = _trail_history[tid_int]
            if len(trail) > 1:
                pts   = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
                color = _FLAGGED_COLOR if (vehicle and vehicle.flagged) else colors(cls_id, bgr=True)
                cv2.polylines(annotator.im, [pts], isClosed=False, color=color, thickness=2)

            speed     = vehicle.display_speed() if vehicle else None
            conf      = float(detections.confidence[i]) if detections.confidence is not None else None
            label     = f"#{tid_int} {trk.CLASS_NAMES.get(cls_id, str(cls_id))}"
            if conf is not None:
                label += f"  {conf:.0%}"
            if speed:
                label += f"  {speed}"
            box_color = _FLAGGED_COLOR if (vehicle and vehicle.flagged) else colors(cls_id, bgr=True)
            annotator.box_label(box, label, color=box_color)

    return annotator.result()


def _push_dashboard_frame(vis, frame_idx, track_manager,
                          flow_reliable, flow_error, feature_count,
                          mode, source, queue_depth=0):
    """JPEG-encode vis and push all live state to the dashboard."""
    _, jpeg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
    pipeline_state.set_frame(jpeg.tobytes())
    pipeline_state.set_active_tracks(track_manager)
    flagged_n = sum(1 for v in track_manager.active.values() if v.flagged)
    pipeline_state.set_stats(
        frame_idx     = frame_idx,
        flagged_count = flagged_n,
        flow_reliable = flow_reliable,
        flow_error    = flow_error,
        feature_count = feature_count,
        queue_depth   = queue_depth,
        mode          = mode,
        source        = source,
    )


# ---------------------------------------------------------------------------
# File-mode pipeline
# ---------------------------------------------------------------------------

def run(source, video_out, storage_path, raw_video_out=None):
    """Process one video file or stream end-to-end."""
    # Capture the event object once; a new pipeline run may replace the
    # singleton reference, and we must not accidentally see the new (clear) event.
    stop_event = pipeline_state.stop_event

    _trail_history.clear()

    total     = capture.frame_count(source)
    pipeline_state.set_total_frames(total)
    video_fps = capture.fps(source) or 30.0
    stream    = capture.connect(source)
    if total:
        stream = tqdm(stream, total=total, unit="fr",
                      desc=Path(source).name, dynamic_ncols=True)

    flow_tracker  = hom.FlowTracker()
    track_manager = trk.TrackManager()
    byte_track    = sv.ByteTrack()

    _orig_storage       = config.STORAGE_PATH
    _orig_video         = config.VIDEO_OUT
    config.STORAGE_PATH = storage_path
    config.VIDEO_OUT    = video_out

    store = storage.setup()

    pixel_to_world  = None
    world_to_pixel  = None
    out_size        = None
    frame_idx       = 0
    raw_writer      = None
    saved_ids       = set()
    last_detections = sv.Detections.empty()
    writer          = None

    hom_log = None
    if config.LOG_HOMOGRAPHY:
        os.makedirs(os.path.dirname(config.HOMOGRAPHY_LOG_PATH) or ".", exist_ok=True)
        hom_log = open(config.HOMOGRAPHY_LOG_PATH, "w", encoding="utf-8")

    try:
        for frame, timestamp in stream:
            if stop_event.is_set():
                break

            if pixel_to_world is None:
                h, w = frame.shape[:2]
                pixel_to_world = hom.build_pixel_to_world(w, h)
                world_to_pixel = hom.build_world_to_pixel(w, h)
                out_size = config.VIDEO_OUT_SIZE if config.VIDEO_OUT_SIZE else (w, h)
                if video_out:
                    os.makedirs(os.path.dirname(video_out) or ".", exist_ok=True)
                    writer = cv2.VideoWriter(
                        video_out,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        video_fps, out_size,
                    )
                if raw_video_out:
                    os.makedirs(os.path.dirname(raw_video_out) or ".", exist_ok=True)
                    raw_writer = cv2.VideoWriter(
                        raw_video_out,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        video_fps, out_size,
                    )

            H_flow = flow_tracker.update(frame)

            if hom_log is not None and pixel_to_world is not None:
                h, w = frame.shape[:2]
                dxy = hom.drone_ground_xy(H_flow, pixel_to_world, w, h)
                hom_log.write(json.dumps({
                    "ts":            round(timestamp, 4),
                    "reliable":      flow_tracker.is_reliable,
                    "mean_error":    round(flow_tracker.mean_error, 4),
                    "feature_count": int(len(flow_tracker.prev_pts)) if flow_tracker.prev_pts is not None else 0,
                    "x":             round(dxy[0], 3) if dxy is not None else None,
                    "y":             round(dxy[1], 3) if dxy is not None else None,
                }) + "\n")

            # Deterministic scheduling: analyze every Nth frame by index.
            # Same config on same video always processes identical frames,
            # making results fully reproducible between runs.
            if frame_idx % config.FRAME_SKIP == 0:
                raw             = detector.run(frame)
                last_detections = byte_track.update_with_detections(raw)
                world_positions = hom.project_detections(last_detections, H_flow, pixel_to_world)
                track_manager.update(last_detections, timestamp, world_positions, frame)

            for vehicle in track_manager.completed_vehicles():
                if vehicle.track_id not in saved_ids:
                    storage.save_vehicle(store, vehicle)
                    pipeline_state.add_completed_track(vehicle)
                    saved_ids.add(vehicle.track_id)

            if config.DISPLAY or writer or config.DASHBOARD_ENABLED:
                vis = frame.copy()
                if config.GRID_ENABLED and world_to_pixel is not None:
                    _draw_grid(vis, world_to_pixel, pixel_to_world, H_flow)
                vis = _draw_frame(vis, last_detections, track_manager)

                flow_ok   = "OK" if flow_tracker.is_reliable else "RECAL"
                flagged_n = sum(1 for v in track_manager.active.values() if v.flagged)
                cv2.putText(vis,
                    f"frame {frame_idx}  |  tracks {len(track_manager.active)}"
                    f"  |  flagged {flagged_n}  |  flow {flow_ok}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if config.DASHBOARD_ENABLED:
                    _push_dashboard_frame(
                        vis, frame_idx, track_manager,
                        flow_tracker.is_reliable, flow_tracker.mean_error,
                        int(len(flow_tracker.prev_pts)) if flow_tracker.prev_pts is not None else 0,
                        mode="file", source=Path(source).name,
                    )
                if writer:
                    out_frame = cv2.resize(vis, out_size) if out_size else vis
                    writer.write(out_frame)
                if config.DISPLAY:
                    cv2.imshow("FlowDrone", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            if raw_writer and out_size is not None:
                raw_writer.write(cv2.resize(frame, out_size))

            frame_idx += 1

    finally:
        for vehicle in track_manager.active.values():
            if vehicle.track_id not in saved_ids and vehicle.track_length >= config.MIN_TRACK_LENGTH:
                storage.save_vehicle(store, vehicle)
                pipeline_state.add_completed_track(vehicle)

        if writer:
            writer.release()
        if raw_writer:
            raw_writer.release()
        if hom_log is not None:
            hom_log.close()
        storage.close(store)
        cv2.destroyAllWindows()

        # Re-encode mp4v -> browser-playable H.264 (after capture has finished).
        if video_out:
            transcode.to_h264(video_out)
        if raw_video_out:
            transcode.to_h264(raw_video_out)

        config.STORAGE_PATH = _orig_storage
        config.VIDEO_OUT    = _orig_video

    print(f"  {len(saved_ids)} tracks -> {storage_path}")
    if video_out:
        print(f"  video  -> {video_out}")


# ---------------------------------------------------------------------------
# Live-mode pipeline
# ---------------------------------------------------------------------------

def run_live():
    """
    Live RTMP pipeline.
    Thread 1 (recorder): stream → optical flow → optional raw MP4 + hom log → queue
    Thread 2 (this):     queue → YOLO → track → store → dashboard state
    """
    # Capture the current stop event so that a new pipeline run replacing
    # pipeline_state.stop_event can't accidentally revive this run's threads.
    stop_event = pipeline_state.stop_event

    _trail_history.clear()

    frame_queue = queue.Queue(maxsize=config.QUEUE_MAXSIZE)

    rec_thread = threading.Thread(
        target=recorder.record,
        args=(config.RTMP_URL, frame_queue, stop_event),
        daemon=True,
        name="recorder",
    )
    rec_thread.start()
    print(f"Recorder thread started  →  {config.RTMP_URL}")

    track_manager = trk.TrackManager()
    byte_track    = sv.ByteTrack()
    store         = storage.setup()

    pixel_to_world  = None
    world_to_pixel  = None
    out_size        = None
    frame_idx       = 0
    saved_ids       = set()
    last_detections = sv.Detections.empty()
    writer          = None

    # Track the real frame rate written to the annotated video. The writer is
    # tagged at a nominal 30fps, but frames are only produced at the queue/YOLO
    # rate, so the file is re-timed to the measured fps when transcoded.
    wrote_n      = 0
    wrote_first  = None
    wrote_last   = None

    _last_yolo_ts = float('-inf')
    _yolo_gap_s   = 0.0

    try:
        while not stop_event.is_set():
            try:
                frame, H_flow, timestamp, flow_stats = frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if pixel_to_world is None:
                h, w = frame.shape[:2]
                pixel_to_world = hom.build_pixel_to_world(w, h)
                world_to_pixel = hom.build_world_to_pixel(w, h)
                if config.VIDEO_OUT:
                    os.makedirs(os.path.dirname(config.VIDEO_OUT) or ".", exist_ok=True)
                    out_size = config.VIDEO_OUT_SIZE if config.VIDEO_OUT_SIZE else (w, h)
                    writer = cv2.VideoWriter(
                        config.VIDEO_OUT,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        30, out_size,
                    )

            min_gap = max(_yolo_gap_s, (config.FRAME_SKIP - 1) / 30.0)
            if timestamp - _last_yolo_ts >= min_gap:
                t0 = time.perf_counter()
                raw             = detector.run(frame)
                last_detections = byte_track.update_with_detections(raw)
                world_positions = hom.project_detections(last_detections, H_flow, pixel_to_world)
                track_manager.update(last_detections, timestamp, world_positions, frame)
                _yolo_gap_s   = time.perf_counter() - t0
                _last_yolo_ts = timestamp

            for vehicle in track_manager.completed_vehicles():
                if vehicle.track_id not in saved_ids:
                    storage.save_vehicle(store, vehicle)
                    pipeline_state.add_completed_track(vehicle)
                    saved_ids.add(vehicle.track_id)

            if config.DISPLAY or writer or config.DASHBOARD_ENABLED:
                vis = frame.copy()
                if config.GRID_ENABLED and world_to_pixel is not None:
                    _draw_grid(vis, world_to_pixel, pixel_to_world, H_flow)
                vis = _draw_frame(vis, last_detections, track_manager)

                flagged_n = sum(1 for v in track_manager.active.values() if v.flagged)
                cv2.putText(vis,
                    f"frame {frame_idx}  |  tracks {len(track_manager.active)}"
                    f"  |  flagged {flagged_n}  |  queue {frame_queue.qsize()}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if config.DASHBOARD_ENABLED:
                    _push_dashboard_frame(
                        vis, frame_idx, track_manager,
                        flow_stats["reliable"], flow_stats["error"],
                        flow_stats["feature_count"],
                        mode="live", source=config.RTMP_URL,
                        queue_depth=frame_queue.qsize(),
                    )
                if writer:
                    out_frame = cv2.resize(vis, out_size) if out_size else vis
                    writer.write(out_frame)
                    if wrote_first is None:
                        wrote_first = timestamp
                    wrote_last = timestamp
                    wrote_n += 1
                if config.DISPLAY:
                    cv2.imshow("FlowDrone", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stop_event.set()
                        break

            frame_idx += 1

    except KeyboardInterrupt:
        stop_event.set()

    finally:
        for vehicle in track_manager.active.values():
            if vehicle.track_id not in saved_ids and vehicle.track_length >= config.MIN_TRACK_LENGTH:
                storage.save_vehicle(store, vehicle)
                pipeline_state.add_completed_track(vehicle)

        if writer:
            writer.release()
        storage.close(store)
        cv2.destroyAllWindows()
        rec_thread.join(timeout=2)  # daemon thread; don't block indefinitely

        # Re-encode the annotated mp4v -> browser-playable H.264, re-timed to the
        # rate frames were actually produced at (the writer's 30fps tag is wrong
        # because frames arrive at the slower queue/YOLO rate). The recorder
        # thread transcodes its own raw.mp4 in recorder.py's finally block.
        if config.VIDEO_OUT:
            span = (wrote_last - wrote_first) if (wrote_first is not None and wrote_last is not None) else 0
            real_fps = (wrote_n - 1) / span if (wrote_n > 1 and span > 0) else None
            transcode.to_h264(config.VIDEO_OUT, real_fps=real_fps)

    print(f"  {len(saved_ids)} tracks -> {config.STORAGE_PATH}")
    if config.VIDEO_OUT:
        print(f"  video  -> {config.VIDEO_OUT}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _run_pipeline():
    """Run the pipeline based on current config. Called from a thread."""
    stop_event = pipeline_state.stop_event
    pipeline_state.set_running(True)
    try:
        if config.LIVE_MODE:
            run_live()
        else:
            exts    = {"*.mp4", "*.avi", "*.mov", "*.mkv", "*.ts", "*.mts", "*.m4v"}
            samples = sorted(
                p for ext in exts
                for p in Path(config.INPUT_DIR).rglob(ext)
            )
            for video in samples:
                if stop_event.is_set():
                    break
                stem    = video.stem
                out_dir = Path(config.OUTPUT_DIR) / stem
                pipeline_state.stop_event.clear()
                pipeline_state.reset_tracks()
                run(
                    source        = str(video),
                    video_out     = str(out_dir / f"{stem}.mp4") if config.VIDEO_OUT else None,
                    raw_video_out = str(out_dir / "raw.mp4") if config.VIDEO_OUT_RAW else None,
                    storage_path  = str(out_dir / "tracks.json"),
                )
    finally:
        pipeline_state.set_running(False)


if __name__ == "__main__":
    import dashboard.server as dash_server

    if config.DASHBOARD_ENABLED:
        dash_server.start()

    if config.LIVE_MODE:
        pipeline_state.stop_event.clear()
        pipeline_state.reset_tracks()

    if config.DASHBOARD_ENABLED:
        print(f"Open http://localhost:{config.DASHBOARD_PORT} to control the pipeline.")
        try:
            threading.Event().wait()  # block until Ctrl+C
        except KeyboardInterrupt:
            pipeline_state.stop_event.set()
    else:
        # Headless mode — behaves exactly as before
        _run_pipeline()
