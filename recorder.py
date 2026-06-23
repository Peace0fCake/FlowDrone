# Thread 1 of the live pipeline: captures stream, runs optical flow, feeds the YOLO queue.
#
# Puts (frame, H_flow, timestamp) tuples into frame_queue.
# If the queue is full the frame is dropped silently — the YOLO thread is behind
# and the capture thread must never stall waiting for it.

import json
import os
import queue
import time
import cv2

import capture
import config
import homography as hom
import transcode
from dashboard.state import pipeline_state


def record(url, frame_queue, stop_event):
    """
    Entry point for the recorder thread.
    Reads from the live stream, updates optical flow on every frame, and
    pushes (frame, H_flow, timestamp) into frame_queue for the YOLO thread.
    Optionally writes raw frames to an MP4 and/or a JSONL homography log.
    """
    flow_tracker  = hom.FlowTracker()
    writer        = None
    log_file      = None
    frame_counter = 0
    pixel_to_world = None   # built lazily once the first frame's size is known

    # Real timing of frames written to the raw recording. RECORD_FPS is only a
    # nominal tag; the achieved capture rate varies, so the file is re-timed to
    # the measured fps on transcode to keep playback at real-time speed.
    wrote_n     = 0
    wrote_first = None
    wrote_last  = None

    if config.RECORD_RAW:
        os.makedirs(os.path.dirname(config.RECORD_RAW_PATH) or ".", exist_ok=True)

    if config.LOG_HOMOGRAPHY:
        os.makedirs(os.path.dirname(config.HOMOGRAPHY_LOG_PATH) or ".", exist_ok=True)
        log_file = open(config.HOMOGRAPHY_LOG_PATH, "w", encoding="utf-8")

    try:
        for frame, timestamp in capture.connect_live(url, stop_event):

            # Push every frame as a raw preview at full source resolution.
            # The main video player falls back to this feed when YOLO hasn't
            # produced annotated frames yet (e.g. model loading, first seconds).
            _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
            pipeline_state.set_raw_frame(jpeg.tobytes())
            frame_counter += 1

            if pipeline_state.consume_homography_reset():
                flow_tracker.reset()
            H_flow = flow_tracker.update(frame)

            if pixel_to_world is None:
                fh, fw = frame.shape[:2]
                pixel_to_world = hom.build_pixel_to_world(fw, fh)

            if config.RECORD_RAW:
                if writer is None:
                    os.makedirs(os.path.dirname(config.RECORD_RAW_PATH) or ".", exist_ok=True)
                    writer = cv2.VideoWriter(
                        config.RECORD_RAW_PATH,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        config.RECORD_FPS,
                        config.RECORD_SIZE,
                    )
                out_frame = cv2.resize(frame, config.RECORD_SIZE)
                writer.write(out_frame)
                if wrote_first is None:
                    wrote_first = timestamp
                wrote_last = timestamp
                wrote_n += 1

            if log_file is not None:
                fh, fw = frame.shape[:2]
                dxy = hom.drone_ground_xy(H_flow, pixel_to_world, fw, fh)
                entry = {
                    "ts":            round(timestamp, 4),
                    "reliable":      flow_tracker.is_reliable,
                    "mean_error":    round(flow_tracker.mean_error, 4),
                    "feature_count": int(len(flow_tracker.prev_pts)) if flow_tracker.prev_pts is not None else 0,
                    "x":             round(dxy[0], 3) if dxy is not None else None,
                    "y":             round(dxy[1], 3) if dxy is not None else None,
                }
                log_file.write(json.dumps(entry) + "\n")

            flow_stats = {
                "reliable":      flow_tracker.is_reliable,
                "error":         flow_tracker.mean_error,
                "feature_count": int(len(flow_tracker.prev_pts)) if flow_tracker.prev_pts is not None else 0,
            }
            try:
                frame_queue.put_nowait((frame, H_flow.copy(), timestamp, flow_stats))
            except queue.Full:
                pass  # YOLO thread is behind; drop this frame rather than stalling

    finally:
        if writer is not None:
            writer.release()
            # Re-encode mp4v -> browser-playable H.264, re-timed to the measured
            # capture rate so playback runs at real-time speed.
            span = (wrote_last - wrote_first) if (wrote_first is not None and wrote_last is not None) else 0
            real_fps = (wrote_n - 1) / span if (wrote_n > 1 and span > 0) else None
            transcode.to_h264(config.RECORD_RAW_PATH, real_fps=real_fps)
            # Notify dashboard so the re-analyse button becomes available
            pipeline_state.set_last_recording(config.RECORD_RAW_PATH)
        if log_file is not None:
            log_file.close()
        stop_event.set()
