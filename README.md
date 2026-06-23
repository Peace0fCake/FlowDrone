# FlowDrone

Vehicle speed estimation from drone footage using YOLOv8 detection, optical-flow homography, and Kalman-smoothed tracking.

![FlowDrone annotated output](docs/demo.gif)

FlowDrone analyses video (uploaded files or a live RTMP stream) and produces per-vehicle speed estimates, speeding flags, lane-level analytics, and a full web dashboard for review.

## Pipeline overview

1. **Capture** — read frames from a local video file or an RTMP live stream via mediamtx.
2. **Detection** — YOLOv8 (VisDrone-trained) detects vehicles per frame.
3. **Optical flow** — Lucas-Kanade sparse flow between consecutive frames feeds a homography that maps pixel motion to ground-plane metres, compensating for drone drift.
4. **Tracking** — IoU-based multi-object tracker with histogram re-ID merges fragments into continuous vehicle tracks.
5. **Speed estimation** — world-plane displacement per frame, Kalman-smoothed, with rolling-average and max-sustained-speed metrics.
6. **Flagging** — vehicles exceeding the configured speed limit (sustained over a time window) are flagged.
7. **Dashboard** — Flask-served single-page app with live SSE updates, video playback, per-vehicle detail, lane analytics, and homography diagnostics.

## Quick start

```bash
# Create a virtual environment (Python 3.11 recommended)
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Place a YOLOv8 model trained on VisDrone at the project root
# (the default config expects model.pt)

# Run the dashboard
python main.py
# Open http://localhost:5000
```

A 2-minute demo video is included at `input/demo.mp4` — select it in the Video tab to run an analysis out of the box.

## Modes

| Mode | Description |
|------|-------------|
| **Log** | Browse and replay previously analysed runs from `output/`. Default on startup. |
| **Video** | Select a video from `input/` and run the full detection + tracking pipeline. |
| **Live** | Connect to an RTMP drone stream via mediamtx for real-time analysis. |

## Configuration

All parameters live in [`config.py`](config.py). Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DRONE_ALTITUDE_M` | 20.0 | Drone altitude in metres (scales the homography) |
| `CAMERA_DFOV_DEG` | 82.0 | Diagonal field of view (DJI Mini 3: 82) |
| `CAMERA_TILT_DEG` | 45.0 | Camera depression angle from horizontal |
| `SPEED_LIMIT_KMH` | 50.0 | Speed limit for flagging |
| `SPEED_LIMIT_MARGIN` | 0.075 | Tolerance above the limit before flagging (7.5%) |
| `FRAME_SKIP` | 1 | Minimum frames between YOLO calls |

The dashboard exposes these in the **Analysis config** panel (Video/Live modes) or as a read-only **Run config** snapshot (Log mode). Changes are persisted across restarts in `config_memory.json`.

## Example output

The [`example/`](example/) directory contains full output data from an analysis of the demo video (80 m altitude, 82° FOV):

- [`run_config.json`](example/run_config.json) — configuration snapshot used for the run
- [`tracks.json`](example/tracks.json) — all 326 detected vehicle tracks with positions, timestamps, raw and smoothed speed series (15 flagged for speeding)
- [`homography.jsonl`](example/homography.jsonl) — per-frame homography log with drone ground track, reprojection error, and feature counts

Sample track record (truncated):

```json
{
  "track_id": 72,
  "dominant_class": "car",
  "avg_speed_kmh": 56.41,
  "max_speed_kmh": 63.67,
  "speed_confidence": "high",
  "track_length": 112,
  "flagged": true,
  "positions": [[...], ...],
  "smooth_speeds": [...]
}
```

## Project structure

```
FlowDrone/
  main.py            # pipeline entry point + annotation drawing
  config.py          # all tuneable parameters
  capture.py         # video / RTMP frame reader
  detector.py        # YOLOv8 inference wrapper
  homography.py      # optical-flow homography + ground projection
  tracks.py          # Vehicle class, Kalman filter, re-ID, speed logic
  storage.py         # per-run JSON serialisation
  recorder.py        # raw stream recorder (live mode)
  transcode.py       # post-run video transcoding
  dashboard/
    server.py        # Flask routes, SSE, config API, run management
    state.py         # shared pipeline state singleton
    templates/
      index.html     # single-page dashboard (Tailwind + Chart.js)
  input/             # place source videos here (demo.mp4 included)
  output/            # each analysis run writes a named sub-folder
  example/           # sample output from the demo analysis
  docs/              # images for README
```

## Requirements

- Python 3.11+
- See [`requirements.txt`](requirements.txt) for the full dependency list
- Key libraries: PyTorch (CPU), ultralytics (YOLOv8), OpenCV, Flask, supervision, polars
