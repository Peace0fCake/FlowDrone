import csv
import datetime
import io
import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context

import config
from dashboard.state import pipeline_state

app = Flask(__name__, template_folder="templates")
app.config["JSON_SORT_KEYS"] = False

# ---------------------------------------------------------------------------
# mediamtx lifecycle
# ---------------------------------------------------------------------------

_mediamtx_proc  = None
_mediamtx_lock  = threading.Lock()


def _port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


_PROJECT_ROOT = Path(__file__).parent.parent


def ensure_mediamtx():
    """Start mediamtx if it isn't already listening on port 1935."""
    global _mediamtx_proc
    with _mediamtx_lock:
        if _port_open(1935):
            return True, "already running"

        binary = _PROJECT_ROOT / "mediamtx"
        cfg    = _PROJECT_ROOT / "mediamtx.yml"
        if not binary.exists():
            return False, "mediamtx binary not found"
        if not cfg.exists():
            return False, "mediamtx.yml not found"

        _mediamtx_proc = subprocess.Popen(
            [str(binary), str(cfg)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Wait up to 3 s for port to open
        for _ in range(30):
            time.sleep(0.1)
            if _port_open(1935):
                return True, f"started (pid {_mediamtx_proc.pid})"
        return False, "mediamtx started but port 1935 never opened"


def stop_mediamtx():
    global _mediamtx_proc
    with _mediamtx_lock:
        if _mediamtx_proc and _mediamtx_proc.poll() is None:
            _mediamtx_proc.terminate()
            _mediamtx_proc.wait(timeout=5)
            _mediamtx_proc = None


# ---------------------------------------------------------------------------
# Video feed
# ---------------------------------------------------------------------------

_NO_SIGNAL_JPEG = None

def _make_no_signal():
    global _NO_SIGNAL_JPEG
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(img, "No signal", (220, 190), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (80, 80, 80), 2, cv2.LINE_AA)
    _, buf = cv2.imencode(".jpg", img)
    _NO_SIGNAL_JPEG = buf.tobytes()

_make_no_signal()


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            # Fall back to the raw recorder feed when YOLO hasn't produced a
            # frame yet (model loading, no model, stream just started).
            frame = pipeline_state.jpeg_frame or pipeline_state.raw_jpeg_frame or _NO_SIGNAL_JPEG
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.033)
    return Response(stream_with_context(generate()),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ---------------------------------------------------------------------------
# State / tracks API
# ---------------------------------------------------------------------------

@app.route("/api/state")
def api_state():
    all_tracks = pipeline_state.completed_tracks + pipeline_state.active_tracks
    return jsonify({
        "stats":            pipeline_state.stats,
        "running":          pipeline_state.pipeline_running,
        "tracks":           all_tracks,
        "mediamtx":         _port_open(1935),
        "stream_active":    pipeline_state.stream_active,
        "recorder_frames":  pipeline_state.recorder_frames,
        "last_recording":   pipeline_state.last_recording_path,
    })


# ---------------------------------------------------------------------------
# Config API
# ---------------------------------------------------------------------------

_RUNTIME_SAFE = {
    "SPEED_LIMIT_KMH", "SPEED_LIMIT_MARGIN", "CONFIDENCE_THRESHOLD",
    "IOU_THRESHOLD", "FRAME_SKIP", "DISPLAY", "GRID_ENABLED",
    "RECORD_RAW", "LOG_HOMOGRAPHY",
}

_RESTART_REQUIRED = {
    "RTMP_URL", "DRONE_ALTITUDE_M", "CAMERA_DFOV_DEG",
    "CAMERA_TILT_DEG", "MODEL_PATH", "LIVE_MODE", "VIDEO_OUT",
    "QUEUE_MAXSIZE", "RECONNECT_ATTEMPTS", "RECONNECT_DELAY_S",
    "INPUT_DIR", "OUTPUT_DIR",
}

# CAMERA_HFOV_DEG is derived from CAMERA_DFOV_DEG; not user-editable.

_ALL_EDITABLE = _RUNTIME_SAFE | _RESTART_REQUIRED


@app.route("/api/config", methods=["GET"])
def api_config_get():
    fields = []
    for key in sorted(_ALL_EDITABLE):
        fields.append({
            "key":              key,
            "value":            getattr(config, key, None),
            "requires_restart": key in _RESTART_REQUIRED,
        })
    return jsonify(fields)


@app.route("/api/config", methods=["POST"])
def api_config_post():
    data = request.get_json(force=True)
    applied          = []
    restart_required = []
    for key, value in data.items():
        if key not in _ALL_EDITABLE:
            continue
        # Coerce to the type of the current value
        current = getattr(config, key, None)
        try:
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, float):
                value = float(value)
            elif isinstance(current, int):
                value = int(value)
            else:
                value = str(value)
        except (TypeError, ValueError):
            continue
        setattr(config, key, value)
        if key == "CAMERA_DFOV_DEG":
            # Keep the derived horizontal FOV in sync whenever diagonal changes.
            config.CAMERA_HFOV_DEG = config._dfov_to_hfov(value)
        if key in _RESTART_REQUIRED:
            restart_required.append(key)
        else:
            applied.append(key)
    _save_config_memory()
    return jsonify({"applied": applied, "requires_restart": restart_required})


# ---------------------------------------------------------------------------
# Pipeline control
# ---------------------------------------------------------------------------

_MEMORY_PATH = _PROJECT_ROOT / "config_memory.json"


def load_config_memory():
    """Apply any previously saved config values on server startup."""
    if not _MEMORY_PATH.exists():
        return
    try:
        saved = json.loads(_MEMORY_PATH.read_text())
    except Exception:
        return
    for key, value in saved.items():
        if key not in _ALL_EDITABLE:
            continue
        current = getattr(config, key, None)
        try:
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, float):
                value = float(value)
            elif isinstance(current, int):
                value = int(value)
            else:
                value = str(value)
        except (TypeError, ValueError):
            continue
        setattr(config, key, value)
        if key == "CAMERA_DFOV_DEG":
            config.CAMERA_HFOV_DEG = config._dfov_to_hfov(value)


def _save_config_memory():
    """Persist all editable config values so they survive server restarts."""
    snap = {k: getattr(config, k) for k in _ALL_EDITABLE}
    try:
        _MEMORY_PATH.write_text(json.dumps(snap, indent=2))
    except Exception:
        pass


def _save_run_config(out_dir: Path):
    """Snapshot all editable config values into run_config.json for later review."""
    snap = {k: getattr(config, k) for k in sorted(_ALL_EDITABLE)}
    (out_dir / "run_config.json").write_text(json.dumps(snap, indent=2))


@app.route("/api/control", methods=["POST"])
def api_control():
    data   = request.get_json(force=True)
    action = data.get("action")

    if action == "stop":
        pipeline_state.stop_event.set()
        pipeline_state.set_running(False)  # optimistic: UI updates immediately
        return jsonify({"ok": True})

    if action == "toggle_record":
        config.RECORD_RAW = not config.RECORD_RAW
        return jsonify({"recording": config.RECORD_RAW})

    if action == "reset_homography":
        pipeline_state.request_homography_reset()
        return jsonify({"ok": True})

    if action == "start":
        # Use is_alive() rather than pipeline_running: the stop action sets
        # pipeline_running=False optimistically while the thread may still be
        # cleaning up.
        if pipeline_state.pipeline_thread and pipeline_state.pipeline_thread.is_alive():
            pipeline_state.stop_event.set()
            pipeline_state.pipeline_thread.join(timeout=3)

        mode   = data.get("mode", "file")
        source = data.get("source", "")

        if mode == "live":
            ok, msg = ensure_mediamtx()
            if not ok:
                return jsonify({"error": f"Could not start RTMP server: {msg}"}), 500
            print(f"mediamtx: {msg}")

        # Fresh event so this run's threads are isolated from any previous run.
        # Old recorder/StreamReader threads still hold a reference to the old
        # (set) event and will exit when they next check it.
        pipeline_state.stop_event = threading.Event()
        pipeline_state.reset_tracks()

        import main as _main

        def _run():
            my_thread = threading.current_thread()
            pipeline_state.set_running(True)

            # Build a recognisable run name: date_time_stem_h<alt>m_fov<fov>deg
            now      = datetime.datetime.now()
            ts       = now.strftime("%Y-%m-%d_%H-%M-%S")
            alt      = int(config.DRONE_ALTITUDE_M)
            fov      = int(config.CAMERA_DFOV_DEG)

            try:
                if mode == "live":
                    config.RTMP_URL  = source or config.RTMP_URL
                    config.LIVE_MODE = True

                    run_name = f"{ts}_livestream_h{alt}m_fov{fov}deg"
                    out_dir  = Path(config.OUTPUT_DIR) / run_name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    _save_run_config(out_dir)

                    # Temporarily point config paths at this run's folder so
                    # run_live() / recorder.py pick them up.
                    _orig = {k: getattr(config, k) for k in
                             ("VIDEO_OUT", "RECORD_RAW", "RECORD_RAW_PATH", "HOMOGRAPHY_LOG_PATH", "STORAGE_PATH")}
                    if config.VIDEO_OUT:
                        config.VIDEO_OUT = str(out_dir / f"{run_name}.mp4")
                    config.RECORD_RAW          = config.VIDEO_OUT_RAW
                    config.RECORD_RAW_PATH     = str(out_dir / "raw.mp4")
                    config.HOMOGRAPHY_LOG_PATH = str(out_dir / "homography.jsonl")
                    config.STORAGE_PATH        = str(out_dir / "tracks.json")
                    try:
                        _main.run_live()
                    finally:
                        for k, v in _orig.items():
                            setattr(config, k, v)
                else:
                    config.LIVE_MODE = False
                    stem     = Path(source).stem
                    run_name = f"{ts}_{stem}_h{alt}m_fov{fov}deg"
                    out_dir  = Path(config.OUTPUT_DIR) / run_name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    _save_run_config(out_dir)

                    # Point the homography log at this run's folder (restored after).
                    _orig_hom = config.HOMOGRAPHY_LOG_PATH
                    config.HOMOGRAPHY_LOG_PATH = str(out_dir / "homography.jsonl")

                    # Resolve path: source is relative to INPUT_DIR unless absolute
                    full_src = (source if Path(source).is_absolute()
                                else str(Path(config.INPUT_DIR) / source))
                    try:
                        _main.run(
                            source        = full_src,
                            video_out     = str(out_dir / f"{run_name}.mp4") if config.VIDEO_OUT else None,
                            raw_video_out = str(out_dir / "raw.mp4") if config.VIDEO_OUT_RAW else None,
                            storage_path  = str(out_dir / "tracks.json"),
                        )
                    finally:
                        config.HOMOGRAPHY_LOG_PATH = _orig_hom
            finally:
                # Only clear the running flag if we're still the current pipeline.
                # A stale thread that outlasted a stop+restart must not overwrite
                # the new pipeline's state.
                if pipeline_state.pipeline_thread is my_thread:
                    pipeline_state.set_running(False)

        t = threading.Thread(target=_run, daemon=True, name="pipeline")
        pipeline_state.pipeline_thread = t
        t.start()
        return jsonify({"ok": True, "mode": mode})

    return jsonify({"error": "unknown action"}), 400


# ---------------------------------------------------------------------------
# Post-stream re-analysis (last recording — header button)
# ---------------------------------------------------------------------------

@app.route("/api/reanalyse", methods=["POST"])
def api_reanalyse():
    rec_path = pipeline_state.last_recording_path
    if not rec_path or not Path(rec_path).exists():
        return jsonify({"error": "No recording available to re-analyse"}), 404
    return _start_reanalyse(rec_path)


# ---------------------------------------------------------------------------
# Per-run delete and re-analysis
# ---------------------------------------------------------------------------

def _start_reanalyse(src_path):
    """Shared logic: kick off a new analysis run from an existing video file."""
    if pipeline_state.pipeline_thread and pipeline_state.pipeline_thread.is_alive():
        return jsonify({"error": "Pipeline already running — stop it first"}), 409

    pipeline_state.stop_event = threading.Event()
    pipeline_state.reset_tracks()

    import main as _main

    now      = datetime.datetime.now()
    ts       = now.strftime("%Y-%m-%d_%H-%M-%S")
    alt      = int(config.DRONE_ALTITUDE_M)
    fov      = int(config.CAMERA_DFOV_DEG)
    stem     = Path(src_path).stem
    run_name = f"{ts}_{stem}_reanalysis_h{alt}m_fov{fov}deg"
    out_dir  = Path(config.OUTPUT_DIR) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_run_config(out_dir)

    def _run():
        my_thread = threading.current_thread()
        pipeline_state.set_running(True)
        _orig_hom = config.HOMOGRAPHY_LOG_PATH
        config.HOMOGRAPHY_LOG_PATH = str(out_dir / "homography.jsonl")
        try:
            _main.run(
                source        = str(src_path),
                video_out     = str(out_dir / f"{run_name}.mp4") if config.VIDEO_OUT else None,
                raw_video_out = None,
                storage_path  = str(out_dir / "tracks.json"),
            )
        finally:
            config.HOMOGRAPHY_LOG_PATH = _orig_hom
            if pipeline_state.pipeline_thread is my_thread:
                pipeline_state.set_running(False)

    t = threading.Thread(target=_run, daemon=True, name="pipeline")
    pipeline_state.pipeline_thread = t
    t.start()
    return jsonify({"ok": True, "run_name": run_name})


def _resolve_run_dir(run_name):
    """Return resolved run Path or None if traversal / doesn't exist."""
    root    = Path(config.OUTPUT_DIR).resolve()
    run_dir = (root / run_name).resolve()
    try:
        run_dir.relative_to(root)
    except ValueError:
        return None
    return run_dir if run_dir.exists() else None


@app.route("/api/outputs/<path:run_name>", methods=["DELETE"])
def api_delete_run(run_name):
    run_dir = _resolve_run_dir(run_name)
    if run_dir is None:
        return jsonify({"error": "Not found"}), 404
    if not run_dir.is_dir():
        return jsonify({"error": "Not a run directory"}), 400
    shutil.rmtree(run_dir)
    return jsonify({"ok": True})


@app.route("/api/outputs/<path:run_name>/reanalyse", methods=["POST"])
def api_reanalyse_run(run_name):
    run_dir = _resolve_run_dir(run_name)
    if run_dir is None:
        return jsonify({"error": "Run not found"}), 404
    # Prefer the un-annotated raw copy; fall back to whatever mp4 is present.
    raw = next((p for p in (run_dir / "raw.mp4", run_dir / "raw_stream.mp4") if p.exists()), None)
    annotated = next((p for p in sorted(run_dir.glob("*.mp4"))
                      if p.name not in ("raw.mp4", "raw_stream.mp4")), None)
    src = raw or annotated
    if not src:
        return jsonify({"error": "No video file found in this run"}), 404
    return _start_reanalyse(src)


# ---------------------------------------------------------------------------
# Server-Sent Events — live state stream (replaces client-side polling)
# ---------------------------------------------------------------------------

@app.route("/api/events")
def api_events():
    """Push pipeline state as SSE so the browser never needs to poll."""
    def generate():
        try:
            while True:
                all_tracks = pipeline_state.completed_tracks + pipeline_state.active_tracks
                data = json.dumps({
                    "stats":           pipeline_state.stats,
                    "running":         pipeline_state.pipeline_running,
                    "tracks":          all_tracks,
                    "mediamtx":        _port_open(1935),
                    "stream_active":   pipeline_state.stream_active,
                    "recorder_frames": pipeline_state.recorder_frames,
                    "last_recording":  pipeline_state.last_recording_path,
                })
                yield f"data: {data}\n\n"
                time.sleep(0.5)
        except GeneratorExit:
            pass
    return Response(
        stream_with_context(generate()),
        content_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# mediamtx status
# ---------------------------------------------------------------------------

@app.route("/api/mediamtx", methods=["GET"])
def api_mediamtx_status():
    return jsonify({"listening": _port_open(1935)})


@app.route("/api/mediamtx", methods=["POST"])
def api_mediamtx_control():
    action = request.get_json(force=True).get("action")
    if action == "start":
        ok, msg = ensure_mediamtx()
        return jsonify({"ok": ok, "msg": msg})
    if action == "stop":
        stop_mediamtx()
        return jsonify({"ok": True})
    return jsonify({"error": "unknown action"}), 400


# ---------------------------------------------------------------------------
# File browser
# ---------------------------------------------------------------------------

_VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.ts', '.mts', '.m4v'}


@app.route("/api/file_dialog")
def api_file_dialog():
    """Open a native OS file picker and return the chosen path."""
    import os
    import subprocess as sp

    start_dir = str(Path(config.INPUT_DIR).resolve())
    exts_glob = "*.mp4 *.avi *.mov *.mkv *.ts *.mts *.m4v"
    env = os.environ.copy()  # inherits DISPLAY / WAYLAND_DISPLAY from the shell

    # KDE (Dolphin)
    try:
        r = sp.run(
            ["kdialog", "--getopenfilename", start_dir,
             f"Video files ({exts_glob})"],
            capture_output=True, text=True, timeout=120, env=env,
        )
        if r.returncode == 0 and r.stdout.strip():
            return jsonify({"path": r.stdout.strip()})
    except (FileNotFoundError, sp.TimeoutExpired):
        pass

    # GNOME / GTK
    try:
        r = sp.run(
            ["zenity", "--file-selection",
             f"--filename={start_dir}/",
             f"--file-filter=Video files|{exts_glob}"],
            capture_output=True, text=True, timeout=120, env=env,
        )
        if r.returncode == 0 and r.stdout.strip():
            return jsonify({"path": r.stdout.strip()})
    except (FileNotFoundError, sp.TimeoutExpired):
        pass

    # tkinter fallback (any desktop)
    try:
        import tkinter as tk
        from tkinter import filedialog
        picked = {"path": ""}

        def _pick():
            root = tk.Tk()
            root.withdraw()
            root.wm_attributes("-topmost", True)
            picked["path"] = filedialog.askopenfilename(
                initialdir=start_dir,
                title="Select video file",
                filetypes=[
                    ("Video files", "*.mp4 *.avi *.mov *.mkv *.ts *.mts *.m4v"),
                    ("All files", "*.*"),
                ],
            )
            root.destroy()

        t = threading.Thread(target=_pick)
        t.start()
        t.join(timeout=120)
        return jsonify({"path": picked["path"]})
    except Exception as exc:
        return jsonify({"path": "", "error": str(exc)}), 500


@app.route("/api/samples")
def api_samples():
    """Return all video files under INPUT_DIR, relative to that folder."""
    root = Path(config.INPUT_DIR)
    if not root.exists():
        return jsonify([])
    files = sorted(
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in _VIDEO_EXTS
    )
    return jsonify(files)


def _parse_run_name(name: str):
    """
    Derive (source_type, created_iso) from a run-folder name.

    Run folders are named "{ts}_{stem}_h{alt}m_fov{fov}deg" where ts is
    "%Y-%m-%d_%H-%M-%S"; live runs use the literal stem "livestream".
    Returns ("stream"|"file", ISO-8601 string or None).
    """
    ts_part = name[:19]
    try:
        created = datetime.datetime.strptime(ts_part, "%Y-%m-%d_%H-%M-%S").isoformat()
    except ValueError:
        created = None
    remainder   = name[20:]  # everything after "{ts}_"
    source_type = "stream" if remainder.startswith("livestream") else "file"
    return source_type, created


@app.route("/api/outputs")
def api_outputs():
    """List completed analysis runs in OUTPUT_DIR, newest first."""
    root = Path(config.OUTPUT_DIR)
    if not root.exists():
        return jsonify([])
    runs = []
    for run_dir in sorted(root.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        # Annotated video is named after the run folder; fall back to largest mp4
        annotated = run_dir / f"{run_dir.name}.mp4"
        if not annotated.exists():
            mp4s = sorted(run_dir.glob("*.mp4"), key=lambda p: p.stat().st_size, reverse=True)
            if not mp4s:
                continue
            annotated = mp4s[0]
        # Raw video (un-annotated copy saved alongside)
        raw_mp4 = next((p for p in (run_dir / "raw.mp4", run_dir / "raw_stream.mp4") if p.exists()), None)
        tracks_file = run_dir / "tracks.json"
        tracks_count = 0
        if tracks_file.exists():
            try:
                data = json.loads(tracks_file.read_text())
                tracks_count = len(data) if isinstance(data, list) else 0
            except Exception:
                pass
        source_type, created = _parse_run_name(run_dir.name)
        runs.append({
            "name":         run_dir.name,
            "video":        annotated.relative_to(root).as_posix(),
            "raw_video":    raw_mp4.relative_to(root).as_posix() if raw_mp4 else None,
            "has_tracks":   tracks_file.exists(),
            "has_config":   (run_dir / "run_config.json").exists(),
            "tracks_count": tracks_count,
            "size_mb":      round(annotated.stat().st_size / 1e6, 1),
            "source_type":  source_type,   # "stream" | "file"
            "created":      created,       # ISO 8601 string, or None if unparseable
        })
    return jsonify(runs)


@app.route("/api/outputs/<path:run_name>/tracks")
def api_run_tracks(run_name):
    """Return tracks.json for a completed run.

    Records saved before a given metric/formula existed are recomputed *in memory*
    on the way out (not written), so the dashboard always reflects the current
    flagging/speed logic. The persistent migration is the Recompute button.
    """
    tracks_file = Path(config.OUTPUT_DIR) / run_name / "tracks.json"
    if not tracks_file.exists():
        return jsonify([])
    try:
        records = json.loads(tracks_file.read_text())
    except Exception:
        return jsonify([])
    if isinstance(records, list):
        _light_recompute_records(records, tracks_file.parent)
    return jsonify(records)


# ---------------------------------------------------------------------------
# Recompute (data migration)
# ---------------------------------------------------------------------------
# Re-derive every per-track value from the run's saved point data (world
# positions + timestamps) using the *current* algorithms — without touching the
# video or re-running detection. Used both to refresh the display on read and,
# via the Recompute button, to persist the new values into tracks.json. Intended
# for version updates: bring older datasets up to date when a new derived metric
# or a tweaked formula ships, instead of re-analysing the footage.

def _run_speed_limit(run_dir):
    """This run's own speed limit/margin (from its config snapshot), so the flag
    matches how the run was configured rather than the live config."""
    limit, margin = config.SPEED_LIMIT_KMH, config.SPEED_LIMIT_MARGIN
    cfg_file = run_dir / "run_config.json"
    if cfg_file.exists():
        try:
            rc = json.loads(cfg_file.read_text())
            limit  = rc.get("SPEED_LIMIT_KMH", limit)
            margin = rc.get("SPEED_LIMIT_MARGIN", margin)
        except Exception:
            pass
    return limit, margin


def _sample_times(rec):
    """Reconstruct a timestamp per stored speed sample. With no dropped samples
    there's one speed per position transition, so timestamps[1:] lines up;
    otherwise spread the samples evenly across the track's time span."""
    smooth = rec.get("smooth_speeds") or []
    n = len(smooth)
    if n == 0:
        return [], []
    ts = rec.get("timestamps") or []
    if len(ts) == n + 1:
        return smooth, ts[1:]
    lo = ts[0]  if len(ts) >= 2 else rec.get("entry_timestamp", 0.0)
    hi = ts[-1] if len(ts) >= 2 else rec.get("last_timestamp", lo)
    if n == 1:
        return smooth, [lo]
    return smooth, [lo + (hi - lo) * k / (n - 1) for k in range(n)]


def _light_recompute_record(rec, limit, margin):
    """Fast read-path refresh: re-derive the scalar metrics from a track's stored
    smooth_speeds (no Vehicle replay), so changes to the flagging / speed-aggregation
    logic show up immediately on every run. The Recompute button does the full
    replay from raw points (which also regenerates the smoothed series)."""
    from tracks import rolling_avg_speed, speed_confidence, max_sustained_speed
    smooth, times = _sample_times(rec)
    warmup = config.SPEED_WARMUP_FRAMES
    avg  = rolling_avg_speed(smooth)
    mx   = max_sustained_speed(smooth[warmup:], times[warmup:], config.SPEED_FLAG_WINDOW_S)
    span = (times[-1] - times[0]) if len(times) >= 2 else 0.0
    rec["avg_speed_kmh"]    = round(avg, 2) if avg is not None else None
    rec["max_speed_kmh"]    = round(mx, 2) if mx is not None else None
    rec["speed_confidence"] = speed_confidence(rec.get("track_length") or len(rec.get("positions") or []))
    rec["flagged"] = (mx is not None
                      and span >= config.SPEED_MIN_FLAG_SPAN_S
                      and mx > limit * (1 + margin))


def _light_recompute_records(records, run_dir):
    limit, margin = _run_speed_limit(run_dir)
    for r in records:
        if isinstance(r, dict):
            _light_recompute_record(r, limit, margin)


def _recompute_record(rec, name_to_id, limit, margin):
    """Replay one saved track through Vehicle to regenerate all derived fields.
    Returns True if it had enough point data to recompute."""
    from tracks import Vehicle

    positions = rec.get("positions") or []
    times     = rec.get("timestamps") or []
    if len(positions) < 1 or len(times) != len(positions):
        return False

    cid = name_to_id.get(rec.get("dominant_class"), config.VEHICLE_CLASSES[0])
    v = Vehicle(rec.get("track_id", 0), cid, times[0], tuple(positions[0]))
    for i in range(1, len(positions)):
        v.update(cid, times[i], tuple(positions[i]))

    avg  = v.rolling_avg_speed()
    mx   = v.max_sustained_speed()
    span = times[-1] - times[0]
    rec["track_length"]     = v.track_length
    rec["raw_speeds"]       = [round(s, 1) for s in v.raw_speeds]
    rec["smooth_speeds"]    = [round(s, 1) for s in v.smooth_speeds]
    rec["avg_speed_kmh"]    = round(avg, 2) if avg is not None else None
    rec["max_speed_kmh"]    = round(mx, 2) if mx is not None else None
    rec["speed_confidence"] = v.speed_confidence
    rec["entry_timestamp"]  = round(times[0], 3)
    rec["last_timestamp"]   = round(times[-1], 3)
    rec["entry_x_m"]        = round(positions[0][0], 3)
    rec["entry_y_m"]        = round(positions[0][1], 3)
    # Same gate as the live pipeline: sustained over the limit, with enough span.
    rec["flagged"] = (mx is not None
                      and span >= config.SPEED_MIN_FLAG_SPAN_S
                      and mx > limit * (1 + margin))
    return True


def _recompute_records(records, run_dir):
    """Full replay of a run's records in place (used by the Recompute button)."""
    from tracks import CLASS_NAMES
    name_to_id = {name: cid for cid, name in CLASS_NAMES.items()}
    limit, margin = _run_speed_limit(run_dir)
    return sum(1 for r in records
               if isinstance(r, dict) and _recompute_record(r, name_to_id, limit, margin))


@app.route("/api/outputs/<path:run_name>/recompute", methods=["POST"])
def api_recompute_run(run_name):
    run_dir = _resolve_run_dir(run_name)
    if run_dir is None:
        return jsonify({"error": "Run not found"}), 404
    tracks_file = run_dir / "tracks.json"
    if not tracks_file.exists():
        return jsonify({"error": "This run has no tracks.json to recompute"}), 404
    try:
        records = json.loads(tracks_file.read_text())
    except Exception as exc:
        return jsonify({"error": f"Could not read tracks.json: {exc}"}), 400
    if not isinstance(records, list):
        return jsonify({"error": "Unexpected tracks.json format"}), 400

    done = _recompute_records(records, run_dir)
    tracks_file.write_text(json.dumps(records, indent=2))
    return jsonify({"ok": True, "recomputed": done, "tracks": len(records)})


@app.route("/api/outputs/<path:run_name>/config")
def api_run_config(run_name):
    """Return the config snapshot saved at the start of a run."""
    cfg_file = Path(config.OUTPUT_DIR) / run_name / "run_config.json"
    if not cfg_file.exists():
        return jsonify({})
    try:
        return jsonify(json.loads(cfg_file.read_text()))
    except Exception:
        return jsonify({})


@app.route("/api/outputs/<path:run_name>/homography")
def api_run_homography(run_name):
    """Return the per-frame homography log (incl. drone XY track) for a run."""
    log_file = Path(config.OUTPUT_DIR) / run_name / "homography.jsonl"
    if not log_file.exists():
        return jsonify([])
    entries = []
    with open(log_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return jsonify(entries)


@app.route("/media/<path:filepath>")
def serve_media(filepath):
    """Serve video files from OUTPUT_DIR with HTTP range support for HTML5 video."""
    root = Path(config.OUTPUT_DIR).resolve()
    full = (root / filepath).resolve()
    try:
        full.relative_to(root)   # security: reject path traversal
    except ValueError:
        return "Forbidden", 403
    if not full.exists():
        return "Not found", 404
    return send_file(str(full), conditional=True)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

@app.route("/api/export_csv")
def api_export_csv():
    tracks = pipeline_state.completed_tracks
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["track_id", "class", "avg_speed_kmh", "speed_confidence",
                     "track_length", "entry_timestamp", "entry_x_m", "entry_y_m",
                     "flagged", "reidentified"])
    for t in tracks:
        writer.writerow([
            t["track_id"], t["dominant_class"], t.get("avg_speed_kmh"),
            t.get("speed_confidence"), t["track_length"], t["entry_timestamp"],
            t.get("entry_x_m"), t.get("entry_y_m"), t["flagged"], t.get("reidentified"),
        ])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=tracks.csv"},
    )


# ---------------------------------------------------------------------------
# Homography log
# ---------------------------------------------------------------------------

@app.route("/api/homography_log")
def api_homography_log():
    path = Path(config.HOMOGRAPHY_LOG_PATH)
    if not path.exists():
        return jsonify([])
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return jsonify(entries)


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Start helper (called from main.py __main__)
# ---------------------------------------------------------------------------

def start(port=None, debug=False):
    load_config_memory()
    p = port or config.DASHBOARD_PORT
    t = threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=p, debug=debug,
                               use_reloader=False, threaded=True),
        daemon=True,
        name="flask",
    )
    t.start()
    print(f"Dashboard  →  http://localhost:{p}")
    return t
