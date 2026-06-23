"""
Smoke-test for the live RTMP pipeline.

Starts mediamtx, pushes a synthetic ffmpeg test stream, reads N frames
through capture.connect_live(), then reports frame shape and timestamps.
No YOLO model or drone required.
"""

import subprocess
import sys
import threading
import time

RTMP_URL  = "rtmp://localhost:1935/live/drone"
N_FRAMES  = 60
WAIT_S    = 3       # seconds to let mediamtx + ffmpeg settle before reading


def main():
    # ── 1. Start mediamtx ──────────────────────────────────────
    mtx = subprocess.Popen(
        ["./mediamtx", "mediamtx.yml"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("mediamtx started (pid %d)" % mtx.pid)
    time.sleep(1)

    # ── 2. Push synthetic colourbar stream with ffmpeg ──────────
    ffmpeg_cmd = [
        "ffmpeg", "-loglevel", "error",
        "-re",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
        "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
        "-b:v", "1000k", "-g", "30",
        "-f", "flv", RTMP_URL,
    ]
    ffmpeg = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("ffmpeg test stream started (pid %d)" % ffmpeg.pid)
    print(f"Waiting {WAIT_S}s for stream to stabilise…")
    time.sleep(WAIT_S)

    # ── 3. Read frames through capture.connect_live() ──────────
    import capture

    stop_event = threading.Event()
    frames_read = 0
    first_shape = None
    last_ts     = None
    errors      = 0

    print(f"Reading {N_FRAMES} frames from {RTMP_URL} …")
    try:
        for frame, ts in capture.connect_live(RTMP_URL, stop_event):
            if first_shape is None:
                first_shape = frame.shape
                print(f"  First frame received — shape {frame.shape}, ts={ts:.3f}s")
            frames_read += 1
            last_ts = ts
            if frames_read >= N_FRAMES:
                stop_event.set()
                break
    except Exception as e:
        print(f"ERROR while reading stream: {e}")
        errors += 1

    # ── 4. Report ──────────────────────────────────────────────
    print()
    if frames_read == N_FRAMES and errors == 0:
        elapsed = last_ts if last_ts else 0
        print(f"✓  PASS — read {frames_read} frames  |  shape {first_shape}  |  ~{elapsed:.1f}s elapsed")
    else:
        print(f"✗  FAIL — only read {frames_read}/{N_FRAMES} frames  |  errors: {errors}")

    # ── 5. Clean up ────────────────────────────────────────────
    ffmpeg.terminate()
    mtx.terminate()
    ffmpeg.wait()
    mtx.wait()
    print("Processes stopped.")
    return 0 if (frames_read == N_FRAMES and errors == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
