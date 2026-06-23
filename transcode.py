# Post-processing: re-encode OpenCV's mp4v output to browser-playable H.264.
#
# OpenCV's bundled FFmpeg can't reliably write H.264 (the openh264 DLL is often
# missing/mismatched), so the pipeline records with the mp4v fourcc. Browsers
# can't play mp4v in a <video> tag, so after a writer is released we re-encode
# the file in place to H.264 (yuv420p + faststart) using the system ffmpeg.
#
# This always runs AFTER capture/recording has finished and the VideoWriter is
# released — it never touches the live hot path, so it has no effect on stream
# or detection performance.

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

_FFMPEG = shutil.which("ffmpeg")
_FFPROBE = shutil.which("ffprobe")


def ffmpeg_available() -> bool:
    return _FFMPEG is not None


def _video_codec(path: str):
    """Return the video codec name (e.g. 'h264', 'mpeg4') or None if unknown."""
    if not _FFPROBE:
        return None
    try:
        r = subprocess.run(
            [_FFPROBE, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name", "-of",
             "default=nokey=1:noprint_wrappers=1", path],
            capture_output=True, text=True, timeout=30,
        )
        return r.stdout.strip() or None
    except Exception:
        return None


def to_h264(path, *, skip_if_h264=True, real_fps=None, quiet=False) -> bool:
    """
    Re-encode `path` to H.264 in place. Returns True on success.

    If `real_fps` is given, the stream is re-timed to that constant frame rate
    (re-stamping every frame's PTS), correcting clips that were written with a
    wrong fps tag — e.g. live recordings written at the YOLO/capture rate but
    tagged at a fixed 30fps, which otherwise play back too fast or too slow.

    Safe to call on a missing file or when ffmpeg is unavailable — it just
    returns False without raising, so it can't break the pipeline.
    """
    path = str(path)
    if not _FFMPEG:
        if not quiet:
            print("  transcode: ffmpeg not found on PATH — leaving mp4v as-is")
        return False
    if not os.path.exists(path):
        return False
    # Only skip when already H.264 *and* we're not also re-timing it.
    if skip_if_h264 and real_fps is None and _video_codec(path) == "h264":
        return True  # already browser-playable

    retime = []
    if real_fps and real_fps > 0:
        # setpts=N/FR/TB stamps each frame at index N to a constant FR, and
        # -r FR makes the output constant-frame-rate at that same rate.
        retime = ["-vf", f"setpts=N/{real_fps:.6f}/TB", "-r", f"{real_fps:.6f}"]

    tmp_fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(path) or ".")
    os.close(tmp_fd)
    try:
        r = subprocess.run(
            [_FFMPEG, "-y", "-i", path, *retime,
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             "-an", tmp],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not os.path.getsize(tmp):
            if not quiet:
                print(f"  transcode failed for {Path(path).name}: "
                      f"{r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'unknown error'}")
            os.remove(tmp)
            return False
        os.replace(tmp, path)  # atomic swap on the same filesystem
        if not quiet:
            print(f"  transcoded -> H.264: {Path(path).name}")
        return True
    except Exception as exc:
        if not quiet:
            print(f"  transcode error for {Path(path).name}: {exc}")
        if os.path.exists(tmp):
            os.remove(tmp)
        return False
