# One-off: re-encode every mp4 under OUTPUT_DIR to browser-playable H.264.
#
# Existing runs were recorded with the mp4v fourcc, which browsers can't play
# in a <video> tag. This walks output/ and transcodes each .mp4 in place,
# skipping files that are already H.264 (idempotent — safe to re-run).
#
#   python transcode_existing.py            # convert output/
#   python transcode_existing.py some/dir   # convert a different folder

import sys
from pathlib import Path

import config
import transcode


def main(root=None):
    root = Path(root or config.OUTPUT_DIR)
    if not transcode.ffmpeg_available():
        print("ffmpeg not found on PATH — install it or add it to PATH first.")
        return 1
    if not root.exists():
        print(f"No such folder: {root}")
        return 1

    mp4s = sorted(root.rglob("*.mp4"))
    print(f"Scanning {root} — {len(mp4s)} mp4 file(s)")
    converted = skipped = failed = 0
    for p in mp4s:
        codec = transcode._video_codec(str(p))
        if codec == "h264":
            skipped += 1
            continue
        print(f"  {p.relative_to(root)}  ({codec or '?'}) ...", end=" ", flush=True)
        if transcode.to_h264(p, skip_if_h264=False, quiet=True):
            print("done")
            converted += 1
        else:
            print("FAILED")
            failed += 1

    print(f"\nConverted {converted}, already H.264 {skipped}, failed {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
