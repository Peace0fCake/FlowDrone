# Runs the full pipeline on every video in Samples/ with display off.
# Writes per-video CSVs to output/test_<name>/tracks.csv

import sys
import os
import traceback
from pathlib import Path

import config

SAMPLES = sorted(Path("Samples").glob("*.mp4"))
if not SAMPLES:
    sys.exit("No .mp4 files found in Samples/")

for video in SAMPLES:
    print(f"\n{'='*60}")
    print(f"Testing: {video.name}")
    print('='*60)

    # Override config for this run
    config.STREAM_SOURCE  = str(video)
    config.DISPLAY        = False
    config.STORAGE_PATH   = f"output/test_{video.stem}/tracks.json"

    # Re-import pipeline modules fresh for each video
    import importlib
    import capture, detector, homography, tracks, storage
    for mod in (capture, detector, homography, tracks, storage):
        importlib.reload(mod)

    try:
        import main
        importlib.reload(main)
        main.main()
    except Exception:
        print(f"ERROR on {video.name}:")
        traceback.print_exc()

print("\nAll videos processed. Check output/test_*/tracks.json for results.")
