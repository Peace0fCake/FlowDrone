# Central config — edit here rather than hunting through files

import math as _math

def _dfov_to_hfov(dfov_deg, aspect_w=16, aspect_h=9):
    """Diagonal FOV → horizontal FOV for a given aspect ratio (standard formula)."""
    diag = _math.sqrt(aspect_w ** 2 + aspect_h ** 2)
    return _math.degrees(2 * _math.atan(_math.tan(_math.radians(dfov_deg / 2)) * aspect_w / diag))

# --- Folders ---
INPUT_DIR  = "input"    # place source videos here; sub-folders are scanned recursively
OUTPUT_DIR = "output"   # each run writes its own named sub-folder here

# --- Camera / drone ---
DRONE_ALTITUDE_M = 20.0
CAMERA_DFOV_DEG  = 82.0    # diagonal FOV as labelled by the manufacturer (DJI Mini 3: 82°)
CAMERA_HFOV_DEG  = _dfov_to_hfov(CAMERA_DFOV_DEG)   # derived; used by homography — do not edit directly
CAMERA_TILT_DEG  = 45.0    # depression angle from horizontal (90 = straight down)

# --- Model ---
MODEL_PATH           = "model.pt"
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD        = 0.45
VEHICLE_CLASSES      = [3, 4, 5, 8, 9]   # VisDrone: car, van, truck, bus, motor
FRAME_SKIP           = 1                  # hard minimum frames between YOLO calls
                                          # (1 = no artificial floor); the pipeline
                                          # auto-skips additional frames whenever
                                          # inference takes longer than one frame
                                          # period, keeping analysis in sync with the
                                          # video's own timestamps at all times

# --- Speed ---
SPEED_LIMIT_KMH     = 50.0
SPEED_LIMIT_MARGIN  = 0.075   # 7.5% over limit triggers flag
SPEED_WARMUP_FRAMES = 5       # discard first N speed samples
SPEED_WINDOW_SIZE   = 12      # rolling average window
SPEED_FLAG_WINDOW_S = 5.0     # flag uses the fastest speed *sustained* this many
                              # seconds, so brief spikes never trip the limit and a
                              # car that slows after speeding still stays flagged
SPEED_MIN_FLAG_SPAN_S = 1.5   # a track must be observed at least this long before it
                              # can be flagged — guards against 0.3-0.5 s fragments
                              # whose speed is too noisy to trust
MIN_TRACK_LENGTH    = 8       # discard tracks shorter than this

# --- Optical flow ---
FLOW_MAX_FEATURES = 200
FLOW_MIN_FEATURES = 30        # reinitialize when feature count drops below this
FLOW_QUALITY      = 0.01
FLOW_MIN_DISTANCE = 7.0

# --- Recalibration ---
RECAL_ERROR_THRESHOLD = 3.0   # mean reprojection error (pixels) that triggers reinit

# --- Re-ID ---
REID_SIMILARITY_THRESHOLD  = 0.75
REID_TIME_WINDOW_S         = 3.0   # seconds to keep closed tracks available for re-ID
REID_MAX_ACCEL_MS2         = 11.0  # peak supercar accel (0-100 km/h in ~2.5 s); used as physics ceiling
REID_PARKED_THRESHOLD_KMH  = 5.0   # tracks below this rolling avg are treated as parked for re-ID logic
REID_PARKED_PROXIMITY_M    = 2.0   # within this radius, parked+class match re-IDs without full histogram bar

# --- Speed quality gates ---
MAX_PLAUSIBLE_SPEED_KMH = 150.0   # hard ceiling; individual speed samples above this are discarded
SPEED_SPIKE_FACTOR      = 4.0     # discard a sample if it exceeds N× the current rolling average

# --- Output ---
DISPLAY        = False        # show live annotated window (set False for headless)
GRID_ENABLED   = True         # overlay ground-plane grid on output video
GRID_SPACING_M = 10           # metres between grid lines
VIDEO_OUT      = True         # write annotated video; path is auto-generated per run
VIDEO_OUT_RAW  = True         # also save a clean (un-annotated) copy alongside as raw.mp4
VIDEO_OUT_SIZE = (1920, 1080) # resize output frames; None = native resolution

# --- Recording (live stream capture) ---
RECORD_FPS     = 30           # frame rate written to the raw recording
RECORD_SIZE    = (1920, 1080) # resolution written to the raw recording (width, height)

# --- Live stream ---
LIVE_MODE           = False
RTMP_URL            = "rtmp://localhost:1935/live/drone"
RECONNECT_ATTEMPTS  = 5
RECONNECT_DELAY_S   = 3.0
QUEUE_MAXSIZE       = 30      # frames buffered between capture and YOLO threads (~1s at 30fps)
RECORD_RAW          = False   # write raw stream frames to MP4
LOG_HOMOGRAPHY      = True    # append per-frame homography metrics to JSONL for diagnostics

# --- Dashboard ---
DASHBOARD_ENABLED = True
DASHBOARD_PORT    = 5000

# --- Headless fallback paths (used when running main.py directly without dashboard) ---
STORAGE_PATH        = "output/tracks.json"
RECORD_RAW_PATH     = "output/raw_stream.mp4"
HOMOGRAPHY_LOG_PATH = "output/homography_log.jsonl"
