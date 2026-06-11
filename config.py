# Central config — edit here rather than hunting through files

# --- Video source ---
STREAM_SOURCE = "Samples/VID-20260603-WA0000.mp4"

# --- Camera / drone ---
DRONE_ALTITUDE_M = 20.0
CAMERA_HFOV_DEG  = 72.0    # DJI Mini 3: 82.1° diagonal FOV -> ~72° horizontal at 16:9
CAMERA_TILT_DEG  = 45.0    # depression angle from horizontal (90 = straight down)

# --- Model ---
MODEL_PATH           = "model.pt"
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD        = 0.45
VEHICLE_CLASSES      = [3, 4, 5, 8, 9]   # VisDrone: car, van, truck, bus, motor
FRAME_SKIP           = 2                  # run YOLO every Nth frame

# --- Speed ---
SPEED_LIMIT_KMH    = 50.0
SPEED_LIMIT_MARGIN = 0.075   # 7.5% over limit triggers flag
SPEED_WARMUP_FRAMES = 5      # discard first N speed samples
SPEED_WINDOW_SIZE   = 12     # rolling average window
MIN_TRACK_LENGTH    = 8      # discard tracks shorter than this

# --- Optical flow ---
FLOW_MAX_FEATURES = 200
FLOW_MIN_FEATURES = 30       # reinitialize when feature count drops below this
FLOW_QUALITY      = 0.01
FLOW_MIN_DISTANCE = 7.0

# --- Recalibration ---
RECAL_ERROR_THRESHOLD = 3.0  # mean reprojection error (pixels) that triggers reinit

# --- Re-ID ---
REID_SIMILARITY_THRESHOLD = 0.75
REID_TIME_WINDOW_S        = 3.0   # seconds to keep closed tracks available for re-ID

# --- Output ---
STORAGE_PATH = "output/tracks.json"
DISPLAY      = False          # show live annotated window (set False for headless)
GRID_ENABLED   = True         # overlay ground-plane grid on output video
GRID_SPACING_M = 5            # metres between grid lines
VIDEO_OUT    = "output/annotated.mp4"  # set to None to disable video writing
VIDEO_OUT_SIZE = (1920, 1080)          # resize output frames; set to None for native
