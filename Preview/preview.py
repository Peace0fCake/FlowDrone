import sys
import warnings
from pathlib import Path
import cv2
import supervision as sv

warnings.filterwarnings("ignore", category=FutureWarning, module="supervision")
from ultralytics import YOLO
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "model.pt"
SAMPLES_DIR = ROOT / "Samples"
OUTPUT_DIR = Path(__file__).parent / "output"
CONFIDENCE = 0.35
IOU = 0.45

# Full VisDrone 10-class mapping
CLASS_NAMES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

# Only show vehicle classes we care about (filter the rest)
VEHICLE_CLASSES = {3, 4, 5, 8, 9}

COLORS = sv.ColorPalette.from_hex([
    "#888888",  # pedestrian
    "#888888",  # people
    "#888888",  # bicycle
    "#00C2FF",  # car   - blue
    "#FF6B35",  # van   - orange
    "#FFD700",  # truck - yellow
    "#888888",  # tricycle
    "#888888",  # awning-tricycle
    "#FF3366",  # bus   - red
    "#00FF94",  # motor - green
])


def annotate(frame, detections):
    labels = [
        f"{CLASS_NAMES.get(int(cls), cls)} {conf:.0%}"
        for cls, conf in zip(detections.class_id, detections.confidence)
    ]
    frame = box_annotator.annotate(frame, detections)
    frame = trace_annotator.annotate(frame, detections)
    frame = label_annotator.annotate(frame, detections, labels)
    return frame


def process(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = OUTPUT_DIR / video_path.name
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    tracker = sv.ByteTrack()

    with tqdm(total=total, desc=video_path.name, unit="fr") as bar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model(frame, conf=CONFIDENCE, iou=IOU, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = detections[
                [c in VEHICLE_CLASSES for c in detections.class_id]
            ]
            detections = tracker.update_with_detections(detections)

            frame = annotate(frame, detections)
            writer.write(frame)
            bar.update(1)

    cap.release()
    writer.release()
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    model = YOLO(MODEL_PATH)

    box_annotator   = sv.BoxAnnotator(color=COLORS, thickness=2)
    trace_annotator = sv.TraceAnnotator(color=COLORS, thickness=2, trace_length=40)
    label_annotator = sv.LabelAnnotator(color=COLORS, text_scale=0.5, text_thickness=1)

    videos = sorted(SAMPLES_DIR.glob("*.mp4"))
    if not videos:
        sys.exit("No .mp4 files found in Samples/")

    print(f"Processing {len(videos)} video(s)...")
    for v in videos:
        process(v)

    print("Done. Annotated videos are in Preview/output/")
