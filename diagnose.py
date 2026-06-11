import cv2
from ultralytics import YOLO
import config

model = YOLO(config.MODEL_PATH)
cap = cv2.VideoCapture("Samples/VID-20260603-WA0000.mp4")
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Total frames: {total}")

# Sample frames spread across the video
sample_positions = [0, total//4, total//2, 3*total//4, total-10]

for pos in sample_positions:
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    ok, frame = cap.read()
    if not ok:
        continue
    results = model(frame, conf=0.05, verbose=False)[0]
    boxes = results.boxes
    print(f"Frame {pos:5d}: {len(boxes)} boxes", end="")
    if len(boxes) > 0:
        print(f"  classes={boxes.cls.tolist()}  confs={[round(c,2) for c in boxes.conf.tolist()]}", end="")
    print()
    # Save sample frame for inspection
    cv2.imwrite(f"output/sample_frame_{pos}.jpg", frame)

cap.release()
print(f"\nSample frames saved to output/sample_frame_*.jpg")
