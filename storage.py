import base64
import json
import os
import cv2
import config


def setup():
    os.makedirs(os.path.dirname(config.STORAGE_PATH) or ".", exist_ok=True)
    return {"records": []}


def save_vehicle(store, vehicle):
    avg = vehicle.rolling_avg_speed()
    max_sustained = vehicle.max_sustained_speed()

    crop_b64 = None
    if vehicle.reference_crop is not None:
        ok, buf = cv2.imencode(".jpg", vehicle.reference_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            crop_b64 = base64.b64encode(buf).decode("ascii")

    store["records"].append({
        "track_id":         vehicle.track_id,
        "dominant_class":   vehicle.dominant_class_name,
        "avg_speed_kmh":    round(avg, 2) if avg is not None else None,
        "max_speed_kmh":    round(max_sustained, 2) if max_sustained is not None else None,
        "speed_confidence": vehicle.speed_confidence,
        "track_length":     vehicle.track_length,
        "entry_timestamp":  round(vehicle.entry_timestamp, 3),
        "last_timestamp":   round(vehicle.timestamps[-1], 3) if vehicle.timestamps else round(vehicle.entry_timestamp, 3),
        "entry_x_m":        round(vehicle.entry_position[0], 3),
        "entry_y_m":        round(vehicle.entry_position[1], 3),
        "flagged":          vehicle.flagged,
        "reidentified":     vehicle.reidentified,
        "crop_jpeg_b64":    crop_b64,
        "positions":        [[round(p[0], 2), round(p[1], 2)] for p in vehicle.positions],
        "timestamps":       [round(t, 3) for t in vehicle.timestamps],
        "raw_speeds":       [round(s, 1) for s in vehicle.raw_speeds],
        "smooth_speeds":    [round(s, 1) for s in vehicle.smooth_speeds],
    })


def close(store):
    with open(config.STORAGE_PATH, "w", encoding="utf-8") as f:
        json.dump(store["records"], f, indent=2)
