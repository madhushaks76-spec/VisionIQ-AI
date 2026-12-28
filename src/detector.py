from ultralytics import YOLO
from collections import Counter

model = YOLO("yolov8n.pt")

def detect_objects(frame):
    results = model(frame)

    annotated_frame = results[0].plot()

    counts = Counter()

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        label = model.names[class_id]
        counts[label] += 1

    return annotated_frame, counts
