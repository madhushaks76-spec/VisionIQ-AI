import cv2
from detector import detect_objects
from mivolo_analyzer import analyze_frame


def start_camera():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Camera could not be opened!")
        return

    print("VISIONIQ AI camera started. Press Q to exit.")

    while True:
        ret, frame = camera.read()

        if not ret:
            break

        original_frame = frame.copy()

        # YOLO object detection and counting
        _, counts = detect_objects(original_frame)

        # MiVOLO face/person detection and age estimation
        frame = analyze_frame(original_frame)

        person_count = counts.get("person", 0)
        object_count = sum(
            count for label, count in counts.items()
            if label != "person"
        )

        cv2.putText(
            frame, f"People: {person_count}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"Objects: {object_count}",
            (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.imshow("VISIONIQ AI - Intelligent Vision", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_camera()
