import cv2
from pathlib import Path

# Load face detection model
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Load age estimation model
model_path = Path(__file__).resolve().parent / "models" / "age_model"

age_net = cv2.dnn.readNetFromCaffe(
    str(model_path / "age_deploy.prototxt"),
    str(model_path / "age_net.caffemodel")
)

AGE_GROUPS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)"
]

def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        blob = cv2.dnn.blobFromImage(
            face,
            1.0,
            (227, 227),
            (78.426, 87.769, 114.896),
            swapRB=False
        )

        age_net.setInput(blob)
        predictions = age_net.forward()

        age = AGE_GROUPS[predictions[0].argmax()]

        label = f"Estimated age: {age}"

        cv2.rectangle(
            frame, (x, y), (x+w, y+h), (0, 255, 0), 2
        )

        cv2.putText(
            frame, label, (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

    return frame