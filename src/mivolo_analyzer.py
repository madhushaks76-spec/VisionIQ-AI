from pathlib import Path
from types import SimpleNamespace

from mivolo.predictor import Predictor


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DETECTOR_WEIGHTS = (
    PROJECT_ROOT / "MiVOLO" / "models" / "yolov8x_person_face.pt"
)

CHECKPOINT = (
    PROJECT_ROOT / "MiVOLO" / "models" / "mivolo_imbd.pth.tar"
)


# MiVOLO configuration
config = SimpleNamespace(
    detector_weights=str(DETECTOR_WEIGHTS),
    checkpoint=str(CHECKPOINT),
    device="cpu",
    with_persons=True,
    disable_faces=False,
    draw=True
)


# Load model once
print("Loading MiVOLO model...")

predictor = Predictor(config, verbose=True)

print("MiVOLO model loaded successfully!")


def analyze_frame(frame):
    """
    Detect people and faces and estimate age and gender.
    """

    detected_objects, output_frame = predictor.recognize(frame)

    if output_frame is not None:
        return output_frame

    return frame