import argparse
from pathlib import Path
from typing import Union

import cv2
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def annotate_count(frame, count: int) -> None:
    """Overlay the detected human count on the top-left corner of the frame."""
    cv2.putText(
        frame,
        f"Humans: {count}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
    )


def detect_on_image(model: YOLO, image_path: str, conf: float) -> None:
    """Run YOLO human detection on a single image and display the result."""
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    results = model.predict(source=frame, classes=[0], conf=conf, verbose=False)
    annotated = results[0].plot()
    annotate_count(annotated, len(results[0].boxes))

    cv2.imshow("YOLO Human Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def detect_on_stream(model: YOLO, source: Union[str, int], conf: float) -> None:
    """Run real-time YOLO human detection on a webcam or video stream."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    print("Press 'q' in the video window to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # classes=[0] filters detections to COCO class 0 ('person') only.
            results = model.predict(source=frame, classes=[0], conf=conf, verbose=False)
            annotated = results[0].plot()
            annotate_count(annotated, len(results[0].boxes))

            cv2.imshow("YOLO Human Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def detect_humans(
    source: Union[str, int],
    model_name: str = "yolov8n.pt",
    conf: float = 0.5,
) -> None:
    """Load a YOLO model and detect humans from an image, video, or webcam."""
    model = YOLO(model_name)

    if isinstance(source, str) and Path(source).suffix.lower() in IMAGE_EXTENSIONS:
        detect_on_image(model, source, conf)
        return

    detect_on_stream(model, source, conf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Human detection using YOLO")
    parser.add_argument(
        "--source",
        default="0",
        help="0 for default webcam, or path to a video/image file",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model weights (e.g., yolov8n.pt, yolov8s.pt, yolo11n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold (0.0 - 1.0)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    src: Union[str, int] = int(args.source) if args.source.isdigit() else args.source
    detect_humans(source=src, model_name=args.model, conf=args.conf)
