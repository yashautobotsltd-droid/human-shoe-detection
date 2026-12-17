import argparse
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
from ultralytics import YOLOWorld

try:
    import winsound
except ImportError:
    winsound = None

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DETECTION_CLASSES = ["person", "shoe", "sneaker", "boot", "sandal", "barefoot"]
SHOE_LABELS = {"shoe", "sneaker", "boot", "sandal"}
_alert_lock = threading.Lock()


def _play_beep() -> None:
    """Play a two-tone alert beep without overlapping previous alerts."""
    if not _alert_lock.acquire(blocking=False):
        return
    try:
        if winsound is not None:
            winsound.Beep(1200, 180)
            time.sleep(0.08)
            winsound.Beep(1200, 180)
        else:
            print("\a", end="", flush=True)
    finally:
        _alert_lock.release()


def trigger_sound_alert() -> None:
    """Launch the alert beep in a background thread so video frames never stall."""
    threading.Thread(target=_play_beep, daemon=True).start()


def load_shoe_model(model_name: str = "yolov8s-worldv2.pt") -> YOLOWorld:
    """Load a YOLO-World model configured to detect people, shoes, and bare feet."""
    model = YOLOWorld(model_name)
    model.set_classes(DETECTION_CLASSES)
    return model


def is_in_foot_zone(
    item_box: Tuple[float, float, float, float],
    person_box: Tuple[float, float, float, float],
) -> bool:
    """Return True if an item's center lies in the lower region of a person's bounding box."""
    ix1, iy1, ix2, iy2 = item_box
    px1, py1, px2, py2 = person_box

    cx = (ix1 + ix2) / 2.0
    cy = (iy1 + iy2) / 2.0

    width = px2 - px1
    height = py2 - py1

    x_min = px1 - 0.1 * width
    x_max = px2 + 0.1 * width
    y_min = py1 + 0.5 * height
    y_max = py2 + 0.1 * height

    return x_min <= cx <= x_max and y_min <= cy <= y_max


def draw_banner(frame, message: str, bg_color: Tuple[int, int, int]) -> None:
    """Draw a high-contrast message banner across the top of the frame."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 48), bg_color, -1)
    cv2.putText(
        frame,
        message,
        (15, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
    )


def analyze_frame(
    model: YOLOWorld,
    frame,
    person_conf: float,
    shoe_conf: float,
) -> Tuple[object, str, bool]:
    """Detect people and footwear, annotate the frame, and return (frame, status_message, shoe_alert)."""
    annotated = frame.copy()
    min_conf = min(person_conf, shoe_conf)
    results = model.predict(source=frame, conf=min_conf, verbose=False)[0]

    persons: List[Tuple[float, float, float, float, float]] = []
    shoes: List[Tuple[float, float, float, float, float, str]] = []
    barefeet: List[Tuple[float, float, float, float, float]] = []

    if results.boxes is not None:
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

            if label == "person" and conf >= person_conf:
                persons.append((x1, y1, x2, y2, conf))
            elif label in SHOE_LABELS and conf >= shoe_conf:
                shoes.append((x1, y1, x2, y2, conf, label))
            elif label == "barefoot" and conf >= shoe_conf:
                barefeet.append((x1, y1, x2, y2, conf))

    wearing_count = 0
    not_wearing_count = 0

    for sx1, sy1, sx2, sy2, sconf, slabel in shoes:
        cv2.rectangle(annotated, (int(sx1), int(sy1)), (int(sx2), int(sy2)), (255, 200, 0), 2)
        cv2.putText(
            annotated,
            f"{slabel} {sconf:.2f}",
            (int(sx1), max(int(sy1) - 6, 60)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 200, 0),
            2,
        )

    for idx, (px1, py1, px2, py2, pconf) in enumerate(persons, start=1):
        pbox = (px1, py1, px2, py2)
        has_shoe = any(is_in_foot_zone(s[:4], pbox) for s in shoes)
        has_barefoot = any(is_in_foot_zone(b[:4], pbox) for b in barefeet)

        if has_shoe:
            wearing_count += 1
            color = (0, 0, 220)
            tag = f"Person {idx}: WEARING SHOES ({pconf:.2f})"
        else:
            not_wearing_count += 1
            color = (0, 200, 0)
            suffix = " (barefoot)" if has_barefoot else ""
            tag = f"Person {idx}: NOT WEARING SHOES{suffix} ({pconf:.2f})"

        cv2.rectangle(annotated, (int(px1), int(py1)), (int(px2), int(py2)), color, 2)
        cv2.putText(
            annotated,
            tag,
            (int(px1), max(int(py1) - 10, 68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    if wearing_count > 0 and not_wearing_count == 0:
        status_msg = f"MESSAGE: Person wearing shoes detected! ({wearing_count})"
        banner_color = (0, 0, 190)
    elif wearing_count > 0 and not_wearing_count > 0:
        status_msg = (
            f"MESSAGE: Wearing shoes: {wearing_count} | Not wearing shoes: {not_wearing_count}"
        )
        banner_color = (0, 0, 190)
    elif not_wearing_count > 0:
        status_msg = f"MESSAGE: Person NOT wearing shoes! ({not_wearing_count})"
        banner_color = (0, 150, 0)
    elif shoes:
        status_msg = f"MESSAGE: Shoes detected ({len(shoes)}), full person not in frame"
        banner_color = (0, 150, 0)
    else:
        status_msg = "No person detected"
        banner_color = (0, 150, 0)

    draw_banner(annotated, status_msg, banner_color)
    return annotated, status_msg, wearing_count > 0


def detect_on_image(
    model: YOLOWorld,
    image_path: str,
    person_conf: float,
    shoe_conf: float,
    sound_enabled: bool = True,
) -> None:
    """Run person + shoe detection on a single image and display the result."""
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated, status_msg, shoe_alert = analyze_frame(model, frame, person_conf, shoe_conf)
    print(status_msg)
    if sound_enabled and shoe_alert:
        trigger_sound_alert()

    cv2.imshow("YOLO Person & Shoe Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def detect_on_stream(
    model: YOLOWorld,
    source: Union[str, int],
    person_conf: float,
    shoe_conf: float,
    sound_enabled: bool = True,
    alert_cooldown: float = 3.0,
) -> None:
    """Run real-time person + shoe detection on a webcam or video stream."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    print("Press 'q' in the video window to quit.")
    last_msg: Optional[str] = None
    last_alert_time = -alert_cooldown
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, status_msg, shoe_alert = analyze_frame(
                model, frame, person_conf, shoe_conf
            )
            if status_msg != last_msg:
                print(status_msg)
                last_msg = status_msg

            if sound_enabled and shoe_alert:
                now = time.monotonic()
                if now - last_alert_time >= alert_cooldown:
                    trigger_sound_alert()
                    last_alert_time = now

            cv2.imshow("YOLO Person & Shoe Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect whether a person is wearing shoes using YOLO-World")
    parser.add_argument(
        "--source",
        default="0",
        help="0 for default webcam, or path to a video/image file",
    )
    parser.add_argument(
        "--model",
        default="yolov8s-worldv2.pt",
        help="YOLO-World model weights (default: yolov8s-worldv2.pt)",
    )
    parser.add_argument(
        "--person-conf",
        type=float,
        default=0.45,
        help="Confidence threshold for person detection (0.0 - 1.0)",
    )
    parser.add_argument(
        "--shoe-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for shoe/barefoot detection (0.0 - 1.0)",
    )
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Disable the audio beep alert when a person wearing shoes is detected",
    )
    parser.add_argument(
        "--alert-cooldown",
        type=float,
        default=3.0,
        help="Minimum seconds between repeated sound alerts (default: 3.0)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    yolo_model = load_shoe_model(args.model)
    src: Union[str, int] = int(args.source) if args.source.isdigit() else args.source
    sound_on = not args.no_sound

    if isinstance(src, str) and Path(src).suffix.lower() in IMAGE_EXTENSIONS:
        detect_on_image(yolo_model, src, args.person_conf, args.shoe_conf, sound_on)
    else:
        detect_on_stream(
            yolo_model,
            src,
            args.person_conf,
            args.shoe_conf,
            sound_on,
            args.alert_cooldown,
        )
