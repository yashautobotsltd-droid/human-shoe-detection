import argparse
import os
import subprocess
import threading
import time
from dataclasses import dataclass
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
WINDOW_NAME = "YOLO Person & Shoe Detection"
DEFAULT_ALERT_TEXT = "Please take out the shoes outside"
_alert_lock = threading.Lock()


def setup_window(fullscreen: bool = True) -> None:
    """Create a resizable window and optionally switch it to fullscreen."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(
            WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )


def handle_window_key(is_fullscreen: bool) -> Tuple[bool, bool]:
    """Process keyboard shortcuts (q/Esc to quit, f to toggle fullscreen)."""
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        return True, is_fullscreen
    if key == ord("f"):
        is_fullscreen = not is_fullscreen
        mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)
    return False, is_fullscreen


@dataclass(frozen=True)
class DetectionResult:
    shoes: List[Tuple[float, float, float, float, float, str]]
    persons: List[Tuple[float, float, float, float, Tuple[int, int, int], str]]
    status_msg: str
    banner_color: Tuple[int, int, int]
    shoe_alert: bool


def _speak_or_beep(text: str) -> None:
    """Speak the alert message offline on Windows (with beep fallback) without overlapping."""
    if not _alert_lock.acquire(blocking=False):
        return
    try:
        if os.name == "nt":
            try:
                env = {**os.environ, "SPEAK_TEXT": text}
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "Add-Type -AssemblyName System.Speech; "
                        "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak($env:SPEAK_TEXT)",
                    ],
                    env=env,
                    creationflags=flags,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass

        if winsound is not None:
            winsound.Beep(1200, 180)
            time.sleep(0.08)
            winsound.Beep(1200, 180)
        else:
            print("\a", end="", flush=True)
    finally:
        _alert_lock.release()


def trigger_sound_alert(text: str = DEFAULT_ALERT_TEXT) -> None:
    """Launch the voice alert in a background thread so video frames never stall."""
    threading.Thread(target=_speak_or_beep, args=(text,), daemon=True).start()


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
    _, w = frame.shape[:2]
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


def extract_detections(
    model: YOLOWorld,
    frame,
    person_conf: float,
    shoe_conf: float,
    imgsz: int = 320,
) -> DetectionResult:
    """Run YOLO-World inference and classify people as wearing shoes or not."""
    min_conf = min(person_conf, shoe_conf)
    results = model.predict(source=frame, conf=min_conf, imgsz=imgsz, verbose=False)[0]

    raw_persons: List[Tuple[float, float, float, float, float]] = []
    shoes: List[Tuple[float, float, float, float, float, str]] = []
    barefeet: List[Tuple[float, float, float, float, float]] = []

    if results.boxes is not None:
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

            if label == "person" and conf >= person_conf:
                raw_persons.append((x1, y1, x2, y2, conf))
            elif label in SHOE_LABELS and conf >= shoe_conf:
                shoes.append((x1, y1, x2, y2, conf, label))
            elif label == "barefoot" and conf >= shoe_conf:
                barefeet.append((x1, y1, x2, y2, conf))

    annotated_persons: List[Tuple[float, float, float, float, Tuple[int, int, int], str]] = []
    wearing_count = 0
    not_wearing_count = 0

    for idx, (px1, py1, px2, py2, pconf) in enumerate(raw_persons, start=1):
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

        annotated_persons.append((px1, py1, px2, py2, color, tag))

    if wearing_count > 0 and not_wearing_count == 0:
        status_msg = f"MESSAGE: Please take out the shoes outside! ({wearing_count})"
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

    return DetectionResult(
        shoes=shoes,
        persons=annotated_persons,
        status_msg=status_msg,
        banner_color=banner_color,
        shoe_alert=wearing_count > 0,
    )


def render_overlay(frame, detection: DetectionResult):
    """Draw bounding boxes and top message banner onto a copy of the frame."""
    annotated = frame.copy()

    for sx1, sy1, sx2, sy2, sconf, slabel in detection.shoes:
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

    for px1, py1, px2, py2, color, tag in detection.persons:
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

    draw_banner(annotated, detection.status_msg, detection.banner_color)
    return annotated


def analyze_frame(
    model: YOLOWorld,
    frame,
    person_conf: float,
    shoe_conf: float,
    imgsz: int = 320,
) -> Tuple[object, str, bool]:
    """Detect people and footwear, annotate the frame, and return (frame, status_message, shoe_alert)."""
    detection = extract_detections(model, frame, person_conf, shoe_conf, imgsz=imgsz)
    return render_overlay(frame, detection), detection.status_msg, detection.shoe_alert


def open_capture(source: Union[str, int], width: int = 640, height: int = 480) -> cv2.VideoCapture:
    """Open a camera or video source with minimal buffering lag."""
    if os.name == "nt" and isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def detect_on_image(
    model: YOLOWorld,
    image_path: str,
    person_conf: float,
    shoe_conf: float,
    imgsz: int = 320,
    sound_enabled: bool = True,
    fullscreen: bool = True,
    alert_text: str = DEFAULT_ALERT_TEXT,
) -> None:
    """Run person + shoe detection on a single image and display the result."""
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated, status_msg, shoe_alert = analyze_frame(
        model, frame, person_conf, shoe_conf, imgsz=imgsz
    )
    print(status_msg)
    if sound_enabled and shoe_alert:
        trigger_sound_alert(alert_text)

    setup_window(fullscreen=fullscreen)
    cv2.imshow(WINDOW_NAME, annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


class AlertTracker:
    """Print status transitions once and rate-limit voice alerts."""

    def __init__(
        self,
        sound_enabled: bool,
        cooldown: float,
        alert_text: str = DEFAULT_ALERT_TEXT,
    ) -> None:
        self.sound_enabled = sound_enabled
        self.cooldown = cooldown
        self.alert_text = alert_text
        self.last_msg: Optional[str] = None
        self.last_alert_time = -cooldown

    def update(self, status_msg: str, shoe_alert: bool) -> None:
        if status_msg != self.last_msg:
            print(status_msg)
            self.last_msg = status_msg

        if self.sound_enabled and shoe_alert and not _alert_lock.locked():
            now = time.monotonic()
            if now - self.last_alert_time >= self.cooldown:
                trigger_sound_alert(self.alert_text)
                self.last_alert_time = now


def _detect_live_async(
    cap: cv2.VideoCapture,
    model: YOLOWorld,
    person_conf: float,
    shoe_conf: float,
    imgsz: int,
    tracker: AlertTracker,
    is_fullscreen: bool,
) -> None:
    """Keep display frames at full camera FPS while running YOLO inference in the background."""
    state_lock = threading.Lock()
    frame_ready = threading.Event()
    stop_event = threading.Event()

    latest_frame = None
    latest_result = DetectionResult(
        shoes=[],
        persons=[],
        status_msg="Starting detection...",
        banner_color=(0, 150, 0),
        shoe_alert=False,
    )

    def worker() -> None:
        nonlocal latest_result
        while not stop_event.is_set():
            if not frame_ready.wait(timeout=0.1):
                continue
            with state_lock:
                frame_to_run = latest_frame
                frame_ready.clear()
            if frame_to_run is None:
                continue

            result = extract_detections(
                model, frame_to_run, person_conf, shoe_conf, imgsz=imgsz
            )
            with state_lock:
                latest_result = result

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            with state_lock:
                latest_frame = frame.copy()
                current_result = latest_result
            frame_ready.set()

            tracker.update(current_result.status_msg, current_result.shoe_alert)
            annotated = render_overlay(frame, current_result)
            cv2.imshow(WINDOW_NAME, annotated)
            should_quit, is_fullscreen = handle_window_key(is_fullscreen)
            if should_quit:
                break
    finally:
        stop_event.set()
        frame_ready.set()
        thread.join(timeout=1.0)


def detect_on_stream(
    model: YOLOWorld,
    source: Union[str, int],
    person_conf: float,
    shoe_conf: float,
    imgsz: int = 320,
    sound_enabled: bool = True,
    alert_cooldown: float = 4.0,
    fullscreen: bool = True,
    alert_text: str = DEFAULT_ALERT_TEXT,
) -> None:
    """Run person + shoe detection on a webcam, stream URL, or video file."""
    cap = open_capture(source)
    setup_window(fullscreen=fullscreen)
    print("Press 'q' or Esc to quit, 'f' to toggle fullscreen.")
    is_live = isinstance(source, int) or source.startswith(("http://", "https://", "rtsp://"))
    tracker = AlertTracker(
        sound_enabled=sound_enabled, cooldown=alert_cooldown, alert_text=alert_text
    )
    is_fullscreen = fullscreen

    try:
        if is_live:
            _detect_live_async(
                cap, model, person_conf, shoe_conf, imgsz, tracker, is_fullscreen
            )
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, status_msg, shoe_alert = analyze_frame(
                model, frame, person_conf, shoe_conf, imgsz=imgsz
            )
            tracker.update(status_msg, shoe_alert)
            cv2.imshow(WINDOW_NAME, annotated)
            should_quit, is_fullscreen = handle_window_key(is_fullscreen)
            if should_quit:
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
        "--imgsz",
        type=int,
        default=320,
        help="Inference resolution (default: 320 for smooth CPU speed; use 640 for max detail)",
    )
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Disable the voice alert when a person wearing shoes is detected",
    )
    parser.add_argument(
        "--alert-cooldown",
        type=float,
        default=4.0,
        help="Minimum seconds between repeated voice alerts (default: 4.0)",
    )
    parser.add_argument(
        "--alert-text",
        default=DEFAULT_ALERT_TEXT,
        help=f"Spoken alert phrase (default: '{DEFAULT_ALERT_TEXT}')",
    )
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Start in a resizable window instead of fullscreen",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    yolo_model = load_shoe_model(args.model)
    src: Union[str, int] = int(args.source) if args.source.isdigit() else args.source
    sound_on = not args.no_sound
    fullscreen = not args.windowed

    if isinstance(src, str) and Path(src).suffix.lower() in IMAGE_EXTENSIONS:
        detect_on_image(
            yolo_model,
            src,
            args.person_conf,
            args.shoe_conf,
            args.imgsz,
            sound_on,
            fullscreen,
            args.alert_text,
        )
    else:
        detect_on_stream(
            yolo_model,
            src,
            args.person_conf,
            args.shoe_conf,
            args.imgsz,
            sound_on,
            args.alert_cooldown,
            fullscreen,
            args.alert_text,
        )
