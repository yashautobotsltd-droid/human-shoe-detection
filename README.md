# YOLO Human & Shoe Detection

Detects people and checks whether a person is wearing shoes or not, displaying red/green alerts and triggering sound notifications.

## Contents
- [`laptop/shoe_detection.py`](laptop/shoe_detection.py) — Real-time person & shoe detection with red/green banner and audio beep alert.
- [`laptop/human_detection.py`](laptop/human_detection.py) — Human-only YOLO detection.
- [`laptop/requirements.txt`](laptop/requirements.txt) — Python dependencies (`ultralytics`, `opencv-python`).

## Quick Start (Windows Laptop)

**First-time setup:**
```powershell
git clone https://github.com/yashautobotsltd-droid/human-shoe-detection.git
cd human-shoe-detection
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r laptop\requirements.txt
.\venv\Scripts\python.exe laptop\shoe_detection.py
```

**Running again later:**
```powershell
cd human-shoe-detection
.\venv\Scripts\python.exe laptop\shoe_detection.py
```

See [`laptop/README.md`](laptop/README.md) for all options (activated `venv`, video/image input, thresholds, and macOS/Linux).
