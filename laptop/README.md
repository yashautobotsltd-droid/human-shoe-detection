# Laptop / Desktop Version — Human & Shoe Detection

Runs on Windows, macOS, or Linux laptops using a webcam, video, or image file with an on-screen Red/Green banner and Windows audio alert (`winsound`).

## First-Time Setup on Any Windows Laptop

*(Requires Git and Python 3.8+ installed on that laptop)*

```powershell
git clone https://github.com/yashautobotsltd-droid/human-shoe-detection.git
cd human-shoe-detection
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r laptop\requirements.txt
.\venv\Scripts\python.exe laptop\shoe_detection.py
```
*(If `python` isn't recognized on that PC, try `py -m venv venv` instead.)*

## Running Again Later

Open PowerShell and run:
```powershell
cd human-shoe-detection
.\venv\Scripts\python.exe laptop\shoe_detection.py
```

*(If you activate `venv` first with `.\venv\Scripts\Activate.ps1`, you can run `python laptop\shoe_detection.py` directly. On macOS/Linux, use `./venv/bin/python laptop/shoe_detection.py`.)*

## Usage

### Person + Shoe Detection (`shoe_detection.py`)
```powershell
python laptop\shoe_detection.py
python laptop\shoe_detection.py --source 1
python laptop\shoe_detection.py --source path\to\video.mp4
python laptop\shoe_detection.py --imgsz 320 --person-conf 0.45 --shoe-conf 0.25 --alert-cooldown 3.0
python laptop\shoe_detection.py --no-sound
python laptop\shoe_detection.py --windowed
```
- **Red banner & box + voice alert:** Speaks `"Please take out the shoes outside"` when a person wearing shoes is detected (`--alert-text` to customize, `--no-sound` to mute).
- **Green banner & box:** Person not wearing shoes or no person detected.
- **Shortcuts:** Press **`f`** to toggle fullscreen/windowed, **`q`** or **`Esc`** to quit.

### Human-Only Detection (`human_detection.py`)
```powershell
python laptop\human_detection.py
python laptop\human_detection.py --source path\to\image.jpg
```
Press **`q`** in the video window to quit.
