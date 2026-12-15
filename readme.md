# SkyGuard.

A drone detection system.

## Running it

Double-click one file:

| Your computer | Double-click this  |
| ------------- | ------------------ |
| Windows       | `SkyGuard.bat`     |
| macOS / Linux | `SkyGuard.command` |

That's it. The launcher does the rest:

1. builds a private virtual environment in `.venv`
2. installs the dependencies
3. downloads the detection model (`best.pt`)
4. starts the server and opens your browser at <http://localhost:8000>

The first run downloads a few hundred MB and takes several minutes. Later runs
start in seconds. Press `Ctrl+C` in the console window to stop the server.

**The only thing you need installed first is Python 3.9 or newer**
(<https://www.python.org/downloads/>). On Windows, tick *"Add python.exe to
PATH"* in the installer. If Python is missing, the launcher says so in plain
English instead of failing with a stack trace.

### Options

Pass these to `SkyGuard.bat` / `SkyGuard.command` from a terminal, or use them
with `python launcher.py` directly:

| Option             | What it does |
| ------------------ | ------------ |
| `--gpu`            | install the CUDA 12.1 build of PyTorch, for NVIDIA GPUs |
| `--port 9000`      | serve on a different port (8000 by default; the launcher moves to the next free port automatically if 8000 is taken) |
| `--host 127.0.0.1` | bind to this machine only (defaults to `0.0.0.0`, so a phone on the same wifi can reach it) |
| `--reinstall`      | rebuild the dependencies after something has gone wrong |
| `--no-browser`     | don't open a browser window |

The manual route still works if you prefer it:

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows
source .venv/bin/activate           # macOS / Linux
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000 --workers 1
```

### Phone streaming (optional)

Phone mode mirrors your phone's screen over a USB cable and runs detection on
it. It uses [scrcpy](https://github.com/Genymobile/scrcpy)'s server, so it is
smooth (30 fps, 60 with a GPU), has no time limit, and follows the phone when
you rotate it. The launcher downloads what it needs (the scrcpy server and
adb) on first run; an existing scrcpy or adb install is used as-is.

1. On the phone, turn on **Developer options** (tap *Build number* seven
   times in *Settings → About phone*), then **USB debugging**.
2. Plug it in, open **Phone Stream**, press **Start**, and tap **Allow** on
   the phone's *"Allow USB debugging?"* prompt.

Unplug it and plug it back in and the stream resumes by itself. While it
runs, the phone's screen is kept awake; that is undone when you press Stop.
Webcam mode needs none of this.

## If something goes wrong

- **"Python was not found"** — install Python from the link above, making sure
  to tick *Add python.exe to PATH*, then run the launcher again.
- **The model download fails** — Google Drive rate-limits popular files.
  Download [best.pt](https://drive.google.com/file/d/1O_r1fPU53s1wvmW7EDEtE1hNk7rbmZjd/view)
  by hand and save it next to `server.py`; the launcher will use it as-is.
- **Anything else during install** — run the launcher with `--reinstall`, or
  delete the `.venv` folder and start it again.

## About

- Model: YOLOv8, `best.pt` — [download](https://drive.google.com/file/d/1O_r1fPU53s1wvmW7EDEtE1hNk7rbmZjd/view?usp=sharing)
- Dataset: <https://www.kaggle.com/datasets/muki2003/yolo-drone-detection-dataset>

With 💻, ☕ & 💖 ~ Sriram
