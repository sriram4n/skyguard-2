"""SkyGuard - drone detection from a drone's own video feed.

The package is deliberately small and dependency-light:

    config     runtime settings (env + JSON file + live edits from the UI)
    logs       console/file logging and the structured event record
    events     in-process pub/sub so every client sees the same event stream
    storage    SQLite persistence for events, alerts and snapshots
    geometry   box maths shared by the detector, the zoom planner and tracking
    engine     the YOLO wrapper: warmup, adaptive input size, one worker thread
    foveate    picks regions worth a second, higher-resolution look
    tracking   turns per-frame boxes into targets that persist across frames
    pipeline   glues the above together for one video source
    phone      ADB/FFmpeg screen capture
    api        FastAPI app
"""

__version__ = "2.0.2"
