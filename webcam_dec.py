# webcam_detect.py
from ultralytics import YOLO
import cv2
import time
import math
from pathlib import Path

# Config
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "best.pt")   # resolved so the script runs from any directory
WEBCAM_INDEX = 0         # change to 1/2 if external cam
IMG_SIZE = 640
CONF = 0.25
SHOW = True              # set False to run headless
SAVE_OUTPUT = False      # set True to save to 'output.mp4'
OUT_PATH = str(BASE_DIR / "runs" / "detect" / "webcam_output.mp4")

def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("Failed to open webcam. Try a different index (0/1) or check permissions.")
        return

    writer = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(OUT_PATH, fourcc, fps, (w, h))

    prev_time = time.time()
    try:
        # stream=True yields results per-frame
        for result in model.predict(source=WEBCAM_INDEX, stream=True, imgsz=IMG_SIZE, conf=CONF):
            frame = result.orig_img        # numpy array (BGR)
            # draw boxes and labels using result.boxes
            if hasattr(result, "boxes") and result.boxes is not None:
                for box in result.boxes:
                    # box.xyxy is a tensor of shape (1,4), box.conf, box.cls
                    xyxy = box.xyxy.cpu().numpy().astype(int)[0]  # [x1,y1,x2,y2]
                    conf = float(box.conf.cpu().numpy()) if hasattr(box, "conf") else 0.0
                    cls = int(box.cls.cpu().numpy()) if hasattr(box, "cls") else 0
                    # Draw
                    x1,y1,x2,y2 = xyxy
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    label = f"{cls} {conf:.2f}"
                    t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                    cv2.rectangle(frame, (x1, y1 - 18), (x1 + t_size[0] + 6, y1), (0,255,0), -1)
                    cv2.putText(frame, label, (x1+3, y1-3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

            # FPS
            now = time.time()
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            if SHOW:
                cv2.imshow("Drone Detection", frame)
                # press 'q' to quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if writer is not None:
                writer.write(frame)

    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
