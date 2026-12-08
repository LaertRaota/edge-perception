import cv2
from ultralytics import YOLO

from edge_perception.metrics import StageTimer


def run(config: dict, source: str) -> StageTimer:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {source}")
    model = YOLO(config["model"])
    timer = StageTimer(warmup=config["warmup_frames"])
    try:
        while True:
            timer.start_frame()
            with timer.stage("read"):
                ok, frame = cap.read()
            if not ok:
                break
            with timer.stage("track"):
                results = model.track(frame, persist=True, tracker=config["tracker"],
                                      imgsz=config["imgsz"], conf=config["conf"],
                                      device=config["device"], verbose=False)
            timer.end_frame()
    finally:
        cap.release()
    return timer