import cv2

from ultralytics import YOLO

def run(config: dict, source: str) -> int:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {source}")

    frames = 0
    model = YOLO(config["model"])
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = model.track(frame, persist=True, tracker=config["tracker"],
                      imgsz=config["imgsz"], conf=config["conf"],
                      device=config["device"], verbose=False)
            if frames % 30 == 0:
                print(frames, len(results[0].boxes))
            frames += 1
    finally:
        cap.release()
    return frames