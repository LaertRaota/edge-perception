from collections import defaultdict, deque

import cv2
from ultralytics import YOLO

from edge_perception.draw import (
    bottom_center,
    color_for,
    draw_box,
    draw_trail,
    drop_lost,
)
from edge_perception.metrics import StageTimer


def run(config: dict, source: str, show: bool = False) -> StageTimer:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {source}")
    model = YOLO(config["model"])
    timer = StageTimer(warmup=config["warmup_frames"])
    trails = defaultdict(lambda: deque(maxlen=config["trail_length"]))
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
            if show:
                with timer.stage("draw"):
                    boxes = results[0].boxes
                    if boxes.is_track:
                        ids = boxes.id.int().tolist()
                        for box, track_id, conf, cls in zip(
                            boxes.xyxy.tolist(), ids,
                            boxes.conf.tolist(), boxes.cls.int().tolist(),
                        ):
                            trails[track_id].append(bottom_center(box))
                            if conf < config["draw_conf"]:
                                continue
                            color = color_for(track_id)
                            draw_trail(frame, trails[track_id], color)
                            label = f"#{track_id} {results[0].names[cls]} {conf:.2f}"
                            draw_box(frame, box, label, color)
                        drop_lost(trails, set(ids))

            timer.end_frame()

            if show:
                cv2.imshow("edge-perception", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return timer