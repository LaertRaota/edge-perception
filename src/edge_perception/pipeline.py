from collections import defaultdict, deque

import cv2
from ultralytics import YOLO

from edge_perception.draw import draw_tracks
from edge_perception.metrics import StageTimer


def open_writer(cap: cv2.VideoCapture, path: str) -> cv2.VideoWriter:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {path}")
    return writer


def run(
    config: dict, source: str, show: bool = False, save: str | None = None
) -> StageTimer:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {source}")
    writer = None
    try:
        writer = open_writer(cap, save) if save else None
        draw = show or writer is not None
        model = YOLO(config["model"])
        track_args = {
            "persist": True,
            "tracker": config["tracker"],
            "imgsz": config["imgsz"],
            "conf": config["conf"],
            "device": config["device"],
            "verbose": False,
        }
        timer = StageTimer(warmup=config["warmup_frames"])
        trails = defaultdict(lambda: deque(maxlen=config["trail_length"]))

        while True:
            timer.start_frame()
            with timer.stage("read"):
                ok, frame = cap.read()
            if not ok:
                break
            with timer.stage("track"):
                result = model.track(frame, **track_args)[0]
            if draw:
                with timer.stage("draw"):
                    draw_tracks(
                        frame,
                        result,
                        trails,
                        config["draw_conf"],
                        config["label_background"],
                    )
            if writer is not None:
                with timer.stage("write"):
                    writer.write(frame)
            timer.end_frame()

            if show:
                cv2.imshow("edge-perception", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return timer
