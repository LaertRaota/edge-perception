import cv2


def run(config: dict, source: str) -> int:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {source}")

    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
    finally:
        cap.release()
    return frames