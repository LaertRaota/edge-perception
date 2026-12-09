import cv2
import numpy as np


PALETTE = (
    (75, 25, 230),    # red
    (75, 180, 60),    # green
    (25, 225, 255),   # yellow
    (200, 130, 0),    # blue
    (48, 130, 245),   # orange
    (180, 30, 145),   # purple
    (240, 240, 70),   # cyan
    (230, 50, 240),   # magenta
    (60, 245, 210),   # lime
    (212, 190, 250),  # pink
    (128, 128, 0),    # teal
    (255, 190, 220),  # lavender
)


def color_for(track_id) -> tuple[int, int, int]:
    return (PALETTE[track_id % len(PALETTE)])

def bottom_center(box: tuple[float, float, float, float]) -> tuple[int, int]:
    return (int((box[0] + box[2]) / 2), int(box[3]))

def draw_box(frame: np.ndarray, box: tuple[float, float, float, float],
             label: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

def draw_trail(frame: np.ndarray, points, color: tuple[int, int, int]) -> None:
    if len(points) < 2:
        return
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], False, color, 2, lineType=cv2.LINE_AA)

def drop_lost(trails: dict, active_ids: set[int]) -> None:
    for track_id in list(trails):
        if track_id not in active_ids:
            del trails[track_id]
