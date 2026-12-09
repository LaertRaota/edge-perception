import cv2
import numpy as np

PALETTE = (
    (75, 25, 230),  # red
    (75, 180, 60),  # green
    (25, 225, 255),  # yellow
    (200, 130, 0),  # blue
    (48, 130, 245),  # orange
    (180, 30, 145),  # purple
    (240, 240, 70),  # cyan
    (230, 50, 240),  # magenta
    (60, 245, 210),  # lime
    (212, 190, 250),  # pink
    (128, 128, 0),  # teal
    (255, 190, 220),  # lavender
)


def color_for(track_id) -> tuple[int, int, int]:
    return PALETTE[track_id % len(PALETTE)]


def bottom_center(box: tuple[float, float, float, float]) -> tuple[int, int]:
    return (int((box[0] + box[2]) / 2), int(box[3]))


def draw_box(
    frame: np.ndarray,
    box: tuple[float, float, float, float],
    label: str,
    color: tuple[int, int, int],
    background: bool = True,
) -> None:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    if not label:
        return

    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
    label_h = text_h + baseline + 4
    top = y1 - label_h if y1 - label_h >= 0 else y1
    if background:
        cv2.rectangle(frame, (x1, top), (x1 + text_w + 4, top + label_h), color, -1)
        text_color = (0, 0, 0)
    else:
        text_color = color
    cv2.putText(
        frame,
        label,
        (x1 + 2, top + text_h + 2),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_trail(frame: np.ndarray, points, color: tuple[int, int, int]) -> None:
    if len(points) < 2:
        return
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], False, color, 2, lineType=cv2.LINE_AA)


def drop_lost(trails: dict, active_ids: set[int]) -> None:
    for track_id in list(trails):
        if track_id not in active_ids:
            del trails[track_id]


def draw_tracks(
    frame: np.ndarray, result, trails: dict, draw_conf: float, background: bool = True
) -> None:
    boxes = result.boxes
    if not boxes.is_track:
        return
    ids = boxes.id.int().tolist()
    for box, track_id, conf, cls in zip(
        boxes.xyxy.tolist(), ids, boxes.conf.tolist(), boxes.cls.int().tolist()
    ):
        trails[track_id].append(bottom_center(box))
        if conf < draw_conf:
            continue
        color = color_for(track_id)
        draw_trail(frame, trails[track_id], color)
        draw_box(
            frame, box, f"#{track_id} {result.names[cls]} {conf:.2f}", color, background
        )
    drop_lost(trails, set(ids))
