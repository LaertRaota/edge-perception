from collections import deque

import numpy as np

from edge_perception.draw import (
    PALETTE,
    bottom_center,
    color_for,
    draw_box,
    draw_trail,
    drop_lost,
)

GREEN = (0, 255, 0)


def blank_frame():
    return np.zeros((100, 100, 3), dtype=np.uint8)


# ---------- palette ----------
def test_palette_colors_are_unique_and_valid():
    assert len(set(PALETTE)) == len(PALETTE)
    for color in PALETTE:
        assert len(color) == 3
        assert all(isinstance(c, int) and 0 <= c <= 255 for c in color)


# ---------- color_for ----------
def test_same_id_gets_same_color():
    assert color_for(5) == color_for(5)


def test_neighbour_ids_get_different_colors():
    assert color_for(1) != color_for(2)


def test_palette_wraps_around():
    assert color_for(1) == color_for(1 + len(PALETTE))


def test_large_id_still_gets_palette_color():
    assert color_for(347) in PALETTE


# ---------- bottom_center ----------
def test_bottom_center():
    assert bottom_center((10, 20, 30, 60)) == (20, 60)


def test_bottom_center_returns_ints_for_float_box():
    x, y = bottom_center((10.5, 20.2, 30.7, 59.9))
    assert isinstance(x, int) and isinstance(y, int)


# ---------- drop_lost ----------
def test_drop_lost_removes_inactive_tracks():
    trails = {1: deque([(0, 0)]), 2: deque([(1, 1)]), 3: deque([(2, 2)])}
    drop_lost(trails, active_ids={2})
    assert list(trails) == [2]
    assert trails[2] == deque([(1, 1)])


def test_drop_lost_with_no_active_tracks_empties_dict():
    trails = {1: deque([(0, 0)])}
    drop_lost(trails, active_ids=set())
    assert trails == {}


# ---------- draw_box ----------
def test_draw_box_draws_in_place():
    frame = blank_frame()
    result = draw_box(frame, (20.0, 30.0, 60.0, 80.0), "#1 person 0.90", GREEN)
    assert result is None
    assert frame.any()
    assert frame.shape == (100, 100, 3)
    assert frame.dtype == np.uint8


def test_draw_box_uses_corners_not_width_height():
    frame = blank_frame()
    draw_box(frame, (20, 30, 60, 80), "", GREEN)
    assert frame[80, 60].any()          # (x2, y2) corner is drawn; numpy is [row=y, col=x]
    assert not frame[95, 95].any()      # nothing outside the box


def test_draw_box_at_top_edge_does_not_crash():
    frame = blank_frame()
    draw_box(frame, (5, 0, 50, 40), "#2 car 0.70", GREEN)
    assert frame.any()


# ---------- draw_trail ----------
def test_draw_trail_needs_two_points():
    frame = blank_frame()
    draw_trail(frame, [], GREEN)
    draw_trail(frame, [(10, 10)], GREEN)
    assert not frame.any()


def test_draw_trail_draws_line_between_points():
    frame = blank_frame()
    draw_trail(frame, deque([(10, 10), (90, 10)]), GREEN)
    assert frame[10, 50].any()          # middle of the segment