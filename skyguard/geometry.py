"""Box maths shared by the detector, the zoom planner and the tracker.

Boxes are ``(x1, y1, x2, y2)`` in pixels of whatever frame they belong to, with
the origin top-left. Crops are the same, and are always integral so they can
index a numpy array directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

Box = Tuple[float, float, float, float]


def area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def centre(box: Sequence[float]) -> Tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def clamp_box(box: Sequence[float], width: int, height: int) -> Box:
    x1 = min(max(box[0], 0.0), width - 1.0)
    y1 = min(max(box[1], 0.0), height - 1.0)
    x2 = min(max(box[2], x1 + 1.0), float(width))
    y2 = min(max(box[3], y1 + 1.0), float(height))
    return (x1, y1, x2, y2)


def expand(box: Sequence[float], factor: float, minimum: float = 0.0) -> Box:
    """Grow a box about its centre, never below ``minimum`` on either side."""
    cx, cy = centre(box)
    half_w = max((box[2] - box[0]) * factor / 2.0, minimum / 2.0)
    half_h = max((box[3] - box[1]) * factor / 2.0, minimum / 2.0)
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def to_aspect(box: Sequence[float], aspect: float) -> Box:
    """Pad the shorter dimension until the box matches ``aspect`` (w / h)."""
    cx, cy = centre(box)
    w = max(box[2] - box[0], 1.0)
    h = max(box[3] - box[1], 1.0)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def fit_inside(box: Sequence[float], width: int, height: int) -> Box:
    """Slide a box back inside the frame, shrinking it only if it cannot fit."""
    w = min(box[2] - box[0], float(width))
    h = min(box[3] - box[1], float(height))
    x1 = min(max(box[0], 0.0), width - w)
    y1 = min(max(box[1], 0.0), height - h)
    return (x1, y1, x1 + w, y1 + h)


def to_int_rect(box: Sequence[float]) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)


@dataclass
class Detection:
    """One box from the detector."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int = 0
    origin: str = "base"      # base | zoom | sweep
    zoom_factor: float = 1.0  # how much magnification produced it

    @property
    def box(self) -> Box:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def area(self) -> float:
        return area(self.box)

    def as_dict(self) -> dict:
        return {
            "box": [round(v, 1) for v in self.box],
            "cls": int(self.cls),
            "conf": round(float(self.conf), 3),
            "origin": self.origin,
            "zoom": round(self.zoom_factor, 2),
        }


def plan_crop(
    box: Sequence[float],
    frame_w: int,
    frame_h: int,
    *,
    pad: float = 1.8,
    minimum: int = 96,
    aspect: float = 1.0,
    max_upscale: float = 1.6,
    target: int = 320,
) -> Tuple[int, int, int, int]:
    """Work out the region to re-inspect around ``box``.

    The crop is padded (so a moving target does not fall out of it), reshaped to
    ``aspect`` - the frame's own ratio, which keeps the model's input tensor the
    same shape and cost as the full-frame pass - kept inside the frame, and never
    made so small that feeding it to the model would just be magnifying noise.
    That last one is what ``max_upscale`` guards against.
    """
    floor = max(float(minimum), target / max(max_upscale, 1.0))
    padded = expand(box, pad, minimum=floor)
    shaped = to_aspect(padded, aspect)
    inside = fit_inside(shaped, frame_w, frame_h)
    return to_int_rect(clamp_box(inside, frame_w, frame_h))


def sweep_tiles(
    frame_w: int, frame_h: int, grid: int, overlap: float = 0.15
) -> List[Tuple[int, int, int, int]]:
    """An NxN grid of overlapping tiles for patrolling an empty frame.

    The grid is square on purpose: dividing both sides by the same number gives
    tiles with the frame's own aspect ratio, so the model's input tensor keeps
    the same shape - and the same cost - as the full-frame pass. A 3x3 patrol
    therefore inspects each tile at three times the detail for the price of one
    ordinary detection.
    """
    cols = rows = max(1, grid)
    aspect = frame_w / max(frame_h, 1)
    tile_w = frame_w / cols
    tile_h = frame_h / rows
    grow_x = tile_w * overlap / 2
    grow_y = tile_h * overlap / 2
    tiles = []
    for row in range(rows):
        for col in range(cols):
            x1 = col * tile_w - grow_x
            y1 = row * tile_h - grow_y
            box = (x1, y1, x1 + tile_w + 2 * grow_x, y1 + tile_h + 2 * grow_y)
            box = fit_inside(to_aspect(box, aspect), frame_w, frame_h)
            tiles.append(to_int_rect(clamp_box(box, frame_w, frame_h)))
    return tiles
