# zoom.py
# The foveated second look: pick one region worth re-inspecting at full detail.
#
# The wide pass squeezes a 1280x720 frame into 224x128 before the model sees it,
# which is a 5.7x reduction - a drone 8 pixels wide arrives as 1.4 pixels and is
# simply not there any more. Cropping a small region out of the *original* frame
# and running the same 224px model over it puts those pixels back: the same model
# input now covers 3-6x fewer real pixels.
#
# Three kinds of region earn that second inference:
#   follow  a tracked drone (see track.py) that the wide pass saw only weakly or
#           not at all this cycle - without the zoom it would be lost again.
#           Several are taken in turn, least recently looked at first.
#   weak    a new detection the wide pass was unsure about - a closer look
#           decides it
#   patrol  walk a grid one tile at a time. The only thing that can find a
#           target the wide pass cannot see, so it also runs every few cycles
#           while following, and when everything on screen is confident.
#
# Everything here is plain Python on [x1, y1, x2, y2, cls, conf] lists, the same
# detection format server.py already uses.

from typing import Dict, List, Optional, Sequence, Tuple

Rect = Tuple[int, int, int, int]
Det = List


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Overlap between two boxes, 0 when they do not touch."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def same_object(a: Sequence[float], b: Sequence[float], iou_thr: float = 0.4) -> bool:
    """Whether two boxes are one object.

    IoU alone misses the common small-drone case: a tight box from the zoom
    pass inside a looser one from the wide pass, or a box on part of the drone
    inside one around all of it. Their IoU can sit well under 0.4, yet most of
    the smaller box lies inside the larger - so that counts too.
    """
    if iou(a, b) >= iou_thr:
        return True
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return smaller > 0 and inter / smaller >= 0.6


def _fit(x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int) -> Rect:
    """Slide a rectangle back inside the frame, keeping its size and shape.

    Clamping each edge separately would squash the rectangle and change its
    aspect ratio, which is exactly what we are trying to control.
    """
    w = min(x2 - x1, float(frame_w))
    h = min(y2 - y1, float(frame_h))
    x1 = min(max(x1, 0.0), frame_w - w)
    y1 = min(max(y1, 0.0), frame_h - h)
    return (int(round(x1)), int(round(y1)),
            int(round(x1 + w)), int(round(y1 + h)))


def plan_crop(box: Sequence[float], frame_w: int, frame_h: int,
              target_w: int, pad: float = 2.2) -> Rect:
    """The region to re-inspect around ``box``.

    The crop keeps the *frame's* aspect ratio rather than being square. YOLO pads
    its input to a rectangle whose long side is imgsz, so a square crop becomes a
    224x224 tensor while a 16:9 crop becomes 224x128 - measured at 435ms against
    269ms for the same input size. Same detail, over half again the cost.

    Width is at least ``target_w`` so the zoom pass runs at roughly 1:1 with the
    source pixels, and at least ``pad`` times the box so a moving target does not
    fall straight back out of it.
    """
    aspect = frame_w / float(max(frame_h, 1))
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0

    width = max(float(target_w), (box[2] - box[0]) * pad, (box[3] - box[1]) * pad * aspect)
    width = min(width, float(frame_w))
    height = width / aspect
    if height > frame_h:
        height = float(frame_h)
        width = height * aspect

    return _fit(cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2,
                frame_w, frame_h)


def tiles(frame_w: int, frame_h: int, grid: int, overlap: float = 0.15) -> List[Rect]:
    """An NxN patrol grid with overlapping tiles.

    Square on purpose: dividing both sides by the same number gives tiles that
    already carry the frame's aspect ratio, so a patrol pass costs the same as
    the wide pass. The overlap stops a target sitting on a seam from being cut in
    half in both tiles that contain it.
    """
    grid = max(1, int(grid))
    tile_w = frame_w / grid
    tile_h = frame_h / grid
    grow_x = tile_w * overlap / 2
    grow_y = tile_h * overlap / 2
    out: List[Rect] = []
    for row in range(grid):
        for col in range(grid):
            x1 = col * tile_w - grow_x
            y1 = row * tile_h - grow_y
            out.append(_fit(x1, y1, x1 + tile_w + 2 * grow_x, y1 + tile_h + 2 * grow_y,
                            frame_w, frame_h))
    return out


def map_back(dets: Sequence[Det], rect: Rect, crop_w: int, crop_h: int) -> List[Det]:
    """Move boxes found inside a crop back into full-frame coordinates."""
    x1, y1, x2, y2 = rect
    sx = (x2 - x1) / float(max(crop_w, 1))
    sy = (y2 - y1) / float(max(crop_h, 1))
    return [[int(round(x1 + d[0] * sx)), int(round(y1 + d[1] * sy)),
             int(round(x1 + d[2] * sx)), int(round(y1 + d[3] * sy)),
             d[4], d[5]] for d in dets]


def merge(base: Sequence[Det], zoomed: Sequence[Det], iou_thr: float = 0.4) -> List[Det]:
    """Fold the zoom result into the wide-pass detections.

    Where the two agree the zoomed box wins - it looked at more pixels, so both
    its confidence and its position are better. Where the zoom found something
    new, it is added.
    """
    out: List[Det] = [list(d) for d in base]
    for candidate in zoomed:
        best, best_iou = -1, -1.0
        for index, existing in enumerate(out):
            if same_object(candidate, existing, iou_thr):
                score = iou(candidate, existing)
                if score > best_iou:
                    best, best_iou = index, score
        # ...but only if it is at least as confident. Without this a 0.36
        # zoom result silently replaces a 0.90 base detection.
        if best >= 0:
            if candidate[5] >= out[best][5]:
                out[best] = list(candidate)
            # a less confident look at the same thing is not a second drone
        else:
            out.append(list(candidate))
    return out


def detail_gain(crop_w: int, frame_w: int, imgsz: int, zoom_imgsz: int) -> float:
    """How much finer the zoom pass is than the wide pass.

    Measured in model pixels per source pixel. Blowing a crop up past its own
    width invents no detail, hence the min() - so this is a number you could
    check with a ruler rather than a marketing one.
    """
    base = imgsz / float(max(frame_w, 1))
    zoom = min(zoom_imgsz, crop_w) / float(max(crop_w, 1))
    return zoom / base if base > 0 else 1.0


class ZoomPlanner:
    """Chooses the one region to re-inspect this cycle, and remembers the patrol."""

    # While following tracked drones, every this-many-th cycle patrols instead,
    # so a second drone elsewhere can still be found. The tracker holds a
    # followed drone over the one-cycle gap.
    PATROL_EVERY = 4

    def __init__(self, target_w: int = 224, pad: float = 2.2,
                 conf_low: float = 0.15, conf_high: float = 0.70,
                 grid: int = 3, overlap: float = 0.15, patrol: bool = True) -> None:
        self.target_w = target_w
        self.pad = pad
        self.conf_low = conf_low
        self.conf_high = conf_high
        self.grid = grid
        self.overlap = overlap
        self.patrol = patrol
        self._cursor = 0
        self._cycle = 0
        self._looked: Dict[int, int] = {}      # track id -> cycle it was last zoomed
        self._tiles: List[Rect] = []
        self._tile_key: Tuple[int, int, int, float] = (0, 0, 0, 0.0)

    def reset(self) -> None:
        self._cursor = 0
        self._cycle = 0
        self._looked = {}

    def next_roi(self, dets: Sequence[Det], frame_w: int, frame_h: int,
                 tracks: Sequence = ()) -> Optional[Tuple[Rect, str]]:
        """``(rect, reason)`` for this cycle, or None when nothing is worth it.

        ``tracks`` are track.Track objects (anything with ``.id`` and ``.box``).
        """
        if frame_w <= 0 or frame_h <= 0:
            return None
        self._cycle += 1

        # A box already covering a quarter of the frame gets no second look:
        # plan_crop would return the whole frame, making the 'zoom' a plain
        # re-inference that merge then uses to overwrite the original - a
        # confidence pump that walked false positives from 0.61 to 0.81.
        frame_area = float(max(frame_w * frame_h, 1))

        def small(b) -> bool:
            return ((b[2] - b[0]) * (b[3] - b[1])) / frame_area < 0.25

        # Tracked drones the wide pass missed or only half-saw this cycle.
        follow = []
        for t in tracks:
            if not small(t.box):
                continue
            seen = max((d[5] for d in dets if iou(t.box, d) >= 0.2), default=0.0)
            if seen < self.conf_high:
                follow.append(t)
        live = {t.id for t in tracks}
        self._looked = {k: v for k, v in self._looked.items() if k in live}

        patrol_turn = self.patrol and self._cycle % self.PATROL_EVERY == 0
        if follow and not patrol_turn:
            # least recently looked at first, then the least certain
            target = min(follow, key=lambda t: (self._looked.get(t.id, -1),
                                                max((d[5] for d in dets if iou(t.box, d) >= 0.2), default=0.0)))
            rect = plan_crop(target.box, frame_w, frame_h, self.target_w, self.pad)
            # one look can serve every tracked drone inside it
            for t in follow:
                cx, cy = (t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2
                if rect[0] <= cx <= rect[2] and rect[1] <= cy <= rect[3]:
                    self._looked[t.id] = self._cycle
            return rect, "follow"

        tracked = [t.box for t in tracks]
        weak = [d for d in dets
                if self.conf_low <= d[5] < self.conf_high and small(d)
                and not any(iou(d, b) >= 0.2 for b in tracked)]
        if weak and not patrol_turn:
            # The most uncertain one: nearest the middle of the band is where a
            # better look is most likely to change the answer either way.
            middle = (self.conf_low + self.conf_high) / 2
            target = min(weak, key=lambda d: abs(d[5] - middle))
            return plan_crop(target, frame_w, frame_h, self.target_w, self.pad), "weak"

        # Patrol - also when everything on screen is confident. That used to
        # skip the zoom entirely, so one obvious drone hid every small one.
        if not self.patrol:
            return None
        grid = self._grid_for(frame_w, frame_h)
        if not grid:
            return None
        rect = grid[self._cursor % len(grid)]
        self._cursor += 1
        return rect, "patrol"

    def progress(self) -> str:
        total = max(len(self._tiles), 1)
        return f"{(self._cursor - 1) % total + 1}/{total}"

    def _grid_for(self, frame_w: int, frame_h: int) -> List[Rect]:
        key = (frame_w, frame_h, self.grid, self.overlap)
        if key != self._tile_key or not self._tiles:
            self._tiles = tiles(frame_w, frame_h, self.grid, self.overlap)
            self._tile_key = key
            self._cursor = 0
        return self._tiles
