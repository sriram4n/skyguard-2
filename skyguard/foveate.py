"""The second look: spend a little compute where it will change the answer.

A full frame at 224px turns a drone 300 metres out into four pixels - below what
the network can call. Running the whole frame at 640px would find it, but costs
seven times as much and would drop the frame rate through the floor.

So instead: detect on a small full frame, then crop *one* region out of the
highest-resolution frame available and run that at a proper input size. The crop
is a fraction of the scene, so the same 320px of model input covers far fewer
real pixels - the drone that was four pixels wide is now forty.

Regions are chosen in this order:

1. targets the detector is unsure about (confidence between the two zoom
   thresholds) - the answer is most likely to change here;
2. targets that just went missing - look where they should have been;
3. confident but tiny targets, refreshed occasionally to keep the lock;
4. when the frame is empty, a patrol that walks a tile grid across the scene,
   which is how a distant drone gets found in the first place.

Only ``zoom_max_passes`` crops go out per cycle, so the cost is bounded and
predictable no matter how busy the frame is.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import RuntimeSettings
from .geometry import Detection, plan_crop, sweep_tiles
from .tracking import CONFIRMED, LOST, Track

Rect = Tuple[int, int, int, int]

REASON_LABELS = {
    "uncertain": "low-confidence target",
    "reacquire": "lost target",
    "refresh": "distant target",
    "patrol": "patrol sweep",
}


@dataclass
class ZoomRequest:
    seq: int
    rect: Rect
    reason: str
    frame_w: int
    frame_h: int
    track_id: Optional[int] = None
    created: float = field(default_factory=time.time)
    zoom_factor: float = 1.0

    @property
    def width(self) -> int:
        return self.rect[2] - self.rect[0]

    @property
    def height(self) -> int:
        return self.rect[3] - self.rect[1]

    def as_dict(self) -> dict:
        return {
            "seq": self.seq,
            "rect": list(self.rect),
            "norm": [
                round(self.rect[0] / max(self.frame_w, 1), 5),
                round(self.rect[1] / max(self.frame_h, 1), 5),
                round(self.rect[2] / max(self.frame_w, 1), 5),
                round(self.rect[3] / max(self.frame_h, 1), 5),
            ],
            "reason": self.reason,
            "label": REASON_LABELS.get(self.reason, self.reason),
            "track_id": self.track_id,
            "zoom": round(self.zoom_factor, 2),
            "age_ms": round((time.time() - self.created) * 1000),
        }


class ZoomPlanner:
    """Chooses the regions and remembers what it has already looked at."""

    #: don't re-inspect the same target more often than this (seconds)
    TRACK_INTERVAL = 0.8
    #: a confident target is only refreshed this often
    REFRESH_INTERVAL = 2.5
    #: a target smaller than this fraction of the frame counts as distant
    SMALL_AREA = 0.010
    #: patrol at least this often even when the budget says no - otherwise a
    #: slow machine would never sweep, and the sweep is what finds far targets
    PATROL_MAX_GAP = 4.0

    def __init__(self) -> None:
        self._seq = itertools.count(1)
        self._last_seen: Dict[int, float] = {}
        self._last_patrol = 0.0
        self._sweep_index = 0
        self._tiles: List[Rect] = []
        self._tile_key: Tuple[int, int, int, float] = (0, 0, 0, 0.0)
        self.passes = 0
        self.hits = 0            # zoom passes that found something
        self.promotions = 0      # zoom passes that found something the base missed

    def plan(
        self,
        tracks: Sequence[Track],
        settings: RuntimeSettings,
        frame_w: int,
        frame_h: int,
        *,
        limit: int = 1,
        base_imgsz: int = 256,
        allow_patrol: bool = True,
    ) -> List[ZoomRequest]:
        if not settings.zoom_enabled or limit <= 0 or frame_w <= 0 or frame_h <= 0:
            return []

        now = time.time()
        candidates: List[Tuple[float, Track, str]] = []
        for track in tracks:
            waited = now - self._last_seen.get(track.id, 0.0)
            conf = max(track.conf, track.conf_ema)
            area_fraction = (
                (track.box[2] - track.box[0]) * (track.box[3] - track.box[1])
                / max(frame_w * frame_h, 1)
            )

            if track.state == LOST or track.misses > 0:
                if waited < self.TRACK_INTERVAL:
                    continue
                score = 3.0 + min(track.misses, 5) * 0.2 + track.peak_conf
                candidates.append((score, track, "reacquire"))
            elif settings.zoom_conf_low <= conf < settings.zoom_conf_high:
                if waited < self.TRACK_INTERVAL:
                    continue
                # Most valuable right in the middle of the band, where a better
                # look is most likely to flip the answer either way.
                middle = (settings.zoom_conf_low + settings.zoom_conf_high) / 2
                span = max(settings.zoom_conf_high - settings.zoom_conf_low, 0.01)
                uncertainty = 1.0 - abs(conf - middle) / span
                score = 2.0 + uncertainty + min(waited / 4.0, 0.5)
                candidates.append((score, track, "uncertain"))
            elif area_fraction < self.SMALL_AREA and waited >= self.REFRESH_INTERVAL:
                score = 1.0 + min(waited / 10.0, 0.5)
                candidates.append((score, track, "refresh"))

        candidates.sort(key=lambda item: item[0], reverse=True)

        # Crops keep the frame's aspect ratio. A square crop sounds natural but
        # the model pads it to a square tensor, which costs well over twice as
        # much as the wide tensor a 16:9 crop produces at the same input size -
        # for no extra detail.
        aspect = frame_w / max(frame_h, 1)

        requests: List[ZoomRequest] = []
        for _, track, reason in candidates[:limit]:
            rect = plan_crop(
                track.box, frame_w, frame_h,
                pad=settings.zoom_pad,
                minimum=settings.zoom_min_crop,
                aspect=aspect,
                max_upscale=settings.zoom_max_upscale,
                target=settings.zoom_imgsz,
            )
            self._last_seen[track.id] = now
            requests.append(self._build(rect, reason, frame_w, frame_h, track.id, settings, base_imgsz))

        # The patrol is the lowest-value use of a zoom pass, so it waits for a
        # spare moment - but never for longer than PATROL_MAX_GAP, or a slow
        # machine would simply stop looking for anything far away.
        overdue = now - self._last_patrol > self.PATROL_MAX_GAP
        if (
            len(requests) < limit
            and (allow_patrol or overdue)
            and settings.sweep_enabled
            and not any(t.state == CONFIRMED and t.misses == 0 for t in tracks)
        ):
            rect = self._next_tile(settings, frame_w, frame_h)
            if rect:
                self._last_patrol = now
                requests.append(self._build(rect, "patrol", frame_w, frame_h, None, settings, base_imgsz))

        self._forget_old(now)
        return requests

    def _build(
        self,
        rect: Rect,
        reason: str,
        frame_w: int,
        frame_h: int,
        track_id: Optional[int],
        settings: RuntimeSettings,
        base_imgsz: int,
    ) -> ZoomRequest:
        crop_w = max(rect[2] - rect[0], 1)
        # How much finer this pass is than the full-frame pass, in pixels of the
        # scene per pixel of model input. Enlarging a crop past its own width
        # invents no detail, so the gain is capped at the crop's real pixels -
        # the number the UI shows is one you could verify with a ruler.
        base_density = base_imgsz / max(frame_w, 1)
        zoom_density = min(settings.zoom_imgsz, crop_w) / crop_w
        self.passes += 1
        return ZoomRequest(
            seq=next(self._seq),
            rect=rect,
            reason=reason,
            frame_w=frame_w,
            frame_h=frame_h,
            track_id=track_id,
            zoom_factor=zoom_density / base_density if base_density > 0 else 1.0,
        )

    def _next_tile(self, settings: RuntimeSettings, frame_w: int, frame_h: int) -> Optional[Rect]:
        key = (frame_w, frame_h, settings.sweep_grid, settings.sweep_overlap)
        if key != self._tile_key or not self._tiles:
            self._tiles = sweep_tiles(
                frame_w, frame_h, settings.sweep_grid, settings.sweep_overlap
            )
            self._tile_key = key
            self._sweep_index = 0
        if not self._tiles:
            return None
        rect = self._tiles[self._sweep_index % len(self._tiles)]
        self._sweep_index += 1
        return rect

    def _forget_old(self, now: float) -> None:
        stale = [tid for tid, seen in self._last_seen.items() if now - seen > 60]
        for tid in stale:
            self._last_seen.pop(tid, None)

    def note_result(self, request: ZoomRequest, found: int, new: int) -> None:
        if found:
            self.hits += 1
        if new:
            self.promotions += 1

    @property
    def sweep_progress(self) -> Tuple[int, int]:
        return (self._sweep_index % max(len(self._tiles), 1)) + 1, max(len(self._tiles), 1)

    def stats(self) -> dict:
        index, total = self.sweep_progress
        return {
            "passes": self.passes,
            "hits": self.hits,
            "promotions": self.promotions,
            "sweep": f"{index}/{total}",
        }


def map_detections(
    detections: Sequence[Detection],
    rect: Rect,
    crop_shape: Tuple[int, int],
    zoom_factor: float,
) -> List[Detection]:
    """Move boxes found in a crop back into full-frame coordinates."""
    crop_h, crop_w = crop_shape
    rect_w = max(rect[2] - rect[0], 1)
    rect_h = max(rect[3] - rect[1], 1)
    sx = rect_w / max(crop_w, 1)
    sy = rect_h / max(crop_h, 1)
    out: List[Detection] = []
    for detection in detections:
        out.append(
            Detection(
                x1=rect[0] + detection.x1 * sx,
                y1=rect[1] + detection.y1 * sy,
                x2=rect[0] + detection.x2 * sx,
                y2=rect[1] + detection.y2 * sy,
                conf=detection.conf,
                cls=detection.cls,
                origin="zoom",
                zoom_factor=zoom_factor,
            )
        )
    return out
