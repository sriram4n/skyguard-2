"""Turning per-frame boxes into targets that persist.

Running the detector at 4-6 frames a second gives you a flickering box. A small
IoU tracker fixes three things at once:

* it survives a frame or two where the detector misses a real drone;
* it carries a velocity, so the browser can draw smooth motion between
  detections instead of teleporting the box;
* it gives alerts something stable to key off - "target 7 has been above the
  threshold for four frames" rather than "some box was confident once".

Zoomed detections feed the same tracks through :meth:`Tracker.reinforce`, so a
second look updates the target it belongs to instead of creating a duplicate.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .geometry import Box, Detection, centre, iou

TENTATIVE, CONFIRMED, LOST = "tentative", "confirmed", "lost"


@dataclass
class Track:
    id: int
    box: Box
    conf: float
    cls: int = 0
    hits: int = 1
    misses: int = 0
    state: str = TENTATIVE
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    peak_conf: float = 0.0
    conf_ema: float = 0.0
    velocity: Tuple[float, float] = (0.0, 0.0)
    zoom_hits: int = 0
    zoom_misses: int = 0
    zoom_conf: float = 0.0
    origin: str = "base"
    alerted_at: float = 0.0
    alert_count: int = 0
    inspections: int = 0        # how many times the zoom looked at this target

    @property
    def age(self) -> float:
        return time.time() - self.created

    @property
    def visible(self) -> bool:
        return self.state != LOST or self.misses <= 2

    def as_dict(self, frame_w: int, frame_h: int) -> dict:
        x1, y1, x2, y2 = self.box
        return {
            "id": self.id,
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "norm": [
                round(x1 / max(frame_w, 1), 5), round(y1 / max(frame_h, 1), 5),
                round(x2 / max(frame_w, 1), 5), round(y2 / max(frame_h, 1), 5),
            ],
            "conf": round(self.conf, 3),
            "smooth_conf": round(self.conf_ema, 3),
            "peak": round(self.peak_conf, 3),
            "cls": self.cls,
            "state": self.state,
            "hits": self.hits,
            "misses": self.misses,
            "age": round(self.age, 1),
            "vel": [round(self.velocity[0], 1), round(self.velocity[1], 1)],
            "zoomed": self.zoom_hits > 0,
            "zoom_conf": round(self.zoom_conf, 3),
            "inspections": self.inspections,
            "alerted": self.alert_count > 0,
        }


class Tracker:
    def __init__(self) -> None:
        self._ids = itertools.count(1)
        self.tracks: Dict[int, Track] = {}
        self.last_update = time.time()

    # -- main path -------------------------------------------------------
    def update(
        self,
        detections: Sequence[Detection],
        *,
        iou_threshold: float = 0.25,
        max_misses: int = 8,
        min_hits: int = 2,
        smoothing: float = 0.55,
        now: Optional[float] = None,
    ) -> Tuple[List[Track], List[Track]]:
        """Match this frame's detections to the running targets.

        Returns ``(new_tracks, dropped_tracks)``.
        """
        now = now or time.time()
        dt = max(now - self.last_update, 1e-3)
        self.last_update = now

        matches, unmatched_dets, unmatched_tracks = self._match(detections, iou_threshold, dt)

        for track, detection in matches:
            self._apply(track, detection, dt, smoothing, matched=True)
            track.hits += 1
            track.misses = 0
            track.updated = now
            if track.hits >= min_hits:
                track.state = CONFIRMED

        dropped: List[Track] = []
        for track in unmatched_tracks:
            track.misses += 1
            # Coast along the last known velocity so a brief miss does not
            # freeze the box in place.
            vx, vy = track.velocity
            if abs(vx) + abs(vy) > 0.5:
                x1, y1, x2, y2 = track.box
                track.box = (x1 + vx * dt, y1 + vy * dt, x2 + vx * dt, y2 + vy * dt)
            track.conf_ema *= 0.8
            if track.misses > max_misses:
                dropped.append(track)
            elif track.state == CONFIRMED and track.misses > max(2, max_misses // 3):
                track.state = LOST

        for track in dropped:
            self.tracks.pop(track.id, None)

        created: List[Track] = []
        for detection in unmatched_dets:
            track = Track(
                id=next(self._ids),
                box=detection.box,
                conf=detection.conf,
                cls=detection.cls,
                peak_conf=detection.conf,
                conf_ema=detection.conf,
                origin=detection.origin,
            )
            if detection.origin != "base":
                track.zoom_hits = 1
                track.zoom_conf = detection.conf
            if min_hits <= 1:
                track.state = CONFIRMED
            self.tracks[track.id] = track
            created.append(track)

        return created, dropped

    def reinforce(
        self,
        detections: Iterable[Detection],
        *,
        iou_threshold: float = 0.2,
        smoothing: float = 0.4,
        min_hits: int = 2,
    ) -> Tuple[List[Track], List[Track]]:
        """Fold in the result of a zoomed second look.

        A zoom pass is evidence, not a frame: it never counts as a miss for the
        targets it did not cover, and its confidence is trusted over the
        low-resolution one because it saw more pixels.
        """
        updated: List[Track] = []
        created: List[Track] = []
        now = time.time()
        for detection in detections:
            best, best_iou = None, 0.0
            for track in self.tracks.values():
                score = iou(detection.box, track.box)
                if score > best_iou:
                    best, best_iou = track, score
            if best is not None and best_iou >= iou_threshold:
                self._apply(best, detection, 0.0, smoothing, matched=True)
                best.zoom_hits += 1
                best.zoom_conf = max(best.zoom_conf, detection.conf)
                best.updated = now
                if best.hits < min_hits:
                    best.hits += 1
                    if best.hits >= min_hits:
                        best.state = CONFIRMED
                if best.state == LOST:
                    best.state = CONFIRMED
                    best.misses = 0
                updated.append(best)
            else:
                track = Track(
                    id=next(self._ids),
                    box=detection.box,
                    conf=detection.conf,
                    cls=detection.cls,
                    peak_conf=detection.conf,
                    conf_ema=detection.conf,
                    origin=detection.origin,
                    zoom_hits=1,
                    zoom_conf=detection.conf,
                )
                self.tracks[track.id] = track
                created.append(track)
        return updated, created

    def note_inspection(self, track_id: int, found: bool) -> bool:
        """Record the outcome of a zoom pass aimed at one target.

        A close look that finds nothing where a target should be is strong
        evidence, not a neutral result: it is how a false positive gets retired
        quickly instead of coasting for the full miss budget. Returns True when
        the target was dropped.
        """
        track = self.tracks.get(track_id)
        if not track:
            return False
        track.inspections += 1
        if found:
            track.zoom_misses = 0
            return False
        track.zoom_misses += 1
        track.conf_ema *= 0.6
        # Two empty close looks is enough for something never seen properly;
        # a target the full-frame pass has confirmed gets more benefit of the doubt.
        limit = 3 if track.state == CONFIRMED else 2
        if track.zoom_misses >= limit and track.hits <= max(track.zoom_misses, 2):
            self.tracks.pop(track.id, None)
            return True
        return False

    # -- helpers ---------------------------------------------------------
    def _match(self, detections: Sequence[Detection], threshold: float, dt: float):
        """Greedy best-first matching. With a handful of targets in frame this
        is as good as the Hungarian algorithm and far cheaper."""
        pairs = []
        for det_index, detection in enumerate(detections):
            for track in self.tracks.values():
                predicted = self._predicted_box(track, dt)
                score = iou(detection.box, predicted)
                if score >= threshold:
                    pairs.append((score, det_index, track.id))
        pairs.sort(reverse=True)

        used_dets, used_tracks = set(), set()
        matches: List[Tuple[Track, Detection]] = []
        for _, det_index, track_id in pairs:
            if det_index in used_dets or track_id in used_tracks:
                continue
            used_dets.add(det_index)
            used_tracks.add(track_id)
            matches.append((self.tracks[track_id], detections[det_index]))

        unmatched_dets = [d for i, d in enumerate(detections) if i not in used_dets]
        unmatched_tracks = [t for tid, t in self.tracks.items() if tid not in used_tracks]
        return matches, unmatched_dets, unmatched_tracks

    @staticmethod
    def _predicted_box(track: Track, dt: float) -> Box:
        vx, vy = track.velocity
        x1, y1, x2, y2 = track.box
        return (x1 + vx * dt, y1 + vy * dt, x2 + vx * dt, y2 + vy * dt)

    @staticmethod
    def _apply(track: Track, detection: Detection, dt: float, smoothing: float, matched: bool) -> None:
        old_cx, old_cy = centre(track.box)
        if dt > 0:
            vx, vy = track.velocity
            predicted = (
                track.box[0] + vx * dt, track.box[1] + vy * dt,
                track.box[2] + vx * dt, track.box[3] + vy * dt,
            )
        else:
            predicted = track.box

        alpha = min(max(smoothing, 0.0), 0.95)
        track.box = tuple(
            alpha * predicted[i] + (1 - alpha) * detection.box[i] for i in range(4)
        )  # type: ignore[assignment]

        if dt > 0:
            new_cx, new_cy = centre(track.box)
            measured = ((new_cx - old_cx) / dt, (new_cy - old_cy) / dt)
            track.velocity = (
                0.6 * track.velocity[0] + 0.4 * measured[0],
                0.6 * track.velocity[1] + 0.4 * measured[1],
            )

        track.conf = detection.conf
        track.conf_ema = 0.6 * track.conf_ema + 0.4 * detection.conf
        track.peak_conf = max(track.peak_conf, detection.conf)
        track.cls = detection.cls

    # -- views -----------------------------------------------------------
    def active(self) -> List[Track]:
        return [t for t in self.tracks.values() if t.visible]

    def confirmed(self) -> List[Track]:
        return [t for t in self.tracks.values() if t.state == CONFIRMED]

    def reset(self) -> None:
        self.tracks.clear()

    def __len__(self) -> int:
        return len(self.tracks)
