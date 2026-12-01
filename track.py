# track.py
# Keep each drone's identity from one detection cycle to the next.
#
# Without this, every cycle's boxes stood alone, which caused three visible
# problems with small drones:
#   - boxes flashed: a small drone scores right around the 0.35 display
#     threshold, so it was in one cycle's result and out of the next;
#   - the zoom could not stay on what it found: a drone only the zoom pass can
#     see was forgotten as soon as the zoom moved on;
#   - alerts compared the frame's best score between cycles, so they could not
#     tell one drone from another, and a small drone never alerted.
#
# The fix is a deliberately small tracker - IoU matching, a velocity, no
# appearance features - costing microseconds per cycle against the 70-250 ms
# the model itself takes.
#
#   Hysteresis    a detection needs START_CONF to create a track, but once a
#                 track exists a weaker one (KEEP_CONF+) keeps it alive. This
#                 is the standard cure for threshold flicker (ByteTrack's
#                 low-score association does the same).
#   Hold          a shown track survives a miss or two (and ~0.7 s), so a
#                 dropped detection no longer blinks the box out.
#   Smoothing     box coordinates move part of the way to each new detection,
#                 which takes out the jitter between cycles.
#   Motion        each track keeps a velocity, so matching looks where the
#                 drone should be now, and the search radius grows with the
#                 time since it was last seen.
#
# Keeping weak things alive must not make weak things visible. Measured on real
# phone screens, the first version of this tracker drew more false boxes than
# no tracker at all - clouds, app icons and people kept alive by 0.15-0.35
# detections and drawn at 26-34%. So being tracked and being shown are separate:
#
#   Shown         a track is drawn only with real evidence - two detections at
#                 START_CONF+ and one at SHOW_CONF+ (wide pass or zoom), or one
#                 at INSTANT_CONF+ - and only while it has had a START_CONF+
#                 detection within SHOW_WITHIN seconds. Weak tracks still exist,
#                 so the zoom can take a closer look at them, but are not drawn.
#   Veto          when the zoom looks closely at a weakly seen track and finds
#                 nothing there, twice in a row, the track is dropped. Clouds
#                 and blurry patches do not survive a closer look; small drones
#                 do - that is what the zoom is for.

from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

from zoom import iou, same_object

START_CONF = 0.35        # what it takes to start a track (the old display threshold)
KEEP_CONF = 0.25         # what it takes to keep one going
SHOW_CONF = 0.45         # the best score a track must have reached to be drawn
INSTANT_CONF = 0.65      # one detection this sure is drawn straight away
SHOW_WITHIN = 1.2        # seconds since its last START_CONF+ detection, to stay drawn
VETO_LIMIT = 2           # close looks in a row that found nothing -> dropped
MAX_MISSES = 2           # cycles a shown track may go undetected...
HOLD_SECONDS = 0.7       # ...or this long, whichever lasts longer
MATCH_IOU = 0.2
SMOOTH = 0.6             # weight of the new detection in the smoothed box
REACH = 2.0              # fallback search radius grows this many box-sizes per second unseen
MAX_COAST = 0.5          # never extrapolate a held box further than this many seconds
HISTORY = 8              # per-cycle detection scores kept for labels and alert rules


class Track:
    __slots__ = ("id", "box", "cls", "conf", "hits", "misses", "born", "last_seen",
                 "history", "zoom_conf", "seen_now", "vel", "strong_hits", "peak",
                 "last_strong", "vetoes", "centres")

    def __init__(self, track_id: int, det: Sequence, now: float):
        self.id = track_id
        self.box = [float(v) for v in det[:4]]
        self.cls = int(det[4])
        self.conf = float(det[5])          # latest detection score
        self.hits = 1
        self.misses = 0
        self.born = now
        self.last_seen = now
        self.history: deque = deque([float(det[5])], maxlen=HISTORY)
        self.zoom_conf = 0.0               # best score the zoom pass gave it
        self.seen_now = True
        self.vel = (0.0, 0.0)              # px per second, smoothed
        self.strong_hits = 1 if self.conf >= START_CONF else 0
        self.peak = self.conf              # best score from any pass
        self.last_strong = now if self.conf >= START_CONF else float("-inf")
        self.vetoes = 0
        self.centres: deque = deque([self._centre()], maxlen=16)

    def _centre(self) -> Tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    @property
    def confirmed(self) -> bool:
        return self.hits >= 2

    def shown(self, now: float) -> bool:
        evidence = (self.strong_hits >= 2 or self.peak >= INSTANT_CONF) and self.peak >= SHOW_CONF
        return evidence and now - self.last_strong <= SHOW_WITHIN

    def moved(self) -> bool:
        """Whether it has moved at all - a pixel-fixed thing (an app icon, a
        logo) never does, while even a hovering drone drifts on screen."""
        if len(self.centres) < 4:
            return False
        xs = [c[0] for c in self.centres]
        ys = [c[1] for c in self.centres]
        size = max(self.box[2] - self.box[0], self.box[3] - self.box[1])
        return max(max(xs) - min(xs), max(ys) - min(ys)) >= max(3.0, 0.15 * size)

    def predicted(self, now: float) -> List[float]:
        """Where the box should be at ``now``, going by its velocity."""
        dt = min(max(0.0, now - self.last_seen), MAX_COAST)
        dx, dy = self.vel[0] * dt, self.vel[1] * dt
        return [self.box[0] + dx, self.box[1] + dy, self.box[2] + dx, self.box[3] + dy]

    def hit(self, det: Sequence, now: float) -> None:
        dt = now - self.last_seen
        if dt > 0:
            cx = (det[0] + det[2] - self.box[0] - self.box[2]) / 2 / dt
            cy = (det[1] + det[3] - self.box[1] - self.box[3]) / 2 / dt
            k = 0.5 if self.hits >= 2 else 1.0
            self.vel = (k * cx + (1 - k) * self.vel[0], k * cy + (1 - k) * self.vel[1])
        base = self.predicted(now)
        self.box = [SMOOTH * float(n) + (1 - SMOOTH) * o for n, o in zip(det[:4], base)]
        self.conf = float(det[5])
        self.peak = max(self.peak, self.conf)
        if self.conf >= START_CONF:
            self.strong_hits += 1
            self.last_strong = now
        self.hits += 1
        self.misses = 0
        self.last_seen = now
        self.history.append(self.conf)
        self.centres.append(self._centre())
        self.seen_now = True

    def miss(self) -> None:
        self.misses += 1
        self.history.append(0.0)
        self.seen_now = False

    def zoomed(self, conf: float) -> None:
        self.zoom_conf = max(self.zoom_conf, conf)
        self.peak = max(self.peak, conf)


def _centre_close(track_box: Sequence[float], det: Sequence[float], unseen: float) -> bool:
    """Fallback match for small, fast boxes whose IoU drops to zero between
    cycles: centres within reach of each other - one box-size, growing by
    REACH box-sizes per second unseen - and similar sizes, so a large drone
    that missed a cycle cannot grab a small one beside it."""
    tw, th = track_box[2] - track_box[0], track_box[3] - track_box[1]
    dw, dh = det[2] - det[0], det[3] - det[1]
    ratio = (dw * dh) / max(tw * th, 1.0)
    if not 0.25 <= ratio <= 4.0:
        return False
    size = max(tw, th) * (1.0 + REACH * max(0.0, unseen))
    dx = (track_box[0] + track_box[2] - det[0] - det[2]) / 2
    dy = (track_box[1] + track_box[3] - det[1] - det[3]) / 2
    return dx * dx + dy * dy <= size * size


def _inside(box: Sequence[float], rect: Sequence[float]) -> bool:
    return rect[0] <= box[0] and rect[1] <= box[1] and box[2] <= rect[2] and box[3] <= rect[3]


class Tracker:
    def __init__(self) -> None:
        self.tracks: List[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks = []

    def update(self, dets: Sequence[Sequence], now: float,
               zoom_boxes: Sequence[Sequence] = (), zoom_rect: Optional[Sequence] = None,
               zoom_checks: bool = False) -> None:
        """Fold one cycle's detections into the tracks.

        ``zoom_rect`` is where the zoom pass looked this cycle and ``zoom_boxes``
        what it found there. ``zoom_checks`` says whether that look was a close
        check of something already seen (follow / weak) - only then does finding
        nothing count against a track.
        """
        dets = [d for d in dets if d[5] >= KEEP_CONF]
        pairs = []
        guess = [t.predicted(now) for t in self.tracks]
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(dets):
                score = iou(guess[ti], d)
                if score >= MATCH_IOU:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)
        matched: Dict[int, int] = {}          # track index -> detection index
        used_d = set()
        for _, ti, di in pairs:
            if ti not in matched and di not in used_d:
                matched[ti] = di
                used_d.add(di)
        # second chance for small, fast targets
        for ti, t in enumerate(self.tracks):
            if ti in matched:
                continue
            for di, d in enumerate(dets):
                if di not in used_d and _centre_close(guess[ti], d, now - t.last_seen):
                    matched[ti] = di
                    used_d.add(di)
                    break

        for ti, t in enumerate(self.tracks):
            di = matched.get(ti)
            looked = zoom_checks and zoom_rect is not None and _inside(guess[ti], zoom_rect)
            if di is None:
                t.miss()
                if looked:
                    t.vetoes += 1        # looked closely, nothing there
                continue
            det = dets[di]
            t.hit(det, now)
            confirmed_by_zoom = False
            for z in zoom_boxes:
                if same_object(z, det, 0.3):
                    t.zoomed(float(z[5]))
                    confirmed_by_zoom = True
            if confirmed_by_zoom or det[5] >= START_CONF:
                t.vetoes = 0
            elif looked:
                t.vetoes += 1            # only a weak wide-pass trace, and the close look disagrees

        # A low-score detection may extend a track but never start one, and a
        # second box on a drone that already has a track is not a new drone.
        for di, d in enumerate(dets):
            if di in used_d or d[5] < START_CONF:
                continue
            if any(same_object(t.box, d, 0.3) for t in self.tracks):
                continue
            t = Track(self._next_id, d, now)
            self._next_id += 1
            for z in zoom_boxes:
                if same_object(z, d, 0.3):
                    t.zoomed(float(z[5]))
            self.tracks.append(t)

        self.tracks = [t for t in self.tracks if self._alive(t, now)]
        self._fold_duplicates()

    def _fold_duplicates(self) -> None:
        """Two tracks that have ended up on one drone become one - the older
        id survives, so the box on screen keeps its identity."""
        keep: List[Track] = []
        for t in sorted(self.tracks, key=lambda t: t.born):
            twin = next((k for k in keep if same_object(k.box, t.box, 0.3)), None)
            if twin is None:
                keep.append(t)
                continue
            if t.seen_now and not twin.seen_now:
                twin.box, twin.conf, twin.misses, twin.seen_now = t.box, t.conf, 0, True
                twin.last_seen = t.last_seen
            twin.hits = max(twin.hits, t.hits)
            twin.strong_hits = max(twin.strong_hits, t.strong_hits)
            twin.peak = max(twin.peak, t.peak)
            twin.last_strong = max(twin.last_strong, t.last_strong)
            twin.zoom_conf = max(twin.zoom_conf, t.zoom_conf)
            twin.vetoes = min(twin.vetoes, t.vetoes)
        self.tracks = keep

    @staticmethod
    def _alive(t: Track, now: float) -> bool:
        if t.vetoes >= VETO_LIMIT:
            return False                 # a closer look keeps finding nothing
        if t.misses == 0:
            return True
        if not t.confirmed:
            return False                 # a one-off is not held: no lingering false positives
        return t.misses <= MAX_MISSES or now - t.last_seen <= HOLD_SECONDS

    def visible(self, now: float) -> List[list]:
        """[x1, y1, x2, y2, cls, conf, track_id, held] for every track worth
        drawing (see ``Track.shown``). ``held`` is 1 while a shown track is
        being carried over a missed detection; it is drawn where the drone
        should be by now (at most MAX_COAST seconds ahead). ``conf`` is its
        best recent score - an honest label, never a smoothed-down 26%."""
        out = []
        for t in self.tracks:
            if not t.shown(now):
                continue
            box = t.predicted(now) if t.misses else t.box
            out.append([int(round(box[0])), int(round(box[1])),
                        int(round(box[2])), int(round(box[3])),
                        t.cls, round(max(t.history), 3), t.id, 1 if t.misses else 0])
        return out

    def alerting(self, now: float, alert_conf: float, alert_frames: int, sustain_hits: int,
                 sustain_zoom_conf: float) -> Optional[Tuple[Track, str]]:
        """``(track, rule)`` for the track that should raise an alert now, if any.

        Two ways to qualify, both per drone rather than per frame, and only for
        a track that is being shown:
          strong     ``alert_frames`` of its last 3 detections at ``alert_conf``+
                     - the original rule, now tolerant of one missed cycle;
          sustained  seen in ``sustain_hits`` of its last 8 cycles, a zoomed,
                     closer look scored it ``sustain_zoom_conf``+, AND it has
                     moved. This lets a small drone that never reaches
                     ``alert_conf`` alert, without letting a fixed feature of
                     the picture (an app icon scored 0.55 in every cycle) do so.
        """
        best = None
        for t in self.tracks:
            if not t.seen_now or not t.shown(now):
                continue
            recent = list(t.history)[-3:]
            strong = sum(1 for c in recent if c >= alert_conf) >= alert_frames
            sustained = (sum(1 for c in t.history if c > 0) >= sustain_hits
                         and t.zoom_conf >= sustain_zoom_conf and t.moved())
            if (strong or sustained) and (best is None or t.conf > best[0].conf):
                best = (t, "strong" if strong else "sustained")
        return best
