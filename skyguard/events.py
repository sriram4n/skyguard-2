"""The event record: one place where anything worth remembering is written.

An event goes four ways at once - the Python logger (console + file), the JSONL
file, SQLite, and every connected browser. Call sites just do::

    recorder.info("phone", "stream.start", "Capturing at 1280x720", width=1280)

``kind`` is a dotted machine-readable name ("track.new", "alert.raised") that the
UI filters on; ``message`` is the human sentence next to it.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .logs import get_logger

LEVELS = ("debug", "info", "warning", "error")
_LEVEL_RANK = {name: index for index, name in enumerate(LEVELS)}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class Event:
    seq: int
    ts: str
    monotonic: float
    level: str
    source: str
    kind: str
    message: str
    data: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "level": self.level,
            "source": self.source,
            "kind": self.kind,
            "message": self.message,
            "data": self.data,
        }


class EventBus:
    """Fan-out to websocket clients, with a replayable tail for new arrivals."""

    def __init__(self, history: int = 400) -> None:
        self._subscribers: List[asyncio.Queue] = []
        self._history: List[Event] = []
        self._history_limit = history

    def subscribe(self, maxsize: int = 256) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def publish(self, event: Event) -> None:
        self._history.append(event)
        if len(self._history) > self._history_limit:
            del self._history[: len(self._history) - self._history_limit]
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # A stalled client must never slow the detector down: drop its
                # oldest event and keep going.
                try:
                    queue.get_nowait()
                    queue.put_nowait(event)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass

    def recent(self, limit: int = 200, level: str = "debug", source: str = "") -> List[Dict[str, Any]]:
        floor = _LEVEL_RANK.get(level, 0)
        out = [
            event.as_dict()
            for event in self._history
            if _LEVEL_RANK.get(event.level, 1) >= floor
            and (not source or event.source == source)
        ]
        return out[-limit:]


class Recorder:
    """Front door for events: logs, stores and broadcasts in one call."""

    def __init__(self, bus: EventBus, jsonl=None, storage=None) -> None:
        self.bus = bus
        self.jsonl = jsonl
        self.storage = storage
        self._counter = itertools.count(1)
        self._loggers: Dict[str, Any] = {}
        self._rate: Dict[str, float] = {}

    def _logger(self, source: str):
        if source not in self._loggers:
            self._loggers[source] = get_logger(source)
        return self._loggers[source]

    def emit(
        self,
        level: str,
        source: str,
        kind: str,
        message: str,
        *,
        persist: bool = True,
        every: float = 0.0,
        **data: Any,
    ) -> Optional[Event]:
        """Record one event.

        ``every`` rate-limits repeats of the same ``source``/``kind`` to at most
        one per that many seconds - handy for per-frame warnings.
        """
        if every > 0:
            key = f"{source}:{kind}"
            now = time.monotonic()
            if now - self._rate.get(key, 0.0) < every:
                return None
            self._rate[key] = now

        event = Event(
            seq=next(self._counter),
            ts=utc_now(),
            monotonic=time.monotonic(),
            level=level if level in LEVELS else "info",
            source=source,
            kind=kind,
            message=message,
            data=data,
        )

        log = self._logger(source)
        log.log(
            {"debug": 10, "info": 20, "warning": 30, "error": 40}[event.level],
            message if not data else f"{message}  {_brief(data)}",
        )
        self.bus.publish(event)
        if self.jsonl is not None:
            self.jsonl.write(event.as_dict())
        if persist and self.storage is not None and event.level != "debug":
            self.storage.record_event(event)
        return event

    def debug(self, source: str, kind: str, message: str, **data: Any) -> Optional[Event]:
        return self.emit("debug", source, kind, message, persist=False, **data)

    def info(self, source: str, kind: str, message: str, **data: Any) -> Optional[Event]:
        return self.emit("info", source, kind, message, **data)

    def warning(self, source: str, kind: str, message: str, **data: Any) -> Optional[Event]:
        return self.emit("warning", source, kind, message, **data)

    def error(self, source: str, kind: str, message: str, **data: Any) -> Optional[Event]:
        return self.emit("error", source, kind, message, **data)


def _brief(data: Dict[str, Any], limit: int = 6) -> str:
    parts = []
    for key, value in list(data.items())[:limit]:
        if isinstance(value, float):
            value = f"{value:.3g}"
        elif isinstance(value, (list, tuple)):
            value = (
                "[" + ",".join(f"{v:g}" if isinstance(v, (int, float)) else str(v) for v in value) + "]"
                if len(value) <= 4
                else f"[{len(value)} items]"
            )
        elif isinstance(value, dict):
            value = "{...}"
        parts.append(f"{key}={value}")
    return " ".join(parts)


# A module-level recorder is convenient for code that runs before the app is
# built (model loading, for instance). ``api`` swaps in the real one.
_bus = EventBus()
recorder = Recorder(_bus)


def install(new_recorder: Recorder) -> None:
    global recorder
    recorder = new_recorder

