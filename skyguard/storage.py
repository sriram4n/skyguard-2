"""SQLite persistence for events, alerts and snapshot images.

Writes go through a single background thread so nothing on the detection path
ever blocks on disk. Reads are small and run in a worker thread via
``asyncio.to_thread``.

The old single-table ``alerts`` schema is migrated on first start: the rows are
copied into the new table and the original is kept as ``alerts_v1``.
"""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .logs import get_logger

log = get_logger("storage")

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT    NOT NULL,
    level   TEXT    NOT NULL,
    source  TEXT    NOT NULL,
    kind    TEXT    NOT NULL,
    message TEXT    NOT NULL,
    data    TEXT
);
CREATE INDEX IF NOT EXISTS events_ts    ON events (ts DESC);
CREATE INDEX IF NOT EXISTS events_kind  ON events (kind);
CREATE TABLE IF NOT EXISTS alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT    NOT NULL,
    source     TEXT    NOT NULL DEFAULT 'unknown',
    track_id   INTEGER,
    max_conf   REAL,
    num_boxes  INTEGER,
    boxes_json TEXT,
    frame_w    INTEGER,
    frame_h    INTEGER,
    duration   REAL,
    zoomed     INTEGER DEFAULT 0,
    snapshot   TEXT
);
CREATE INDEX IF NOT EXISTS alerts_ts ON alerts (ts DESC);
"""


def _csv_value(value: Any) -> Any:
    """Blank for missing, 1/0 for flags - not Python's None and True."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    return value


class Storage:
    def __init__(self, db_path: Path, snapshot_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._queue: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=2000)
        self._lock = threading.Lock()
        self._conn = self._connect()
        self._migrate()
        self._writer = threading.Thread(target=self._drain, name="skyguard-db", daemon=True)
        self._writer.start()

    # -- connection ------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _migrate(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            legacy = self._legacy_alerts(cur)
            if legacy:
                log.info("migrating the old alerts table to the new schema")
                cur.execute("ALTER TABLE alerts RENAME TO alerts_v1")
            cur.executescript(SCHEMA)
            if legacy:
                cur.execute(
                    "INSERT INTO alerts (ts, source, max_conf, num_boxes, boxes_json) "
                    "SELECT ts, 'legacy', max_conf, num_boxes, boxes_json FROM alerts_v1"
                )
                log.info("carried over %d historical alerts", cur.rowcount)
            cur.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),),
            )
            self._conn.commit()

    @staticmethod
    def _legacy_alerts(cur: sqlite3.Cursor) -> bool:
        row = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='alerts'"
        ).fetchone()
        if not row:
            return False
        columns = {r[1] for r in cur.execute("PRAGMA table_info(alerts)")}
        return "source" not in columns

    # -- background writer ----------------------------------------------
    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            sql, params = item
            try:
                with self._lock:
                    self._conn.execute(sql, params)
                    self._conn.commit()
            except sqlite3.Error as exc:
                log.warning("database write failed: %s", exc)

    def _submit(self, sql: str, params: tuple) -> None:
        try:
            self._queue.put_nowait((sql, params))
        except queue.Full:
            log.warning("database queue is full, dropping a row")

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._writer.join(timeout=2.0)
        with self._lock:
            try:
                self._conn.commit()
                self._conn.close()
            except sqlite3.Error:
                pass

    # -- writes ----------------------------------------------------------
    def record_event(self, event) -> None:
        self._submit(
            "INSERT INTO events (ts, level, source, kind, message, data) VALUES (?,?,?,?,?,?)",
            (
                event.ts,
                event.level,
                event.source,
                event.kind,
                event.message,
                json.dumps(event.data, default=str) if event.data else None,
            ),
        )

    def record_alert(self, alert: Dict[str, Any]) -> None:
        self._submit(
            "INSERT INTO alerts (ts, source, track_id, max_conf, num_boxes, boxes_json,"
            " frame_w, frame_h, duration, zoomed, snapshot) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                alert.get("timestamp"),
                alert.get("source", "unknown"),
                alert.get("track_id"),
                float(alert.get("max_conf") or 0.0),
                int(alert.get("num_boxes") or 0),
                json.dumps(alert.get("boxes", [])),
                int(alert.get("frame_w") or 0),
                int(alert.get("frame_h") or 0),
                float(alert.get("duration") or 0.0),
                1 if alert.get("zoomed") else 0,
                alert.get("snapshot"),
            ),
        )

    def save_snapshot(self, jpeg: bytes, prefix: str = "alert") -> Optional[str]:
        """Write an alert still to disk; returns a path relative to the snapshot dir."""
        if not jpeg:
            return None
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        folder = self.snapshot_dir / day
        try:
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{prefix}-{time.strftime('%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.jpg"
            (folder / name).write_bytes(jpeg)
            return f"{day}/{name}"
        except OSError as exc:
            log.warning("could not save snapshot: %s", exc)
            return None

    def snapshot_path(self, relative: str) -> Optional[Path]:
        """Resolve a stored snapshot name, refusing anything outside the folder."""
        try:
            candidate = (self.snapshot_dir / relative).resolve()
            candidate.relative_to(self.snapshot_dir.resolve())
        except (ValueError, OSError):
            return None
        return candidate if candidate.is_file() else None

    # -- reads -----------------------------------------------------------
    def _query(self, sql: str, params: tuple = ()) -> List[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params))

    def recent_alerts(self, limit: int = 50, source: str = "") -> List[Dict[str, Any]]:
        sql = "SELECT * FROM alerts"
        params: tuple = ()
        if source:
            sql += " WHERE source = ?"
            params = (source,)
        sql += " ORDER BY id DESC LIMIT ?"
        params += (int(limit),)
        out = []
        for row in self._query(sql, params):
            item = dict(row)
            item["boxes"] = json.loads(item.pop("boxes_json") or "[]")
            item["timestamp"] = item["ts"]
            item["zoomed"] = bool(item["zoomed"])
            out.append(item)
        return out

    def recent_events(
        self, limit: int = 200, level: str = "", kind: str = "", source: str = ""
    ) -> List[Dict[str, Any]]:
        clauses, params = [], []
        if level:
            ranks = {"debug": 0, "info": 1, "warning": 2, "error": 3}
            wanted = [name for name, rank in ranks.items() if rank >= ranks.get(level, 0)]
            clauses.append(f"level IN ({','.join('?' * len(wanted))})")
            params.extend(wanted)
        if kind:
            clauses.append("kind LIKE ?")
            params.append(f"{kind}%")
        if source:
            clauses.append("source = ?")
            params.append(source)
        sql = "SELECT * FROM events"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        out = []
        for row in self._query(sql, tuple(params)):
            item = dict(row)
            item["data"] = json.loads(item["data"]) if item.get("data") else {}
            out.append(item)
        out.reverse()
        return out

    def stats(self) -> Dict[str, Any]:
        def count(table: str, since: Optional[str] = None) -> int:
            if since:
                row = self._query(f"SELECT COUNT(*) c FROM {table} WHERE ts >= ?", (since,))
            else:
                row = self._query(f"SELECT COUNT(*) c FROM {table}")
            return int(row[0]["c"]) if row else 0

        day_ago = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        return {
            "alerts_total": count("alerts"),
            "alerts_24h": count("alerts", day_ago),
            "events_total": count("events"),
            "db_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }

    def prune(self, days: int) -> int:
        """Delete history older than ``days``. 0 keeps everything."""
        if days <= 0:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        removed = 0
        with self._lock:
            for table in ("events", "alerts"):
                cur = self._conn.execute(f"DELETE FROM {table} WHERE ts < ?", (cutoff,))
                removed += cur.rowcount or 0
            self._conn.commit()
        for folder in sorted(self.snapshot_dir.glob("20*")):
            if folder.is_dir() and folder.name < cutoff[:10]:
                for item in folder.glob("*.jpg"):
                    item.unlink(missing_ok=True)
                try:
                    folder.rmdir()
                except OSError:
                    pass
        if removed:
            log.info("pruned %d records older than %d days", removed, days)
        return removed

    def export_alerts_csv(self, limit: int = 5000) -> str:
        """Alerts as CSV, oldest first, in a form a spreadsheet will accept."""
        import csv
        import io

        columns = ("id", "timestamp", "source", "track_id", "max_conf",
                   "num_boxes", "duration", "zoomed", "snapshot")
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(columns)
        for row in reversed(self.recent_alerts(limit=limit)):
            writer.writerow([_csv_value(row.get(key)) for key in columns])
        return buffer.getvalue()
