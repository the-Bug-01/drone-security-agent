"""Frame-by-frame index in SQLite (with FTS5 full-text search when available).

Every frame is stored with its timestamp, telemetry and description; every
detection is stored as a row linked to its frame and to the memory entity, so
queries such as "all truck events", "everything at the main gate between
00:00 and 01:00" or "frames mentioning hoodie" are single SQL statements.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime

from models import Alert, Detection, Frame

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY, ts TEXT NOT NULL, zone TEXT, description TEXT,
    lat REAL, lon REAL, altitude_m REAL, battery_pct REAL, wind_mps REAL, mission TEXT,
    summary TEXT
);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER REFERENCES frames(frame_id), ts TEXT,
    zone TEXT, obj_type TEXT, label TEXT, color TEXT, make TEXT, model TEXT, vehicle_class TEXT,
    action TEXT, attributes TEXT, count INTEGER, entity_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_det_type ON detections(obj_type, ts);
CREATE INDEX IF NOT EXISTS idx_det_entity ON detections(entity_id);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, rule_id TEXT, severity TEXT, zone TEXT,
    message TEXT, recommendation TEXT, frame_ids TEXT, entity_id TEXT
);
"""

FTS = "CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(description, content='frames', content_rowid='frame_id');"

# Synonyms so "truck" also finds pickups and F150s, "car" finds sedans, etc.
OBJECT_SYNONYMS = {
    "truck": ["truck", "pickup", "f150"], "car": ["car", "sedan", "camry"], "suv": ["suv"],
    "van": ["van"], "vehicle": None, "person": None, "people": None, "animal": None, "package": None,
}


class FrameIndex:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        try:
            self.conn.execute(FTS)
            self.has_fts = True
        except sqlite3.OperationalError:
            self.has_fts = False

    # ------------------------------------------------------------------ writes
    def add_frame(self, frame: Frame, dets: list[Detection], summary: str = "") -> None:
        t = frame.telemetry
        self.conn.execute(
            "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (frame.frame_id, frame.ts.isoformat(), t.zone, frame.description, t.lat, t.lon,
             t.altitude_m, t.battery_pct, t.wind_mps, t.mission, summary),
        )
        if self.has_fts:
            self.conn.execute("INSERT INTO frames_fts(rowid, description) VALUES (?, ?)",
                              (frame.frame_id, frame.description))
        for d in dets:
            self.conn.execute(
                "INSERT INTO detections (frame_id, ts, zone, obj_type, label, color, make, model, vehicle_class,"
                " action, attributes, count, entity_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (frame.frame_id, frame.ts.isoformat(), t.zone, d.obj_type, d.label, d.color, d.make, d.model,
                 d.vehicle_class, d.action, json.dumps(d.attributes), d.count, d.entity_id),
            )
        self.conn.commit()

    def add_alerts(self, alerts: list[Alert]) -> None:
        self.conn.executemany(
            "INSERT INTO alerts (ts, rule_id, severity, zone, message, recommendation, frame_ids, entity_id)"
            " VALUES (?,?,?,?,?,?,?,?)",
            [(a.ts.isoformat(), a.rule_id, a.severity, a.zone, a.message, a.recommendation,
              json.dumps(a.frame_ids), a.entity_id) for a in alerts],
        )
        self.conn.commit()

    # ------------------------------------------------------------------ reads
    def query_detections(self, obj: str | None = None, start: datetime | None = None, end: datetime | None = None,
                         zone: str | None = None, entity_id: str | None = None) -> list[dict]:
        """Detections filtered by object word (type or label/colour/make), time window, zone or entity."""
        sql = ("SELECT d.*, f.description FROM detections d JOIN frames f USING(frame_id) WHERE 1=1")
        args: list = []
        if obj:
            o = obj.lower().rstrip("s") if obj.lower() not in {"bus", "people"} else obj.lower()
            if o in {"people", "person"}:
                sql += " AND d.obj_type = 'person'"
            elif o in {"vehicle", "animal", "package", "person", "door"}:
                sql += " AND d.obj_type = ?"; args.append(o)
            else:
                words = OBJECT_SYNONYMS.get(o) or [o]
                ors = " OR ".join(["LOWER(d.label) LIKE ? OR LOWER(COALESCE(d.vehicle_class,'')) = ?"] * len(words))
                sql += f" AND ({ors})"
                for w in words:
                    args += [f"%{w}%", w]
        if start:
            sql += " AND d.ts >= ?"; args.append(start.isoformat())
        if end:
            sql += " AND d.ts <= ?"; args.append(end.isoformat())
        if zone:
            sql += " AND d.zone = ?"; args.append(zone)
        if entity_id:
            sql += " AND d.entity_id = ?"; args.append(entity_id)
        sql += " ORDER BY d.ts"
        return [dict(r) for r in self.conn.execute(sql, args)]

    def query_frames(self, start: datetime | None = None, end: datetime | None = None,
                     zone: str | None = None, text: str | None = None) -> list[dict]:
        args: list = []
        if text and self.has_fts:
            sql = ("SELECT f.* FROM frames f JOIN frames_fts ON frames_fts.rowid = f.frame_id "
                   "WHERE frames_fts MATCH ?")
            args.append(" OR ".join(w + "*" for w in text.replace('"', "").split()))
        elif text:
            sql = "SELECT f.* FROM frames f WHERE LOWER(f.description) LIKE ?"
            args.append(f"%{text.lower()}%")
        else:
            sql = "SELECT f.* FROM frames f WHERE 1=1"
        if start:
            sql += " AND f.ts >= ?"; args.append(start.isoformat())
        if end:
            sql += " AND f.ts <= ?"; args.append(end.isoformat())
        if zone:
            sql += " AND f.zone = ?"; args.append(zone)
        sql += " ORDER BY f.ts"
        return [dict(r) for r in self.conn.execute(sql, args)]

    def query_alerts(self, severity: str | None = None, start: datetime | None = None,
                     end: datetime | None = None) -> list[dict]:
        sql, args = "SELECT * FROM alerts WHERE 1=1", []
        if severity:
            sql += " AND severity = ?"; args.append(severity)
        if start:
            sql += " AND ts >= ?"; args.append(start.isoformat())
        if end:
            sql += " AND ts <= ?"; args.append(end.isoformat())
        return [dict(r) for r in self.conn.execute(sql + " ORDER BY ts", args)]

    def object_counts(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT obj_type, label, COUNT(*) AS sightings, COUNT(DISTINCT entity_id) AS entities, "
            "MIN(ts) AS first_seen, MAX(ts) AS last_seen FROM detections GROUP BY obj_type, label "
            "ORDER BY sightings DESC")]

    def sql(self, query: str) -> list[dict]:
        """Read-only ad-hoc SQL for the dashboard's power-user box."""
        if not query.strip().lower().startswith("select"):
            raise ValueError("Only SELECT queries are allowed.")
        return [dict(r) for r in self.conn.execute(query)]
