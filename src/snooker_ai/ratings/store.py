"""Small WAL database; per-operation connections are safe across server workers."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RatingStore:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS ai_models (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, algorithm TEXT,
                    checkpoint TEXT, update_number INTEGER, created TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS ai_reports (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, protocol_id TEXT NOT NULL,
                    a TEXT NOT NULL, b TEXT NOT NULL, payload TEXT NOT NULL,
                    imported TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS ai_reports_protocol ON ai_reports(protocol_id);
                CREATE TABLE IF NOT EXISTS pro_players (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pro_matches (
                    id TEXT PRIMARY KEY, season INTEGER NOT NULL, date TEXT NOT NULL,
                    payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pro_details (
                    match_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sources (
                    url TEXT PRIMARY KEY, checked TEXT NOT NULL, status TEXT NOT NULL,
                    payload TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=20000")
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, key, default=None):
        with self.connect() as db:
            row = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key, value):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)",
                       (key, json.dumps(value, ensure_ascii=False, allow_nan=False)))

    def source(self, url, status, **details):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO sources VALUES (?,?,?,?)",
                       (url, utc_now(), status, json.dumps(details, ensure_ascii=False)))

    def sources(self):
        with self.connect() as db:
            return [dict(row) | {"details": json.loads(row["payload"])} for row in
                    db.execute("SELECT * FROM sources ORDER BY checked DESC")]
