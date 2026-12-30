import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from config import DATABASE_FILE, STORAGE_DIR

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def connect():
    connection = sqlite3.connect(DATABASE_FILE)
    connection.row_factory = sqlite3.Row
    return connection

def create_table():
    os.makedirs(STORAGE_DIR, exist_ok=True)
    with closing(connect()) as db, db:
        # model_decision: from the score only. decision: after the light check. human_decision: from the review
        db.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                file_name TEXT NOT NULL,
                image_hash TEXT NOT NULL,
                product TEXT NOT NULL,
                model_version TEXT NOT NULL,
                score REAL NOT NULL,
                refer_low REAL NOT NULL,
                refer_high REAL NOT NULL,
                light REAL NOT NULL,
                model_decision TEXT NOT NULL,
                decision TEXT NOT NULL,
                light_problem TEXT,
                area_marked INTEGER NOT NULL,
                processing_ms REAL NOT NULL,
                human_decision TEXT,
                reviewer TEXT,
                comment TEXT,
                reviewed_at TEXT
            )
        """)

def save_inspection(row):
    columns = ", ".join(row)
    values = ", ".join(f":{name}" for name in row)
    with closing(connect()) as db, db:
        db.execute(f"INSERT INTO inspections ({columns}) VALUES ({values})", row)

def get_inspection(inspection_id):
    with closing(connect()) as db:
        row = db.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
    return dict(row) if row else None

def list_inspections(limit):
    with closing(connect()) as db:
        rows = db.execute("SELECT * FROM inspections ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]

def save_review(inspection_id, human_decision, reviewer, comment):
    # A review is saved only once, so the history cannot be changed later
    with closing(connect()) as db, db:
        cursor = db.execute("""
            UPDATE inspections
            SET human_decision = ?, reviewer = ?, comment = ?, reviewed_at = ?
            WHERE id = ? AND human_decision IS NULL
        """, (human_decision, reviewer, comment, now(), inspection_id))
        return cursor.rowcount == 1
