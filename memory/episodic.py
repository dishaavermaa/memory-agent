import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path("data/episodic.db")


def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS turns (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL,
                user_id     TEXT NOT NULL,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                timestamp   TEXT NOT NULL,
                tokens_used INTEGER DEFAULT 0
            )
        """)
        conn.commit()


def save_turn(session_id: str, user_id: str, role: str, content: str, tokens: int = 0):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO turns VALUES (NULL,?,?,?,?,?,?)",
            (session_id, user_id, role, content, datetime.utcnow().isoformat(), tokens)
        )
        conn.commit()


def get_recent_turns(session_id: str, n: int = 10) -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT role, content, timestamp FROM turns "
            "WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, n)
        ).fetchall()
    return [{"role": r, "content": c, "ts": t} for r, c, t in reversed(rows)]


def get_turn_count(session_id: str) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM turns WHERE session_id=?", (session_id,)
        ).fetchone()[0]


def get_all_sessions(user_id: str) -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT session_id, MIN(timestamp), COUNT(*) FROM turns "
            "WHERE user_id=? GROUP BY session_id ORDER BY MIN(timestamp) DESC",
            (user_id,)
        ).fetchall()
    return [{"session_id": r[0], "started": r[1], "turns": r[2]} for r in rows]
