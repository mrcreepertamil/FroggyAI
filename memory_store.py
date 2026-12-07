import sqlite3
from pathlib import Path

from flask import current_app, g

DATABASE_DIR = Path(__file__).resolve().parent / "instance"
DATABASE_PATH = DATABASE_DIR / "froggyai.db"


def get_db():
    if "db" not in g:
        DATABASE_DIR.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(DATABASE_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


def close_db(_error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_app(app):
    app.teardown_appcontext(close_db)
    with app.app_context():
        db = get_db()
        db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.commit()


def list_memories():
    rows = get_db().execute(
        "SELECT id, content, created_at FROM memories ORDER BY id DESC LIMIT 200"
    ).fetchall()
    return [dict(row) for row in rows]


def add_memory(content):
    db = get_db()
    cursor = db.execute("INSERT INTO memories (content) VALUES (?)", (content,))
    db.commit()
    row = db.execute(
        "SELECT id, content, created_at FROM memories WHERE id = ?", (cursor.lastrowid,)
    ).fetchone()
    return dict(row)


def delete_memory(memory_id):
    db = get_db()
    cursor = db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    db.commit()
    return cursor.rowcount > 0


def memory_context():
    rows = get_db().execute(
        "SELECT content FROM memories ORDER BY id DESC LIMIT 50"
    ).fetchall()
    if not rows:
        return "No saved memories."
    return "\n".join(f"- {row['content']}" for row in rows)
