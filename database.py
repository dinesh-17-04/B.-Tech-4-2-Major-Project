"""
SQLite database setup and helpers for user authentication.
"""
import sqlite3
import os
import secrets
from contextlib import contextmanager
from werkzeug.security import generate_password_hash, check_password_hash

DATABASE_PATH = os.path.join(os.path.dirname(__file__), "caption_app.db")


def get_connection():
    """Return a connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def get_db():
    """Context manager for database connections."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create users and sessions tables if they do not exist."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)")


def create_user(email: str, password: str) -> dict | None:
    """
    Create a new user. Returns user dict with id, email, created_at or None if email exists.
    """
    with get_db() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash) VALUES (?, ?)",
                (email.strip().lower(), generate_password_hash(password)),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, email, created_at FROM users WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row) if row else None
        except sqlite3.IntegrityError:
            return None


def get_user_by_email(email: str) -> sqlite3.Row | None:
    """Get user row by email."""
    with get_db() as conn:
        return conn.execute(
            "SELECT id, email, password_hash, created_at FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()


def verify_user(email: str, password: str) -> dict | None:
    """
    Verify credentials. Returns user dict (id, email, created_at) or None.
    """
    row = get_user_by_email(email)
    if not row or not check_password_hash(row["password_hash"], password):
        return None
    return {"id": row["id"], "email": row["email"], "created_at": row["created_at"]}


def create_session(user_id: int) -> str:
    """Create a session for user_id; returns token."""
    token = secrets.token_urlsafe(32)
    with get_db() as conn:
        conn.execute(
            "INSERT INTO sessions (token, user_id) VALUES (?, ?)",
            (token, user_id),
        )
    return token


def get_user_by_token(token: str) -> dict | None:
    """Get user dict (id, email, created_at) for a valid token, or None."""
    if not token or not token.strip():
        return None
    with get_db() as conn:
        row = conn.execute(
            "SELECT u.id, u.email, u.created_at FROM users u JOIN sessions s ON u.id = s.user_id WHERE s.token = ?",
            (token.strip(),),
        ).fetchone()
    return dict(row) if row else None


def delete_session(token: str) -> None:
    """Remove session by token (logout)."""
    with get_db() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token.strip(),))
