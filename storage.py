"""SQLite persistence for users, sessions, user-scoped reports, and TTL tool caching."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from auth import generate_session_token, hash_password, verify_password
from config import DEFAULT_DB_PATH
from models import ResearchReport

SESSION_TTL_SECONDS = 7 * 24 * 3600


class ResearchRepository:
    """Thread-safe SQLite repository for users, sessions, reports, and API cache."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT DEFAULT 'Analyst',
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    user_id TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    query TEXT NOT NULL,
                    location TEXT DEFAULT '',
                    industry TEXT DEFAULT '',
                    depth TEXT DEFAULT 'Standard',
                    model TEXT DEFAULT 'gpt-4o',
                    starred INTEGER DEFAULT 0,
                    report_json TEXT NOT NULL
                )
                """
            )
            # Safe migration for existing databases created prior to multi-user support
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(reports)").fetchall()
            }
            if "user_id" not in cols:
                conn.execute("ALTER TABLE reports ADD COLUMN user_id TEXT DEFAULT ''")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tool_cache (
                    cache_key TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    # ---- User & Session Operations ----

    def create_user(
        self, email: str, password: str, full_name: str, role: str = "Market Analyst"
    ) -> Dict[str, Any]:
        """Register a new user account and return safe user profile."""
        normalized_email = email.strip().lower()
        user_id = str(uuid.uuid4())[:12]
        created_at = datetime.now(timezone.utc).isoformat()
        pw_hash = hash_password(password)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?", (normalized_email,)
            ).fetchone()
            if existing:
                raise ValueError("An account with this email already exists.")
            conn.execute(
                """
                INSERT INTO users (id, email, full_name, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, normalized_email, full_name.strip(), role.strip(), pw_hash, created_at),
            )
            conn.commit()

        return {
            "id": user_id,
            "email": normalized_email,
            "full_name": full_name.strip(),
            "role": role.strip(),
            "created_at": created_at,
        }

    def authenticate_user(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        """Validate credentials and return user dict, or None on mismatch."""
        normalized_email = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, full_name, role, password_hash, created_at FROM users WHERE email = ?",
                (normalized_email,),
            ).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        return {
            "id": row["id"],
            "email": row["email"],
            "full_name": row["full_name"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def get_or_create_demo_user(self) -> Dict[str, Any]:
        """Return or create the built-in Demo Analyst account."""
        demo_email = "demo@marketresearch.ai"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, full_name, role, created_at FROM users WHERE email = ?",
                (demo_email,),
            ).fetchone()
        if row:
            return dict(row)
        return self.create_user(
            email=demo_email,
            password=uuid.uuid4().hex,
            full_name="Demo Analyst",
            role="Strategy & Research Lead",
        )

    def create_session(self, user_id: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
        """Create and persist a new session token for user_id."""
        token = generate_session_token()
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, user_id, now, now + ttl_seconds),
            )
            conn.commit()
        return token

    def get_user_by_session(self, token: str) -> Optional[Dict[str, Any]]:
        """Look up active user for a session token."""
        if not token:
            return None
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.email, u.full_name, u.role, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] < now:
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                conn.commit()
                return None
        return {
            "id": row["id"],
            "email": row["email"],
            "full_name": row["full_name"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def delete_session(self, token: str) -> None:
        """Invalidate a session token."""
        if not token:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()

    # ---- Report History Operations ----

    def save_report(self, report: ResearchReport, user_id: str = "") -> str:
        """Insert or update a research report scoped to user_id."""
        title = report.structured.report_title or report.config.query[:80]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reports (
                    id, user_id, created_at, title, query, location, industry, depth, model, starred, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    starred = excluded.starred,
                    report_json = excluded.report_json
                """,
                (
                    report.id,
                    user_id,
                    report.created_at,
                    title,
                    report.config.query,
                    report.config.location,
                    report.config.industry,
                    report.config.depth,
                    report.config.model,
                    1 if report.starred else 0,
                    report.model_dump_json(),
                ),
            )
            conn.commit()
        return report.id

    def list_reports(
        self, search: str = "", limit: int = 50, user_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Return lightweight metadata rows for saved reports."""
        sql = (
            "SELECT id, user_id, created_at, title, query, location, industry, depth, model, starred "
            "FROM reports"
        )
        clauses: List[str] = []
        params: List[Any] = []

        if user_id is not None:
            clauses.append("(user_id = ? OR user_id = '')")
            params.append(user_id)

        if search.strip():
            like = f"%{search.strip()}%"
            clauses.append("(title LIKE ? OR query LIKE ? OR industry LIKE ? OR location LIKE ?)")
            params.extend([like, like, like, like])

        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY starred DESC, created_at DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def get_report(
        self, report_id: str, user_id: Optional[str] = None
    ) -> Optional[ResearchReport]:
        """Load a full ResearchReport by ID (optionally enforcing ownership)."""
        sql = "SELECT report_json FROM reports WHERE id = ?"
        params: List[Any] = [report_id]
        if user_id is not None:
            sql += " AND (user_id = ? OR user_id = '')"
            params.append(user_id)

        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        if not row:
            return None
        return ResearchReport.model_validate_json(row["report_json"])

    def delete_report(self, report_id: str, user_id: Optional[str] = None) -> bool:
        """Delete a saved report by ID."""
        sql = "DELETE FROM reports WHERE id = ?"
        params: List[Any] = [report_id]
        if user_id is not None:
            sql += " AND (user_id = ? OR user_id = '')"
            params.append(user_id)

        with self._connect() as conn:
            cur = conn.execute(sql, params)
            conn.commit()
        return cur.rowcount > 0

    def toggle_star(self, report_id: str, user_id: Optional[str] = None) -> bool:
        """Toggle starred status and return the new boolean value."""
        report = self.get_report(report_id, user_id=user_id)
        if not report:
            return False
        report.starred = not report.starred
        with self._connect() as conn:
            conn.execute(
                "UPDATE reports SET starred = ?, report_json = ? WHERE id = ?",
                (1 if report.starred else 0, report.model_dump_json(), report_id),
            )
            conn.commit()
        return report.starred

    # ---- Tool Cache Operations ----

    @staticmethod
    def make_cache_key(tool_name: str, params: Dict[str, Any]) -> str:
        """Build deterministic SHA-256 cache key for tool inputs."""
        serialized = json.dumps({"tool": tool_name, "params": params}, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get_cached_tool(self, tool_name: str, params: Dict[str, Any]) -> Optional[Any]:
        """Return cached tool result if present and unexpired."""
        key = self.make_cache_key(tool_name, params)
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at FROM tool_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] < now:
                conn.execute("DELETE FROM tool_cache WHERE cache_key = ?", (key,))
                conn.commit()
                return None
        return json.loads(row["payload_json"])

    def set_cached_tool(
        self, tool_name: str, params: Dict[str, Any], value: Any, ttl_seconds: int = 3600
    ) -> None:
        """Store tool output in TTL cache."""
        if ttl_seconds <= 0:
            return
        key = self.make_cache_key(tool_name, params)
        expires_at = time.time() + ttl_seconds
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tool_cache (cache_key, tool_name, payload_json, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    expires_at = excluded.expires_at
                """,
                (key, tool_name, json.dumps(value, default=str), expires_at),
            )
            conn.commit()

    def clear_expired_cache(self) -> int:
        """Purge expired cache entries."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tool_cache WHERE expires_at < ?", (time.time(),))
            conn.commit()
        return cur.rowcount
