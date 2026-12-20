"""
Dual-Backend Relational Persistence for TT-Coach SOTA & Grounded XAI API
========================================================================
Uses PostgreSQL via `psycopg` when `DATABASE_URL` starts with `postgresql://`
(or `postgres://`), and automatically falls back to SQLite locally or in
stateless CI containers (`k3d` / GitHub Actions).

All DDL comes directly from `infra/sql/001_schema.sql`.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_SQL_PATH = ROOT / "infra" / "sql" / "001_schema.sql"

_INITIALIZED = False


def _database_url() -> str:
    return os.environ.get("DATABASE_URL", "").strip()


def is_postgres() -> bool:
    url = _database_url().lower()
    return url.startswith("postgresql://") or url.startswith("postgres://")


def _sqlite_path() -> Path:
    explicit = os.environ.get("TT_SQLITE_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    local_tmp = ROOT / ".tmp"
    if local_tmp.exists() and os.access(local_tmp, os.W_OK):
        return local_tmp / "tt_epv_local.db"
    return Path(tempfile.gettempdir()) / "tt_epv_stateless.db"


def get_db_status() -> dict[str, Any]:
    if is_postgres():
        return {"backend": "postgresql", "schema_path": str(SCHEMA_SQL_PATH.name), "initialized": _INITIALIZED}
    return {
        "backend": "sqlite",
        "path": str(_sqlite_path()),
        "schema_path": str(SCHEMA_SQL_PATH.name),
        "initialized": _INITIALIZED,
    }


def _split_sql_statements(ddl: str) -> list[str]:
    stmts: list[str] = []
    for chunk in ddl.split(";"):
        cleaned = "\n".join(line for line in chunk.splitlines() if not line.strip().startswith("--")).strip()
        if cleaned:
            stmts.append(cleaned)
    return stmts


def init_db(force: bool = False) -> dict[str, Any]:
    """Initialize schema from `infra/sql/001_schema.sql` (idempotent)."""
    global _INITIALIZED
    if _INITIALIZED and not force:
        return get_db_status()

    ddl = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    if is_postgres():
        import psycopg

        with psycopg.connect(_database_url(), autocommit=True) as conn:
            with conn.cursor() as cur:
                for stmt in _split_sql_statements(ddl):
                    cur.execute(stmt)
    else:
        db_file = _sqlite_path()
        db_file.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_file))
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.executescript(ddl)
            conn.commit()
        finally:
            conn.close()

    _INITIALIZED = True
    return get_db_status()


def _ensure_init() -> None:
    if not _INITIALIZED:
        init_db()


def _ensure_match_sqlite(conn: sqlite3.Connection, match_id: str, player_name: str = "Club Player") -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO matches (match_id, player_name)
        VALUES (?, ?)
        """,
        (match_id, player_name),
    )


def save_brief_audit(
    *,
    lang: str,
    passed: bool,
    checked_numbers: int,
    ungrounded_count: int,
    violations: list[dict[str, Any]],
    brief_prose: str,
    match_id: str | None = None,
) -> str:
    """Persist a Grounding & Refusal Judge audit verdict and return `audit_id`."""
    _ensure_init()
    audit_id = f"aud_{uuid.uuid4().hex[:12]}"
    norm_lang = "de" if lang.lower().startswith("de") else "en"
    violations_json = json.dumps(violations, ensure_ascii=False)

    if is_postgres():
        import psycopg

        with psycopg.connect(_database_url(), autocommit=True) as conn:
            with conn.cursor() as cur:
                if match_id:
                    cur.execute(
                        "INSERT INTO matches (match_id, player_name) VALUES (%s, %s) ON CONFLICT (match_id) DO NOTHING",
                        (match_id, "Club Player"),
                    )
                cur.execute(
                    """
                    INSERT INTO coaching_brief_audits
                        (audit_id, match_id, lang, passed, checked_numbers, ungrounded_count, violations_json, brief_prose)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        audit_id,
                        match_id,
                        norm_lang,
                        bool(passed),
                        int(checked_numbers),
                        int(ungrounded_count),
                        violations_json,
                        brief_prose,
                    ),
                )
    else:
        conn = sqlite3.connect(str(_sqlite_path()))
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            if match_id:
                _ensure_match_sqlite(conn, match_id)
            conn.execute(
                """
                INSERT INTO coaching_brief_audits
                    (audit_id, match_id, lang, passed, checked_numbers, ungrounded_count, violations_json, brief_prose)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    match_id,
                    norm_lang,
                    1 if passed else 0,
                    int(checked_numbers),
                    int(ungrounded_count),
                    violations_json,
                    brief_prose,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    return audit_id


def save_active_learning_labels(
    *,
    records: list[dict[str, Any]],
    match_id: str | None = None,
    exported_for_lp_lora: bool = True,
) -> int:
    """Persist coach-confirmed active learning labels and return inserted row count."""
    _ensure_init()
    if not records:
        return 0

    rows: list[tuple[Any, ...]] = []
    for r in records:
        rows.append(
            (
                f"lbl_{uuid.uuid4().hex[:12]}",
                match_id,
                str(r["clip_id"]),
                str(r["video_id"]),
                int(r["frame"]),
                str(r["player_side"]),
                str(r["confirmed_wing"]),
                str(r["confirmed_technique"]),
                bool(r.get("was_conformal_ambiguous", False)),
                bool(r.get("model_agreed", True)),
                bool(exported_for_lp_lora),
            )
        )

    if is_postgres():
        import psycopg

        with psycopg.connect(_database_url(), autocommit=True) as conn:
            with conn.cursor() as cur:
                if match_id:
                    cur.execute(
                        "INSERT INTO matches (match_id, player_name) VALUES (%s, %s) ON CONFLICT (match_id) DO NOTHING",
                        (match_id, "Club Player"),
                    )
                cur.executemany(
                    """
                    INSERT INTO active_learning_labels
                        (label_id, match_id, clip_id, video_id, frame_idx, player_side,
                         confirmed_wing, confirmed_technique, was_conformal_ambiguous,
                         model_agreed, exported_for_lp_lora)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    rows,
                )
    else:
        conn = sqlite3.connect(str(_sqlite_path()))
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            if match_id:
                _ensure_match_sqlite(conn, match_id)
            sqlite_rows = [
                (
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    row[5],
                    row[6],
                    row[7],
                    1 if row[8] else 0,
                    1 if row[9] else 0,
                    1 if row[10] else 0,
                )
                for row in rows
            ]
            conn.executemany(
                """
                INSERT INTO active_learning_labels
                    (label_id, match_id, clip_id, video_id, frame_idx, player_side,
                     confirmed_wing, confirmed_technique, was_conformal_ambiguous,
                     model_agreed, exported_for_lp_lora)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                sqlite_rows,
            )
            conn.commit()
        finally:
            conn.close()

    return len(rows)


def save_homography(
    *,
    corners_px: list[list[float]],
    homography_matrix_3x3: list[list[float]],
    match_id: str | None = None,
) -> str:
    """Persist a 4-corner ITTF table homography calibration and return `calibration_id`."""
    _ensure_init()
    cal_id = f"cal_{uuid.uuid4().hex[:12]}"
    resolved_match = match_id or "default_session"
    corners_json = json.dumps(corners_px)
    matrix_json = json.dumps(homography_matrix_3x3)

    if is_postgres():
        import psycopg

        with psycopg.connect(_database_url(), autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO matches (match_id, player_name, homography_calibrated) VALUES (%s, %s, TRUE) "
                    "ON CONFLICT (match_id) DO UPDATE SET homography_calibrated = TRUE",
                    (resolved_match, "Club Player"),
                )
                cur.execute(
                    """
                    INSERT INTO homography_calibrations
                        (calibration_id, match_id, corners_px_json, homography_matrix_json)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (cal_id, resolved_match, corners_json, matrix_json),
                )
    else:
        conn = sqlite3.connect(str(_sqlite_path()))
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            _ensure_match_sqlite(conn, resolved_match)
            conn.execute(
                "UPDATE matches SET homography_calibrated = 1 WHERE match_id = ?",
                (resolved_match,),
            )
            conn.execute(
                """
                INSERT INTO homography_calibrations
                    (calibration_id, match_id, corners_px_json, homography_matrix_json)
                VALUES (?, ?, ?, ?)
                """,
                (cal_id, resolved_match, corners_json, matrix_json),
            )
            conn.commit()
        finally:
            conn.close()

    return cal_id


def list_recent_audits(limit: int = 20) -> list[dict[str, Any]]:
    """Return the most recent persisted Grounding & Refusal Judge audit records."""
    _ensure_init()
    safe_limit = max(1, min(int(limit), 100))

    if is_postgres():
        import psycopg

        with psycopg.connect(_database_url()) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT audit_id, match_id, lang, passed, checked_numbers,
                           ungrounded_count, violations_json, brief_prose, created_at
                    FROM coaching_brief_audits
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (safe_limit,),
                )
                fetched = cur.fetchall()
    else:
        conn = sqlite3.connect(str(_sqlite_path()))
        try:
            cur = conn.execute(
                """
                SELECT audit_id, match_id, lang, passed, checked_numbers,
                       ungrounded_count, violations_json, brief_prose, created_at
                FROM coaching_brief_audits
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (safe_limit,),
            )
            fetched = cur.fetchall()
        finally:
            conn.close()

    out: list[dict[str, Any]] = []
    for row in fetched:
        out.append(
            {
                "audit_id": row[0],
                "match_id": row[1],
                "lang": row[2],
                "passed": bool(row[3]),
                "checked_numbers": int(row[4]),
                "ungrounded_count": int(row[5]),
                "violations": json.loads(row[6]) if row[6] else [],
                "brief_prose": row[7],
                "created_at": str(row[8]),
            }
        )
    return out
