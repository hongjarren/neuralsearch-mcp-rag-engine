"""
Session & Conversational Memory Manager
Supports asynchronous PostgreSQL via asyncpg with seamless automatic fallback to aiosqlite.
Manages multi-turn session persistence, tool_calls JSONB payloads, and message retrieval.
"""
import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Global connection pools / state
_pg_pool = None
_sqlite_path = None
_db_type = "uninitialized"  # "postgresql" | "sqlite"


def _get_utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_database_url() -> Optional[str]:
    """Returns DATABASE_URL or POSTGRES_URL from environment."""
    return os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL")


async def init_db() -> str:
    """
    Initializes the database connection.
    Attempts PostgreSQL via asyncpg first if configured.
    Falls back gracefully to aiosqlite so the engine runs with zero external friction.
    """
    global _pg_pool, _sqlite_path, _db_type

    db_url = _get_database_url()

    # Attempt PostgreSQL if URL is provided and not sqlite
    if db_url and ("postgresql" in db_url or "postgres" in db_url):
        try:
            import asyncpg

            # Clean SQLAlchemy dialect prefix if present (e.g. postgresql+asyncpg:// -> postgresql://)
            cleaned_url = db_url.replace("postgresql+asyncpg://", "postgresql://").replace("postgres+asyncpg://", "postgresql://")
            
            logger.info(f"Connecting to PostgreSQL database: {cleaned_url.split('@')[-1] if '@' in cleaned_url else 'configured'}")
            _pg_pool = await asyncpg.create_pool(
                dsn=cleaned_url,
                min_size=1,
                max_size=10,
                command_timeout=15,
                statement_cache_size=0,
            )

            # Ensure schema tables exist in PostgreSQL
            async with _pg_pool.acquire() as conn:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS chat_sessions (
                        session_id VARCHAR(64) PRIMARY KEY,
                        title VARCHAR(255) DEFAULT 'New Conversation' NOT NULL,
                        metadata JSONB DEFAULT '{}'::jsonb NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL,
                        updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id BIGSERIAL PRIMARY KEY,
                        session_id VARCHAR(64) NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                        role VARCHAR(32) NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
                        content TEXT NOT NULL,
                        tool_calls JSONB DEFAULT '[]'::jsonb NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id_created_at 
                        ON chat_messages(session_id, created_at ASC);

                    CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated_at 
                        ON chat_sessions(updated_at DESC);
                """)

            _db_type = "postgresql"
            logger.info("PostgreSQL session memory initialized successfully.")
            return "postgresql"
        except Exception as e:
            logger.warning(f"PostgreSQL connection failed ({e}). Falling back to local aiosqlite storage.")
            _pg_pool = None

    # Fallback to aiosqlite
    import aiosqlite

    db_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
    os.makedirs(db_dir, exist_ok=True)
    _sqlite_path = os.path.join(db_dir, "sessions.db")

    async with aiosqlite.connect(_sqlite_path) as conn:
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT DEFAULT 'New Conversation' NOT NULL,
                metadata TEXT DEFAULT '{}' NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_calls TEXT DEFAULT '[]' NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
            );
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id_created_at 
                ON chat_messages(session_id, created_at ASC);
        """)
        await conn.commit()

    _db_type = "sqlite"
    logger.info(f"Local session memory initialized via aiosqlite: {_sqlite_path}")
    return "sqlite"


async def close_db():
    """Closes all active database connections."""
    global _pg_pool
    if _pg_pool:
        await _pg_pool.close()
        _pg_pool = None


async def get_or_create_session(
    session_id: Optional[str] = None,
    title: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[str, bool]:
    """
    Retrieves or creates a chat session.
    Returns (session_id, is_new).
    """
    if _db_type == "uninitialized":
        await init_db()

    target_id = session_id.strip() if session_id and session_id.strip() else str(uuid.uuid4())
    metadata_json = json.dumps(metadata or {})
    default_title = title or "New Conversation"

    if _db_type == "postgresql":
        async with _pg_pool.acquire() as conn:
            existing = await conn.fetchrow(
                "SELECT session_id, title FROM chat_sessions WHERE session_id = $1",
                target_id,
            )
            if existing:
                return target_id, False

            await conn.execute(
                """
                INSERT INTO chat_sessions (session_id, title, metadata, created_at, updated_at)
                VALUES ($1, $2, $3::jsonb, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT (session_id) DO NOTHING
                """,
                target_id,
                default_title,
                metadata_json,
            )
            return target_id, True

    else:
        # SQLite
        import aiosqlite
        now = _get_utc_now_iso()
        async with aiosqlite.connect(_sqlite_path) as conn:
            await conn.execute("PRAGMA foreign_keys = ON;")
            cursor = await conn.execute(
                "SELECT session_id FROM chat_sessions WHERE session_id = ?",
                (target_id,),
            )
            row = await cursor.fetchone()
            if row:
                return target_id, False

            await conn.execute(
                """
                INSERT OR IGNORE INTO chat_sessions (session_id, title, metadata, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (target_id, default_title, metadata_json, now, now),
            )
            await conn.commit()
            return target_id, True


async def append_chat_message(
    session_id: str,
    role: str,
    content: str,
    tool_calls: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Appends a new turn to the session history.
    Automatically updates the parent chat_sessions updated_at timestamp.
    """
    if _db_type == "uninitialized":
        await init_db()

    # Ensure session exists
    await get_or_create_session(session_id)

    # Normalize tool_calls
    tool_calls = tool_calls or []
    tool_calls_json = json.dumps(tool_calls) if not isinstance(tool_calls, str) else tool_calls

    if _db_type == "postgresql":
        async with _pg_pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    INSERT INTO chat_messages (session_id, role, content, tool_calls, created_at)
                    VALUES ($1, $2, $3, $4::jsonb, CURRENT_TIMESTAMP)
                    RETURNING id, session_id, role, content, tool_calls, created_at
                    """,
                    session_id,
                    role,
                    content,
                    tool_calls_json,
                )
                await conn.execute(
                    """
                    UPDATE chat_sessions
                    SET updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = $1
                    """,
                    session_id,
                )
                return {
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "role": row["role"],
                    "content": row["content"],
                    "tool_calls": json.loads(row["tool_calls"]) if isinstance(row["tool_calls"], str) else row["tool_calls"],
                    "created_at": row["created_at"].isoformat() if hasattr(row["created_at"], "isoformat") else str(row["created_at"]),
                }

    else:
        # SQLite
        import aiosqlite
        now = _get_utc_now_iso()
        async with aiosqlite.connect(_sqlite_path) as conn:
            await conn.execute("PRAGMA foreign_keys = ON;")
            cursor = await conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, tool_calls, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, tool_calls_json, now),
            )
            msg_id = cursor.lastrowid
            await conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            await conn.commit()
            return {
                "id": msg_id,
                "session_id": session_id,
                "role": role,
                "content": content,
                "tool_calls": tool_calls if isinstance(tool_calls, list) else json.loads(tool_calls_json),
                "created_at": now,
            }


async def get_session_history(
    session_id: str,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """
    Retrieves the most recent messages for a session, ordered chronologically (oldest to newest).
    Defaults to limit=10 to manage sliding window token context.
    """
    if _db_type == "uninitialized":
        await init_db()

    if _db_type == "postgresql":
        async with _pg_pool.acquire() as conn:
            # Fetch the most recent N messages, then sort them chronologically
            rows = await conn.fetch(
                """
                SELECT id, session_id, role, content, tool_calls, created_at
                FROM (
                    SELECT id, session_id, role, content, tool_calls, created_at
                    FROM chat_messages
                    WHERE session_id = $1
                    ORDER BY created_at DESC
                    LIMIT $2
                ) recent
                ORDER BY created_at ASC
                """,
                session_id,
                limit,
            )
            messages = []
            for r in rows:
                tc = r["tool_calls"]
                if isinstance(tc, str):
                    try:
                        tc = json.loads(tc)
                    except Exception:
                        tc = []
                messages.append({
                    "id": r["id"],
                    "session_id": r["session_id"],
                    "role": r["role"],
                    "content": r["content"],
                    "tool_calls": tc,
                    "created_at": r["created_at"].isoformat() if hasattr(r["created_at"], "isoformat") else str(r["created_at"]),
                })
            return messages

    else:
        # SQLite
        import aiosqlite
        async with aiosqlite.connect(_sqlite_path) as conn:
            cursor = await conn.execute(
                """
                SELECT id, session_id, role, content, tool_calls, created_at
                FROM (
                    SELECT id, session_id, role, content, tool_calls, created_at
                    FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) recent
                ORDER BY id ASC
                """,
                (session_id, limit),
            )
            rows = await cursor.fetchall()
            messages = []
            for r in rows:
                tc_raw = r[4]
                try:
                    tc = json.loads(tc_raw) if isinstance(tc_raw, str) else tc_raw
                except Exception:
                    tc = []
                messages.append({
                    "id": r[0],
                    "session_id": r[1],
                    "role": r[2],
                    "content": r[3],
                    "tool_calls": tc,
                    "created_at": r[5],
                })
            return messages


async def list_sessions(limit: int = 20) -> List[Dict[str, Any]]:
    """Lists recent chat sessions."""
    if _db_type == "uninitialized":
        await init_db()

    if _db_type == "postgresql":
        async with _pg_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT s.session_id, s.title, s.metadata, s.created_at, s.updated_at,
                       COUNT(m.id) as message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON s.session_id = m.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT $1
                """,
                limit,
            )
            return [
                {
                    "session_id": r["session_id"],
                    "title": r["title"],
                    "metadata": json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"],
                    "created_at": r["created_at"].isoformat() if hasattr(r["created_at"], "isoformat") else str(r["created_at"]),
                    "updated_at": r["updated_at"].isoformat() if hasattr(r["updated_at"], "isoformat") else str(r["updated_at"]),
                    "message_count": r["message_count"],
                }
                for r in rows
            ]
    else:
        import aiosqlite
        async with aiosqlite.connect(_sqlite_path) as conn:
            cursor = await conn.execute(
                """
                SELECT s.session_id, s.title, s.metadata, s.created_at, s.updated_at,
                       COUNT(m.id) as message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON s.session_id = m.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = await cursor.fetchall()
            results = []
            for r in rows:
                meta = {}
                try:
                    meta = json.loads(r[2]) if isinstance(r[2], str) else r[2]
                except Exception:
                    pass
                results.append({
                    "session_id": r[0],
                    "title": r[1],
                    "metadata": meta,
                    "created_at": r[3],
                    "updated_at": r[4],
                    "message_count": r[5],
                })
            return results


async def delete_session(session_id: str) -> bool:
    """Deletes a session and cascadingly purges its messages."""
    if _db_type == "uninitialized":
        await init_db()

    if _db_type == "postgresql":
        async with _pg_pool.acquire() as conn:
            res = await conn.execute(
                "DELETE FROM chat_sessions WHERE session_id = $1",
                session_id,
            )
            return "DELETE 1" in res
    else:
        import aiosqlite
        async with aiosqlite.connect(_sqlite_path) as conn:
            await conn.execute("PRAGMA foreign_keys = ON;")
            cursor = await conn.execute(
                "DELETE FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            )
            await conn.commit()
            return cursor.rowcount > 0


def get_db_status() -> Dict[str, Any]:
    """Returns the current database engine status."""
    return {
        "engine": _db_type,
        "is_connected": _db_type in ("postgresql", "sqlite"),
        "sqlite_path": _sqlite_path if _db_type == "sqlite" else None,
    }
