import sqlite3
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT_DIR / "data" / "memory.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True,exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH):
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                scope TEXT NOT NULL,
                project_id TEXT,
                session_id TEXT,
                content TEXT NOT NULL,
                keywords_json TEXT,
                tags_json TEXT,
                source TEXT,
                confidence REAL DEFAULT 0.8,
                importance REAL DEFAULT 0.5,
                ttl_days INTEGER,
                expires_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        ensure_column(conn,"memories","status","TEXT DEFAULT 'active'")
        ensure_column(conn,"memories","access_count","INTEGER DEFAULT 0")
        ensure_column(conn,"memories","useful_count","INTEGER DEFAULT 0")
        ensure_column(conn,"memories","last_accessed_at","TEXT")
        ensure_column(conn,"memories","archived_at","TEXT")
        ensure_column(conn,"memories","evolution_note","TEXT")
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
            USING fts5(id UNINDEXED, content, keywords, tags)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_retrieval_logs (
                id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                project_id TEXT,
                session_id TEXT,
                memory_types_json TEXT,
                result_ids_json TEXT,
                top_score REAL DEFAULT 0,
                used_for_context INTEGER DEFAULT 0,
                feedback TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_policies (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                status TEXT NOT NULL,
                params_json TEXT NOT NULL,
                eval_score REAL DEFAULT 0,
                eval_summary TEXT,
                created_at TEXT NOT NULL,
                promoted_at TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(type)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_project ON memories(project_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_expires ON memories(expires_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retrieval_logs_created ON memory_retrieval_logs(created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memory_policies_status ON memory_policies(status)")
        conn.commit()
    finally:
        conn.close()


def ensure_column(conn: sqlite3.Connection,table: str,column: str,definition: str):
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    existing = {row["name"] for row in rows}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
