from pathlib import Path
from typing import Any

from agent_memory.app.db import DEFAULT_DB_PATH, get_connection, init_db
from agent_memory.app.models import Memory, MemoryCreate, MemoryUpdate
from agent_memory.app.utils import (
    dedupe_keep_order,
    expires_from_ttl,
    extract_keywords,
    json_dumps_list,
    json_loads_list,
    new_id,
    parse_datetime,
    to_iso,
    utc_now,
)


class MemoryNotFound(KeyError):
    pass


class MemoryStore:
    def __init__(self,db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def _connect(self):
        return get_connection(self.db_path)

    def create(self,item: MemoryCreate) -> Memory:
        now = utc_now()
        memory_id = item.id or new_id()
        keywords = dedupe_keep_order([*item.keywords,*extract_keywords(item.content)])
        tags = dedupe_keep_order(item.tags)
        expires_at = item.expires_at or expires_from_ttl(item.ttl_days,now=now)
        memory = Memory(
            id=memory_id,
            type=item.type,
            scope=item.scope,
            project_id=item.project_id,
            session_id=item.session_id,
            content=item.content,
            keywords=keywords,
            tags=tags,
            source=item.source,
            confidence=item.confidence,
            importance=item.importance,
            ttl_days=item.ttl_days,
            expires_at=expires_at,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    id,type,scope,project_id,session_id,content,keywords_json,tags_json,
                    source,confidence,importance,ttl_days,expires_at,created_at,updated_at,
                    status,access_count,useful_count,last_accessed_at,archived_at,evolution_note
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._memory_row_values(memory),
            )
            self._upsert_fts(conn,memory)
            conn.commit()
        return memory

    def upsert(self,item: MemoryCreate) -> Memory:
        if item.id and self.get(item.id) is not None:
            return self.update(item.id,MemoryUpdate(**item.model_dump(exclude={"id"})))
        return self.create(item)

    def get(self,memory_id: str) -> Memory | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?",(memory_id,)).fetchone()
        return row_to_memory(row) if row else None

    def require(self,memory_id: str) -> Memory:
        memory = self.get(memory_id)
        if memory is None:
            raise MemoryNotFound(memory_id)
        return memory

    def update(self,memory_id: str,item: MemoryUpdate) -> Memory:
        current = self.require(memory_id)
        data = current.model_dump()
        changes = item.model_dump(exclude_unset=True)
        data.update(changes)
        data["updated_at"] = utc_now()
        if "content" in changes or "keywords" in changes:
            data["keywords"] = dedupe_keep_order([
                *data.get("keywords",[]),
                *extract_keywords(data["content"]),
            ])
        if "tags" in changes:
            data["tags"] = dedupe_keep_order(data.get("tags",[]))
        if "ttl_days" in changes and "expires_at" not in changes:
            data["expires_at"] = expires_from_ttl(data.get("ttl_days"),now=data["updated_at"])
        memory = Memory(**data)

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE memories
                SET type = ?, scope = ?, project_id = ?, session_id = ?, content = ?,
                    keywords_json = ?, tags_json = ?, source = ?, confidence = ?,
                    importance = ?, ttl_days = ?, expires_at = ?, created_at = ?,
                    updated_at = ?, status = ?, access_count = ?, useful_count = ?,
                    last_accessed_at = ?, archived_at = ?, evolution_note = ?
                WHERE id = ?
                """,
                (
                    memory.type.value,
                    memory.scope.value,
                    memory.project_id,
                    memory.session_id,
                    memory.content,
                    json_dumps_list(memory.keywords),
                    json_dumps_list(memory.tags),
                    memory.source,
                    memory.confidence,
                    memory.importance,
                    memory.ttl_days,
                    to_iso(memory.expires_at),
                    to_iso(memory.created_at),
                    to_iso(memory.updated_at),
                    memory.status.value,
                    memory.access_count,
                    memory.useful_count,
                    to_iso(memory.last_accessed_at),
                    to_iso(memory.archived_at),
                    memory.evolution_note,
                    memory.id,
                ),
            )
            self._upsert_fts(conn,memory)
            conn.commit()
        return memory

    def delete(self,memory_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM memories WHERE id = ?",(memory_id,))
            conn.execute("DELETE FROM memory_fts WHERE id = ?",(memory_id,))
            conn.commit()
            return bool(cursor.rowcount)

    def list_all(
            self,
            include_expired: bool = False,
            include_archived: bool = False,
    ) -> list[Memory]:
        now_iso = to_iso(utc_now())
        sql = "SELECT * FROM memories"
        clauses = []
        params_list: list[Any] = []
        params: tuple[Any,...] = ()
        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params_list.append(now_iso)
        if not include_archived:
            clauses.append("COALESCE(status,'active') = 'active'")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
            params = tuple(params_list)
        sql += " ORDER BY updated_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql,params).fetchall()
        return [row_to_memory(row) for row in rows]

    def touch_memories(self,memory_ids: list[str],useful: bool = False):
        if not memory_ids:
            return
        now = to_iso(utc_now())
        placeholders = ",".join("?" for _ in memory_ids)
        useful_increment = 1 if useful else 0
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE memories
                SET access_count = COALESCE(access_count,0) + 1,
                    useful_count = COALESCE(useful_count,0) + ?,
                    last_accessed_at = ?,
                    updated_at = ?
                WHERE id IN ({placeholders})
                """,
                (useful_increment,now,now,*memory_ids),
            )
            conn.commit()

    def archive_memories(self,memory_ids: list[str],note: str | None = None) -> int:
        if not memory_ids:
            return 0
        now = to_iso(utc_now())
        placeholders = ",".join("?" for _ in memory_ids)
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE memories
                SET status = 'archived',
                    archived_at = ?,
                    updated_at = ?,
                    evolution_note = COALESCE(?, evolution_note)
                WHERE id IN ({placeholders}) AND status != 'archived'
                """,
                (now,now,note,*memory_ids),
            )
            conn.execute(
                f"DELETE FROM memory_fts WHERE id IN ({placeholders})",
                tuple(memory_ids),
            )
            conn.commit()
            return int(cursor.rowcount or 0)

    def _memory_row_values(self,memory: Memory) -> tuple:
        return (
            memory.id,
            memory.type.value,
            memory.scope.value,
            memory.project_id,
            memory.session_id,
            memory.content,
            json_dumps_list(memory.keywords),
            json_dumps_list(memory.tags),
            memory.source,
            memory.confidence,
            memory.importance,
            memory.ttl_days,
            to_iso(memory.expires_at),
            to_iso(memory.created_at),
            to_iso(memory.updated_at),
            memory.status.value,
            memory.access_count,
            memory.useful_count,
            to_iso(memory.last_accessed_at),
            to_iso(memory.archived_at),
            memory.evolution_note,
        )

    def _upsert_fts(self,conn,memory: Memory):
        conn.execute("DELETE FROM memory_fts WHERE id = ?",(memory.id,))
        conn.execute(
            """
            INSERT INTO memory_fts (id,content,keywords,tags)
            VALUES (?, ?, ?, ?)
            """,
            (
                memory.id,
                memory.content,
                " ".join(memory.keywords),
                " ".join(memory.tags),
            ),
        )


def row_to_memory(row) -> Memory:
    keys = set(row.keys())
    def value(name: str,default=None):
        return row[name] if name in keys else default

    return Memory(
        id=row["id"],
        type=row["type"],
        scope=row["scope"],
        project_id=row["project_id"],
        session_id=row["session_id"],
        content=row["content"],
        keywords=json_loads_list(row["keywords_json"]),
        tags=json_loads_list(row["tags_json"]),
        source=row["source"],
        confidence=float(row["confidence"] or 0.0),
        importance=float(row["importance"] or 0.0),
        ttl_days=row["ttl_days"],
        expires_at=parse_datetime(row["expires_at"]),
        created_at=parse_datetime(row["created_at"]),
        updated_at=parse_datetime(row["updated_at"]),
        status=value("status","active") or "active",
        access_count=int(value("access_count",0) or 0),
        useful_count=int(value("useful_count",0) or 0),
        last_accessed_at=parse_datetime(value("last_accessed_at")),
        archived_at=parse_datetime(value("archived_at")),
        evolution_note=value("evolution_note"),
    )
