import json
import sqlite3
from pathlib import Path
from datetime import datetime


ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "storage/trajectory.db"



def now():
    return datetime.now().isoformat()


def clean_text(value):
    if value is None or not isinstance(value,str):
        return value

    return value.encode("utf-8","replace").decode("utf-8")


def json_list(values):
    return json.dumps(values,ensure_ascii=False)


class TrajectoryStore:
    def __init__(self,db_path=DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True,exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.init_db()

    def init_db(self):
        self.conn.execute(
            """
                    CREATE TABLE IF NOT EXISTS conversation_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            turn_index INTEGER NOT NULL,

            user_message TEXT NOT NULL,
            prompt_text TEXT NOT NULL,
            assistant_response TEXT NOT NULL,

            prompt_token_ids TEXT,
            completion_token_ids TEXT,
            old_token_logprobs TEXT,

            adapter_version TEXT,
            model_name TEXT,

            next_user_message TEXT,
            next_state_label TEXT,
            reward REAL,
            judge_reason TEXT,
            judge_confidence REAL,

            status TEXT DEFAULT 'pending',

            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
            """
        )
        self.ensure_column("conversation_turns","turn_type","TEXT DEFAULT 'main'")
        self.ensure_column("conversation_turns","search_query","TEXT")
        self.ensure_column("conversation_turns","search_context","TEXT")
        self.ensure_column("conversation_turns","search_results","TEXT")
        self.ensure_column("conversation_turns","search_used","INTEGER DEFAULT 0")
        self.ensure_column("conversation_turns","search_error","TEXT")
        self.ensure_column("conversation_turns","search_decision_reason","TEXT")
        self.ensure_column("conversation_turns","skill_generation","INTEGER DEFAULT 0")
        self.ensure_column("conversation_turns","active_skill_names","TEXT")
        self.conn.execute(
            """
            UPDATE conversation_turns
            SET turn_type = 'main'
            WHERE turn_type IS NULL OR turn_type = ''
            """
        )
        self.conn.commit()

    def ensure_column(self,table: str,column: str,definition: str):
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        existing = {row["name"] for row in rows}
        if column not in existing:
            self.conn.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
            )

    def get_next_turn_index(self,conversation_id: str) -> int:
        conversation_id = clean_text(conversation_id)
        row = self.conn.execute(
            """
             SELECT MAX(turn_index) AS max_idx
            FROM conversation_turns
            WHERE conversation_id = ?
            """,
            (conversation_id,)
        ).fetchone()

        if row["max_idx"] is None:
            return 1

        return int(row["max_idx"]) + 1

    def get_latest_pending_turn(self,conversation_id: str):
        conversation_id = clean_text(conversation_id)
        row = self.conn.execute(
            """
                      SELECT *
                      FROM conversation_turns
                      WHERE conversation_id = ?
                        AND status = 'pending'
                        AND COALESCE(turn_type,'main') = 'main'
                      ORDER BY turn_index DESC
                      LIMIT 1
                      """,
            (conversation_id,)
        ).fetchone()

        return dict(row) if row else None

    def create_pending_turn(
            self,
            conversation_id: str,
            user_message: str,
            prompt_text: str,
            assistant_response: str,
            prompt_token_ids: list[int],
            completion_token_ids: list[int],
            old_token_logprobs: list[float],
            adapter_version: str,
            model_name: str,
            turn_type: str = "main",
            search_query: str | None = None,
            search_context: str | None = None,
            search_results: list[dict] | None = None,
            search_used: bool = False,
            search_error: str | None = None,
            search_decision_reason: str | None = None,
            skill_generation: int = 0,
            active_skill_names: list[str] | None = None,
    ):
        conversation_id = clean_text(conversation_id)
        turn_index = self.get_next_turn_index(conversation_id)
        self.conn.execute(
            """
            INSERT INTO conversation_turns (
                conversation_id,
                turn_index,
                user_message,
                prompt_text,
                assistant_response,
                prompt_token_ids,
                completion_token_ids,
                old_token_logprobs,
                adapter_version,
                model_name,
                turn_type,
                search_query,
                search_context,
                search_results,
                search_used,
                search_error,
                search_decision_reason,
                skill_generation,
                active_skill_names,
                status,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                clean_text(conversation_id),
                turn_index,
                clean_text(user_message),
                clean_text(prompt_text),
                clean_text(assistant_response),
                json_list(prompt_token_ids),
                json_list(completion_token_ids),
                json_list(old_token_logprobs),
                clean_text(adapter_version),
                clean_text(model_name),
                clean_text(turn_type),
                clean_text(search_query),
                clean_text(search_context),
                json_list(search_results or []),
                1 if search_used else 0,
                clean_text(search_error),
                clean_text(search_decision_reason),
                int(skill_generation),
                json_list(active_skill_names or []),
                now(),
                now(),
            )
        )
        self.conn.commit()


    def update_turn_with_next_state(
            self,
            turn_id: int,
            next_user_message: str,
            label: str,
            reward: float,
            reason: str,
            confidence: float,
    ):
        self.conn.execute(
            """
                       UPDATE conversation_turns
                       SET next_user_message = ?,
                           next_state_label = ?,
                           reward = ?,
                           judge_reason = ?,
                           judge_confidence = ?,
                           status = 'judged',
                           updated_at = ?
                       WHERE id = ?
                       """,
            (
                clean_text(next_user_message),
                clean_text(label),
                reward,
                clean_text(reason),
                confidence,
                now(),
                turn_id,
            )
        )
        self.conn.commit()

    def update_turn_with_direct_judge(
            self,
            turn_id: int,
            label: str,
            reward: float,
            reason: str,
            confidence: float,
    ):
        self.conn.execute(
            """
                       UPDATE conversation_turns
                       SET next_state_label = ?,
                           reward = ?,
                           judge_reason = ?,
                           judge_confidence = ?,
                           status = 'judged',
                           updated_at = ?
                       WHERE id = ?
                       """,
            (
                clean_text(label),
                reward,
                clean_text(reason),
                confidence,
                now(),
                turn_id,
            )
        )
        self.conn.commit()

    def mark_turn_skill_evolved(self,turn_id: int):
        self.conn.execute(
            """
            UPDATE conversation_turns
            SET status = 'skill_evolved',
                updated_at = ?
            WHERE id = ?
            """,
            (now(),turn_id),
        )
        self.conn.commit()

    def mark_stale_pending_before_generation(self,current_generation: int) -> int:
        cursor = self.conn.execute(
            """
            UPDATE conversation_turns
            SET status = 'stale',
                updated_at = ?
            WHERE status = 'pending'
              AND COALESCE(turn_type,'main') = 'main'
              AND COALESCE(skill_generation,0) < ?
            """,
            (now(),int(current_generation)),
        )
        self.conn.commit()
        return int(cursor.rowcount or 0)

    def load_judged_samples(
            self,
            limit=1000
    ):
        rows = self.conn.execute(
            """
            SELECT *
            FROM conversation_turns
            WHERE status = 'judged'
            ORDER BY id ASC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

    def load_training_turns(
            self,
            limit=1000,
            include_pending: bool = True,
    ):
        statuses = ("judged","pending") if include_pending else ("judged",)
        placeholders = ",".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"""
            SELECT *
            FROM conversation_turns
            WHERE COALESCE(turn_type,'main') = 'main'
              AND status IN ({placeholders})
            ORDER BY id ASC
            LIMIT ?
            """,
            (*statuses,limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def load_recent_turns(
            self,
            conversation_id: str,
            limit: int = 4,
            include_pending: bool = True,
    ):
        conversation_id = clean_text(conversation_id)
        statuses = ("judged","pending") if include_pending else ("judged",)
        placeholders = ",".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"""
            SELECT *
            FROM conversation_turns
            WHERE conversation_id = ?
              AND status IN ({placeholders})
            ORDER BY turn_index DESC
            LIMIT ?
            """,
            (conversation_id,*statuses,limit),
        ).fetchall()
        return [dict(row) for row in reversed(rows)]
