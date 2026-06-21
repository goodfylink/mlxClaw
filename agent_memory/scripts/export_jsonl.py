import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0,str(REPO_DIR))

from agent_memory.app.db import DEFAULT_DB_PATH
from agent_memory.app.memory_store import MemoryStore
from agent_memory.app.models import model_to_jsonable


def parse_args():
    parser = argparse.ArgumentParser(description="Export non-expired memories to JSONL.")
    parser.add_argument("output",type=Path)
    parser.add_argument("--db",type=Path,default=DEFAULT_DB_PATH)
    parser.add_argument("--include-expired",action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    store = MemoryStore(args.db)
    memories = store.list_all(include_expired=args.include_expired)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",encoding="utf-8") as f:
        for memory in memories:
            f.write(json.dumps(model_to_jsonable(memory),ensure_ascii=False) + "\n")
    print(f"exported: {len(memories)}")


if __name__ == "__main__":
    main()

