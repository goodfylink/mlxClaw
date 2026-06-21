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
from agent_memory.app.models import MemoryCreate


def parse_args():
    parser = argparse.ArgumentParser(description="Import memories from JSONL.")
    parser.add_argument("input",type=Path)
    parser.add_argument("--db",type=Path,default=DEFAULT_DB_PATH)
    parser.add_argument("--upsert",action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    store = MemoryStore(args.db)
    count = 0
    with args.input.open("r",encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = MemoryCreate(**json.loads(line))
            if args.upsert:
                store.upsert(item)
            else:
                store.create(item)
            count += 1
    print(f"imported: {count}")


if __name__ == "__main__":
    main()

