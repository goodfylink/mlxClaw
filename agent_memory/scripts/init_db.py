import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0,str(REPO_DIR))

from agent_memory.app.db import DEFAULT_DB_PATH, init_db


def parse_args():
    parser = argparse.ArgumentParser(description="Initialize Agent Memory SQLite database.")
    parser.add_argument("--db",type=Path,default=DEFAULT_DB_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    init_db(args.db)
    print(f"initialized: {args.db}")


if __name__ == "__main__":
    main()

