import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0,str(REPO_DIR))

from agent_memory.app.db import DEFAULT_DB_PATH
from agent_memory.app.evolver import MemoryEvolver
from agent_memory.app.models import EvolutionRequest, PolicyCandidateRequest


def parse_args():
    parser = argparse.ArgumentParser(description="Run Agent Memory evolution.")
    parser.add_argument("--db",type=Path,default=DEFAULT_DB_PATH)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--skip-merge",action="store_true")
    parser.add_argument("--skip-decay",action="store_true")
    parser.add_argument("--skip-strengthen",action="store_true")
    parser.add_argument("--skip-archive-expired",action="store_true")
    parser.add_argument(
        "--policy-json",
        type=str,
        default=None,
        help="Optional candidate retrieval policy params JSON.",
    )
    parser.add_argument("--policy-name",default="candidate")
    parser.add_argument("--promote-if-better",action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    evolver = MemoryEvolver(args.db)
    report = evolver.evolve_content(EvolutionRequest(
        merge_duplicates=not args.skip_merge,
        decay=not args.skip_decay,
        strengthen=not args.skip_strengthen,
        archive_expired=not args.skip_archive_expired,
        dry_run=args.dry_run,
    ))
    print(report.model_dump_json(indent=2))

    if args.policy_json:
        request = PolicyCandidateRequest(
            name=args.policy_name,
            params=json.loads(args.policy_json),
            promote_if_better=args.promote_if_better,
        )
        result = evolver.evaluate_policy(
            name=request.name,
            params=request.params,
            promote_if_better=request.promote_if_better,
        )
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
