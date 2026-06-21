import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
GROUP_FILE = ROOT_DIR / "data_rl/grpo_groups.jsonl"

def main():
    groups = []

    with GROUP_FILE.open("r",encoding="utf-8") as f:
        for line in f:
            if line.strip():
                groups.append(json.loads(line))
    print(f"group 数量: {len(groups)}")

    for group in groups[:3]:
        print("\n" + "=" * 80)
        print("group_id:", group["group_id"])
        print("question:", group["question"])

        for c in group["candidates"]:
            print("-" * 40)
            print("visible:", c["visible_to_user"])
            print("reward_source:", c["reward_source"])
            print("reward:", c["reward"])
            print("reason:", c["judge_reason"])
            print("response:", c["response"][:200])

if __name__ == '__main__':
    main()
