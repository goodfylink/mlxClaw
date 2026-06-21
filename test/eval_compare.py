import json
from pathlib import Path
from mlx_lm import load,generate

MODEL_NAME = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
ADAPTERS = {
    "base": None,
    "lora_v3": "../adapters/lora_v3",
}


EVAL_FILE = Path("../data/eval.jsonl")

def load_eval_questions():
    questions = []

    with EVAL_FILE.open("r",encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            user_msg = item["messages"][0]["content"]
            questions.append(user_msg)
    return questions

def build_prompt(tokenizer,question: str):
    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的 AI 微调老师，回答要准确、简洁，不要重复。"
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )


def run_model(name: str,adapter_path: str | None,questions: list[str]):
    print(f"\n================ {name} ================\n")

    if adapter_path:
        model,tokenizer = load(MODEL_NAME,adapter_path=adapter_path)
    else:
        model,tokenizer = load(MODEL_NAME)

    for idx,question in enumerate(questions,start=1):
        prompt = build_prompt(tokenizer,question)

        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            verbose=True,
            max_tokens=200
        )
        print(f"\nQ{idx}: {question}")
        print(f"A{idx}: {response}")
        print("-" * 50)


def main():
    questions = load_eval_questions()

    for name, adapter_path in ADAPTERS.items():
        run_model(name, adapter_path, questions)


if __name__ == "__main__":
    main()






