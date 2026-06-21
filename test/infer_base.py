from mlx_lm import load,generate

MODEL_NAME = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def main():
    model,tokenizer = load(
        MODEL_NAME
    )

    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的 AI 微调老师，回答要准确、简洁，不要重复。"
        },
        {
            "role": "user",
            "content": "为什么要对比 base model 和 adapter model？"
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=300,
        verbose=True
    )

    print(response)


if __name__ == '__main__':
    main()