def main():
    from mlx_lm import load,generate

    model, tokenizer = load("mlx-community/Qwen2.5-1.5B-Instruct-4bit")

    message = [
        {
            "role": "system",
            "content": "你是一个严谨的AI微调老师，回答要准确、简洁，不要重复"
        },

        {
            "role": "user",
            "content": "请用三句话解释什么是 LoRA。"
        }
    ]

    prompt = tokenizer.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True
    )

    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=150,
        verbose=True
    )

    print(response)


if __name__ == "__main__":
    main()
