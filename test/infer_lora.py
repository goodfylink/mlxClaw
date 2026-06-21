from mlx_lm import load,generate


MODEL_NAME = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
ADAPTER_PATH = "../adapters/lora_v3"

def main():
    model,tokenizer = load(
        MODEL_NAME,
        adapter_path=ADAPTER_PATH
    )

    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的 AI 微调老师，回答要准确、简洁，不要重复。"
        },
        {
            "role": "user",
                "content": "为什么要同时测试 base model 和 lora model？"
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
        max_tokens=200,
        verbose=True
    )
    print("\n模型回答：")
    print(response)

if __name__ == '__main__':
    main()

