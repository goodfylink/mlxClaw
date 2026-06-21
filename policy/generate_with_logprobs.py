def _mx():
    import mlx.core as mx

    return mx


def get_logits(model,input_ids):
    out = model(input_ids)
    if isinstance(out,tuple):
        return out[0]

    return out


def clean_text(value: str) -> str:
    return value.encode("utf-8","replace").decode("utf-8")


def prompt_to_token_ids(tokenizer,prompt_text) -> list[int]:
    if isinstance(prompt_text,str):
        return list(tokenizer.encode(clean_text(prompt_text)))

    if isinstance(prompt_text,(list,tuple)) and all(
            isinstance(token,int) for token in prompt_text
    ):
        return list(prompt_text)

    return list(tokenizer.encode(clean_text(str(prompt_text))))


def _next_token_logprobs(model,tokens: list[int],temperature: float = 1.0):
    mx = _mx()
    input_ids = mx.array([tokens])
    logits = get_logits(model,input_ids)
    policy_logits = logits[0,-1,:].astype(mx.float32)
    policy_logprobs = policy_logits - mx.logsumexp(policy_logits,axis=-1)

    sampling_logits = policy_logits
    if temperature and temperature > 0:
        sampling_logits = sampling_logits / temperature

    return policy_logprobs, sampling_logits


def hit_repetition_stop(
        completion_token_ids: list[int],
        ngram_size: int,
        max_repeated_count: int,
        min_tokens: int,
) -> bool:
    if ngram_size <= 0 or max_repeated_count <= 0:
        return False

    if len(completion_token_ids) < max(min_tokens,ngram_size):
        return False

    current = tuple(completion_token_ids[-ngram_size:])
    count = 0
    for start in range(0,len(completion_token_ids) - ngram_size + 1):
        if tuple(completion_token_ids[start:start + ngram_size]) == current:
            count += 1

    return count >= max_repeated_count


def score_completion_logprobs(
        model,
        tokenizer,
        prompt_text: str,
        completion_text: str | None = None,
        completion_token_ids: list[int] | None = None,
        temperature: float = 1.0,
):
    prompt_token_ids = prompt_to_token_ids(tokenizer,prompt_text)

    if completion_token_ids is None:
        if completion_text is None:
            raise ValueError("completion_text 和 completion_token_ids 至少需要提供一个")
        completion_token_ids = list(tokenizer.encode(completion_text))
    else:
        completion_token_ids = list(completion_token_ids)

    if not completion_token_ids:
        return {
            "prompt_token_ids": prompt_token_ids,
            "completion_token_ids": completion_token_ids,
            "old_token_logprobs": [],
        }

    if not prompt_token_ids:
        raise ValueError("prompt_token_ids 不能为空，无法为首个 completion token 评分")

    mx = _mx()
    context_token_ids = prompt_token_ids + completion_token_ids[:-1]
    input_ids = mx.array([context_token_ids])
    logits = get_logits(model,input_ids)[0].astype(mx.float32)

    start = len(prompt_token_ids) - 1
    end = start + len(completion_token_ids)
    completion_logits = logits[start:end,:]
    completion_logprobs = completion_logits - mx.logsumexp(
        completion_logits,
        axis=-1,
    )[:,None]
    target_ids = mx.array(completion_token_ids)[:,None]
    token_logprobs = mx.take_along_axis(
        completion_logprobs,
        target_ids,
        axis=-1,
    )[:,0]

    return {
        "prompt_token_ids": prompt_token_ids,
        "completion_token_ids": completion_token_ids,
        "old_token_logprobs": [
            float(token_logprobs[index].item())
            for index in range(len(completion_token_ids))
        ],
    }


def generate_with_logprobs(
        model,
        tokenizer,
        prompt_text: str,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        repeat_ngram_size: int = 0,
        max_repeated_ngram_count: int = 0,
        min_tokens_before_repeat_check: int = 0,
):
    mx = _mx()
    prompt_token_ids = prompt_to_token_ids(tokenizer,prompt_text)
    tokens = list(prompt_token_ids)
    completion_token_ids = []
    old_token_logprobs = []

    for _ in range(max_new_tokens):
        policy_logprobs, sampling_logits = _next_token_logprobs(
            model=model,
            tokens=tokens,
            temperature=temperature,
        )

        if temperature and temperature > 0:
            next_token = mx.random.categorical(sampling_logits)
        else:
            next_token = mx.argmax(sampling_logits)

        next_id = int(next_token.item())

        if next_id == tokenizer.eos_token_id:
            break

        token_logprobs = float(policy_logprobs[next_id].item())

        tokens.append(next_id)
        completion_token_ids.append(next_id)
        old_token_logprobs.append(token_logprobs)

        if hit_repetition_stop(
                completion_token_ids=completion_token_ids,
                ngram_size=repeat_ngram_size,
                max_repeated_count=max_repeated_ngram_count,
                min_tokens=min_tokens_before_repeat_check,
        ):
            break

    response = clean_text(tokenizer.decode(completion_token_ids))

    return {
        "response": response,
        "prompt_token_ids": prompt_token_ids,
        "completion_token_ids": completion_token_ids,
        "old_token_logprobs": old_token_logprobs,
    }
