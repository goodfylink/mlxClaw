from typing import Any


def get_logits(model_output):
    if isinstance(model_output,tuple):
        return model_output[0]

    return model_output


def _mx():
    import mlx.core as mx

    return mx


def _ensure_array(value,dtype=None):
    mx = _mx()
    if hasattr(value,"shape"):
        return value.astype(dtype) if dtype is not None else value

    return mx.array(value,dtype=dtype) if dtype is not None else mx.array(value)


def _masked_mean(values,mask,eps: float = 1e-8):
    mx = _mx()
    denom = mx.maximum(mx.sum(mask),eps)
    return mx.sum(values * mask) / denom


def _completion_mean(values,mask,eps: float = 1e-8):
    mx = _mx()
    token_counts = mx.sum(mask,axis=-1)
    per_sample = mx.sum(values * mask,axis=-1) / mx.maximum(token_counts,eps)
    sample_mask = (token_counts > 0).astype(values.dtype)
    return mx.sum(per_sample * sample_mask) / mx.maximum(mx.sum(sample_mask),eps)


def token_logprobs_from_logits(logits,labels):
    mx = _mx()

    if logits.shape[1] == labels.shape[1] + 1:
        logits = logits[:,:-1,:]
    elif logits.shape[1] != labels.shape[1]:
        raise ValueError(
            "logits 序列长度必须等于 labels 长度，或比 labels 长 1"
        )

    safe_labels = mx.maximum(labels,0)
    log_probs = logits.astype(mx.float32) - mx.logsumexp(
        logits.astype(mx.float32),
        axis=-1,
        keepdims=True,
    )
    gathered = mx.take_along_axis(log_probs,safe_labels[...,None],axis=-1)
    return mx.squeeze(gathered,axis=-1)


def grpo_loss_from_logits(
        logits,
        batch: dict[str,Any],
        clip_epsilon: float = 0.2,
        beta: float = 0.04,
        eps: float = 1e-8,
):
    mx = _mx()

    labels = _ensure_array(batch["labels"])
    action_mask = _ensure_array(batch["action_mask"],mx.float32)
    loss_mask = _ensure_array(batch.get("loss_mask",batch["action_mask"]),mx.float32)
    old_logprobs = _ensure_array(batch["old_token_logprobs"],mx.float32)
    ref_logprobs = _ensure_array(batch["ref_logprobs"],mx.float32)
    advantages = _ensure_array(batch["advantages"],mx.float32)
    if len(advantages.shape) == 1:
        advantages = advantages[:,None]

    label_mask = (labels != -100).astype(mx.float32)
    active_mask = action_mask * loss_mask * label_mask

    current_logprobs = token_logprobs_from_logits(logits,labels)
    log_ratio = current_logprobs - old_logprobs
    ratio = mx.exp(mx.clip(log_ratio,-20.0,20.0))
    clipped_ratio = mx.clip(ratio,1.0 - clip_epsilon,1.0 + clip_epsilon)

    surrogate = ratio * advantages
    clipped_surrogate = clipped_ratio * advantages
    policy_loss_tokens = -mx.minimum(surrogate,clipped_surrogate)
    policy_loss = _completion_mean(policy_loss_tokens,active_mask,eps=eps)

    ref_delta = ref_logprobs - current_logprobs
    kl_tokens = mx.exp(mx.clip(ref_delta,-20.0,20.0)) - ref_delta - 1.0
    kl_loss = _completion_mean(kl_tokens,active_mask,eps=eps)

    loss = policy_loss + beta * kl_loss

    clipped = ((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon)).astype(
        mx.float32
    )

    metrics = {
        "loss": loss,
        "policy_loss": policy_loss,
        "kl_loss": kl_loss,
        "clip_fraction": _masked_mean(clipped,active_mask,eps=eps),
        "mean_ratio": _masked_mean(ratio,active_mask,eps=eps),
        "mean_current_logprob": _masked_mean(current_logprobs,active_mask,eps=eps),
        "mean_old_logprob": _masked_mean(old_logprobs,active_mask,eps=eps),
        "mean_ref_logprob": _masked_mean(ref_logprobs,active_mask,eps=eps),
        "active_tokens": mx.sum(active_mask),
    }

    return loss,metrics


def grpo_loss(
        model,
        batch: dict[str,Any],
        clip_epsilon: float = 0.2,
        beta: float = 0.04,
):
    mx = _mx()
    input_ids = _ensure_array(batch["input_ids"])
    logits = get_logits(model(input_ids))
    return grpo_loss_from_logits(
        logits=logits,
        batch=batch,
        clip_epsilon=clip_epsilon,
        beta=beta,
    )
