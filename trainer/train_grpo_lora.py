import argparse
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from policy.model_manager import MODEL_NAME
from trainer.grpo_dataset import DEFAULT_INPUT_FILE, GRPODataset, to_mlx_batch
from trainer.grpo_loss import grpo_loss
from runtime_config import load_config, resolve_project_path
from trainer.data_quality import (
    QualityThresholds,
    latest_skill_generation,
    load_thresholds,
    read_jsonl,
    validate_quality,
)


TRAINING_CONFIG = load_config()["training"]
SKILLS_CONFIG = load_config().get("skills",{})
QUALITY_GUARD_ENABLED,QUALITY_THRESHOLDS = load_thresholds(load_config())
DEFAULT_OUTPUT_DIR = resolve_project_path(
    TRAINING_CONFIG.get("adapter_path","adapters/openclaw_lora")
)
DEFAULT_CHECKPOINT_DIR = resolve_project_path(
    TRAINING_CONFIG.get("checkpoint_dir","adapters/openclaw_lora_checkpoints")
)
CURRENT_ADAPTER_FILE = ROOT_DIR / "current_adapter.txt"


def resolve_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else ROOT_DIR / path


def read_current_adapter() -> Path | None:
    if not CURRENT_ADAPTER_FILE.exists():
        return None

    value = CURRENT_ADAPTER_FILE.read_text(encoding="utf-8").strip()
    if not value or value == "base":
        return None

    raw_path = Path(value).expanduser()
    candidates = [raw_path,ROOT_DIR / raw_path]
    if value.startswith("../"):
        candidates.append(ROOT_DIR / value[3:])

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return raw_path


def adapter_config(args,init_adapter_path: Path | None) -> dict:
    return {
        "adapter_path": str(args.adapter_path),
        "base_adapter_path": str(init_adapter_path) if init_adapter_path else None,
        "batch_size": args.batch_size,
        "beta": args.beta,
        "clip_epsilon": args.clip_epsilon,
        "data": str(args.input),
        "fine_tune_type": "lora",
        "grad_accumulation_steps": 1,
        "iters": args.iters,
        "learning_rate": args.learning_rate,
        "lora_parameters": {
            "rank": args.rank,
            "dropout": args.dropout,
            "scale": args.scale,
        },
        "model": args.model,
        "num_layers": args.num_layers,
        "optimizer": "adam",
        "rl_algorithm": "grpo",
        "save_every": args.save_every,
        "seed": args.seed,
        "checkpoint_dir": str(args.checkpoint_dir),
    }


def adapter_weights(model):
    from mlx.utils import tree_flatten

    return dict(tree_flatten(model.trainable_parameters()))


def save_adapter(model,args):
    import mlx.core as mx

    args.adapter_path.mkdir(parents=True,exist_ok=True)
    weights = adapter_weights(model)

    final_file = args.adapter_path / "adapters.safetensors"
    mx.save_safetensors(str(final_file),weights)
    print(f"Saved latest adapter weights to {final_file}",flush=True)


def save_checkpoint(model,args,iteration: int):
    import mlx.core as mx
    from mlx_lm.utils import save_config

    checkpoint_path = args.checkpoint_dir / f"step_{iteration:04d}"
    checkpoint_path.mkdir(parents=True,exist_ok=True)

    mx.save_safetensors(
        str(checkpoint_path / "adapters.safetensors"),
        adapter_weights(model),
    )
    config = adapter_config(args,args.init_adapter_resolved)
    config["adapter_path"] = str(checkpoint_path)
    save_config(config,checkpoint_path / "adapter_config.json")
    print(f"Iter {iteration}: saved checkpoint {checkpoint_path}",flush=True)


def save_adapter_and_hot_swap(
        model,
        args,
        model_manager,
        timeout_seconds: float = 120,
        persist: bool = True,
):
    """
    服务端集成用：先保存最新 adapter，再构造新 sampling client。
    只有新 client 构造成功时，model_manager 才会切到新 adapter。
    """
    save_adapter(model,args)
    return model_manager.hot_swap_adapter(
        args.adapter_path,
        timeout_seconds=timeout_seconds,
        persist=persist,
    )


def trainable_parameter_group_count(model) -> int:
    from mlx.utils import tree_flatten

    return len(tree_flatten(model.trainable_parameters()))


def build_model(args,init_adapter_path: Path | None):
    from mlx_lm.utils import load
    from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters

    print(f"Loading base model: {args.model}",flush=True)
    model, tokenizer = load(args.model)

    model.freeze()
    lora_parameters = {
        "rank": args.rank,
        "dropout": args.dropout,
        "scale": args.scale,
    }
    linear_to_lora_layers(
        model,
        args.num_layers,
        lora_parameters,
        use_dora=False,
    )

    if init_adapter_path is not None:
        adapter_file = init_adapter_path
        if init_adapter_path.is_dir():
            adapter_file = init_adapter_path / "adapters.safetensors"
        if not adapter_file.exists():
            raise FileNotFoundError(f"找不到初始 adapter 权重: {adapter_file}")
        print(f"Loading initial adapter weights: {adapter_file}",flush=True)
        model.load_weights(str(adapter_file),strict=False)

    trainable_groups = trainable_parameter_group_count(model)
    print(f"trainable parameter groups: {trainable_groups}",flush=True)
    if trainable_groups == 0:
        raise RuntimeError(
            "trainable parameter groups: 0。LoRA 参数没有接入训练图；"
            "需要使用 LoRA 注入式加载，而不是推理式 adapter_path 加载。"
        )

    print_trainable_parameters(model)
    model.train()
    return model, tokenizer


def tokenizer_pad_id(tokenizer) -> int:
    for name in ["pad_token_id","eos_token_id"]:
        value = getattr(tokenizer,name,None)
        if isinstance(value,int):
            return value
    return 0


def forward_backward_async(loss_value_and_grad,batch):
    """
    计算 GRPO loss 和 LoRA adapter 参数梯度。
    nn.value_and_grad 只针对 model.trainable_parameters() 求梯度。
    """
    return loss_value_and_grad(batch)


def optim_step_async(optimizer,model,grads):
    """
    用 Adam 更新 LoRA adapter 参数；base model 已 freeze，不在梯度树中。
    """
    optimizer.update(model,grads)


def iter_train_batches(dataset: GRPODataset,args,pad_token_id: int):
    while True:
        yield from dataset.batches(
            batch_size=args.batch_size,
            shuffle=args.shuffle,
            seed=args.seed,
            pad_token_id=pad_token_id,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="真正执行 GRPO LoRA 训练。")
    parser.add_argument("--input",type=Path,default=DEFAULT_INPUT_FILE)
    parser.add_argument("--adapter-path",type=Path,default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint-dir",type=Path,default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--model",default=MODEL_NAME)
    parser.add_argument(
        "--init-adapter-path",
        type=Path,
        default=None,
        help="初始化旧策略 adapter。默认读取 current_adapter.txt；传空字符串可禁用。",
    )
    parser.add_argument("--no-init-adapter",action="store_true")
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="从 step_XXXX checkpoint 继续训练。可传 checkpoint 目录或 adapters.safetensors。",
    )

    parser.add_argument("--iters",type=int,default=int(TRAINING_CONFIG.get("iters",10)))
    parser.add_argument("--batch-size",type=int,default=int(TRAINING_CONFIG.get("batch_size",1)))
    parser.add_argument("--learning-rate",type=float,default=float(TRAINING_CONFIG.get("learning_rate",1e-6)))
    parser.add_argument("--num-layers",type=int,default=4)
    parser.add_argument("--rank",type=int,default=8)
    parser.add_argument("--scale",type=float,default=20.0)
    parser.add_argument("--dropout",type=float,default=0.0)
    parser.add_argument("--clip-epsilon",type=float,default=0.2)
    parser.add_argument("--beta",type=float,default=0.04)
    parser.add_argument("--report-every",type=int,default=int(TRAINING_CONFIG.get("report_every",1)))
    parser.add_argument("--save-every",type=int,default=int(TRAINING_CONFIG.get("save_every",10)))
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--shuffle",action="store_true",default=bool(TRAINING_CONFIG.get("shuffle",False)))
    parser.add_argument(
        "--skip-quality-guard",
        action="store_true",
        help="跳过训练前样本质量检查。",
    )
    parser.add_argument(
        "--min-effective-samples",
        type=int,
        default=QUALITY_THRESHOLDS.min_effective_samples,
    )
    parser.add_argument(
        "--min-positive-samples",
        type=int,
        default=QUALITY_THRESHOLDS.min_positive_samples,
    )
    parser.add_argument(
        "--min-negative-samples",
        type=int,
        default=QUALITY_THRESHOLDS.min_negative_samples,
    )
    parser.add_argument(
        "--min-active-tokens",
        type=int,
        default=QUALITY_THRESHOLDS.min_active_tokens,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只加载数据和模型、计算一批 loss，不更新参数。",
    )
    return parser.parse_args()


def check_training_quality(args):
    rows = read_jsonl(args.input)
    thresholds = QualityThresholds(
        min_effective_samples=args.min_effective_samples,
        min_positive_samples=args.min_positive_samples,
        min_negative_samples=args.min_negative_samples,
        min_active_tokens=args.min_active_tokens,
    )
    current_generation = (
        latest_skill_generation(rows)
        if bool(SKILLS_CONFIG.get("filter_stale_generations",True))
        else None
    )
    ok,failures,stats = validate_quality(
        rows,
        thresholds,
        current_skill_generation=current_generation,
    )
    print(
        "training data quality: "
        f"total={stats['total_samples']} "
        f"effective={stats['effective_samples']} "
        f"positive={stats['positive_samples']} "
        f"negative={stats['negative_samples']} "
        f"active_tokens={stats['active_tokens']} "
        f"excluded={stats['excluded_samples']} "
        f"stale_generation={stats['stale_generation_samples']} "
        f"skill_generation={stats['current_skill_generation']} "
        f"exclude_reasons={stats['exclude_reasons']}",
        flush=True,
    )
    if not ok:
        raise RuntimeError(
            "训练数据质量检查失败，拒绝训练："
            + "; ".join(failures)
            + "。可调整 training.quality_guard 或显式传入 --skip-quality-guard。"
        )


def main():
    args = parse_args()
    args.input = resolve_path(args.input)
    args.adapter_path = resolve_path(args.adapter_path)
    args.checkpoint_dir = resolve_path(args.checkpoint_dir)

    if args.resume_checkpoint is not None:
        init_adapter_path = resolve_path(args.resume_checkpoint)
    elif args.no_init_adapter:
        init_adapter_path = None
    elif args.init_adapter_path is not None:
        init_adapter_path = resolve_path(args.init_adapter_path)
    else:
        init_adapter_path = read_current_adapter()
    args.init_adapter_resolved = init_adapter_path

    if QUALITY_GUARD_ENABLED and not args.skip_quality_guard:
        check_training_quality(args)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.utils import save_config

    mx.random.seed(args.seed)
    if mx.metal.is_available():
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])

    dataset = GRPODataset(args.input)
    model, tokenizer = build_model(args,init_adapter_path)
    pad_token_id = tokenizer_pad_id(tokenizer)

    args.adapter_path.mkdir(parents=True,exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    save_config(adapter_config(args,init_adapter_path),args.adapter_path / "adapter_config.json")

    optimizer = optim.Adam(learning_rate=args.learning_rate)

    def loss_fn(batch):
        loss,_ = grpo_loss(
            model,
            batch,
            clip_epsilon=args.clip_epsilon,
            beta=args.beta,
        )
        return loss

    loss_value_and_grad = nn.value_and_grad(model,loss_fn)
    batches = iter_train_batches(dataset,args,pad_token_id)

    print(
        f"Starting GRPO LoRA training: samples={len(dataset)}, "
        f"iters={args.iters}, batch_size={args.batch_size}",
        flush=True,
    )
    print("Update target: LoRA adapter only; base model is frozen.",flush=True)

    for iteration in range(1,args.iters + 1):
        tic = time.perf_counter()
        batch = to_mlx_batch(next(batches))

        if args.dry_run:
            loss,metrics = grpo_loss(
                model,
                batch,
                clip_epsilon=args.clip_epsilon,
                beta=args.beta,
            )
            mx.eval(loss,*metrics.values())
            print_metrics(iteration,loss,metrics,args.learning_rate,time.perf_counter() - tic)
            print("Dry run complete; no parameters updated.",flush=True)
            return

        loss,grads = forward_backward_async(loss_value_and_grad,batch)
        optim_step_async(optimizer,model,grads)

        if iteration % args.report_every == 0 or iteration == args.iters:
            metric_loss,metrics = grpo_loss(
                model,
                batch,
                clip_epsilon=args.clip_epsilon,
                beta=args.beta,
            )
            mx.eval(model.state,optimizer.state,metric_loss,*metrics.values())
            print_metrics(
                iteration,
                metric_loss,
                metrics,
                optimizer.learning_rate.item(),
                time.perf_counter() - tic,
            )
        else:
            mx.eval(model.state,optimizer.state,loss)

        if args.save_every > 0 and iteration % args.save_every == 0:
            save_checkpoint(model,args,iteration=iteration)

    save_adapter(model,args)


def print_metrics(iteration,loss,metrics,learning_rate: float,elapsed: float):
    def scalar(value):
        return float(value.item())

    print(
        f"Iter {iteration}: "
        f"loss={scalar(loss):.4f} "
        f"policy={scalar(metrics['policy_loss']):.4f} "
        f"kl={scalar(metrics['kl_loss']):.4f} "
        f"ratio={scalar(metrics['mean_ratio']):.4f} "
        f"clip={scalar(metrics['clip_fraction']):.3f} "
        f"tokens={scalar(metrics['active_tokens']):.0f} "
        f"lr={learning_rate:.2e} "
        f"time={elapsed:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
