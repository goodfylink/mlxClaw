OpenClaw MLX LoRA/GRPO Demo
===========================

完整使用文档见：[docs/usage.md](docs/usage.md)

CLI 参数速查见：[docs/cli_parameters.md](docs/cli_parameters.md)

统一 CLI 入口：

```bash
python cli.py config
python cli.py chat -- --conversation-id local_cli_conversation
python cli.py auto-chat
python cli.py pipeline
python cli.py train -- --iters 10 --adapter-path adapters/openclaw_lora
python cli.py eval
python cli.py switch -- openclaw_lora
python cli.py scheduler -- --dry-run
```

启动时会自动读取项目根目录的 `openclaw_config.json`。该文件支持 `//` 和 `/* ... */` 注释。也可以用环境变量指定另一份配置：

```bash
OPENCLAW_CONFIG=/path/to/openclaw_config.json python cli.py scheduler -- --dry-run
```

常用配置项：

```json
{
  "judge": {
    "base_url": "https://api.quwenai.cn/v1",
    "api_key": "...",
    "model": "gpt-4.1-mini",
    "votes": 3,
    "temperature": 0.2
  },
  "scheduler": {
    "idle_threshold_minutes": 30,
    "sleep_start": "23:00",
    "sleep_end": "07:00",
    "min_samples": 16
  },
  "training": {
    "adapter_path": "adapters/openclaw_lora",
    "checkpoint_dir": "adapters/openclaw_lora_checkpoints",
    "iters": 10
  }
}
```

环境变量 `JUDGE_API_KEY`、`JUDGE_MODEL`、`JUDGE_BASE_URL` 仍然会覆盖配置文件里的 judge 设置。

全流程：

```bash
python cli.py pipeline --train --eval
```

评估通过后再切换线上 adapter：

```bash
python cli.py pipeline --train --eval --switch --adapter-path adapters/openclaw_lora
```

`pipeline --switch` 默认要求先 `--eval`，并且候选 adapter 在评估 ranking 中排第一才会写入
`current_adapter.txt`。如果要跳过评估保护，可以显式加 `--force-switch`。

分步流程：

```bash
python cli.py chat -- --conversation-id local_cli_conversation
python cli.py export
python cli.py build-groups
python cli.py expand
python cli.py ref-logprobs
python cli.py prepare
python cli.py train -- --adapter-path adapters/openclaw_lora --checkpoint-dir adapters/openclaw_lora_checkpoints
python cli.py eval
python cli.py switch -- openclaw_lora
```

`chat` 中可热切推理 adapter：

```text
/switch adapters/openclaw_lora
```

一个命令同时对话、收集数据、后台训练并热更新当前推理 adapter：

```bash
python cli.py auto-chat
```

`auto-chat` 会按 `scheduler.idle_threshold_minutes`、睡眠窗口、会议状态判断是否训练；训练成功并评估通过后，会 reload 当前进程的 sampling client。

`export` 默认会保护已有 `data_rl/conversation_samples.jsonl`：如果当前
trajectory 数据库里没有已打分样本，不会把现有训练样本覆盖成空文件。确实要覆盖时使用：

```bash
python cli.py export -- --allow-empty-overwrite
```
