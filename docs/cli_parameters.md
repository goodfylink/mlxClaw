# CLI 参数速查

本文档只解释 CLI 每个命令和每个参数代表什么。完整流程说明见 `docs/usage.md`。

## 参数传递规则

顶层格式：

```bash
python cli.py <command>
```

大多数子命令是对内部脚本的封装。如果要把参数传给内部脚本，需要在命令后加 `--`：

```bash
python cli.py chat -- --conversation-id demo
python cli.py train -- --iters 20
python cli.py scheduler -- --dry-run
```

`pipeline` 是顶层命令，参数直接写，不需要额外的 `--`：

```bash
python cli.py pipeline --train --eval --switch
```

## 顶层命令

```bash
python cli.py --help
```

| 命令 | 作用 |
| --- | --- |
| `config` | 打印当前加载的配置，`api_key` 等敏感字段会脱敏。 |
| `chat` | 启动普通对话，收集 trajectory，下一轮用户消息触发上一轮 PRM 打分。 |
| `auto-chat` | 一体化命令：对话、收集数据、后台自动训练、评估通过后热更新 adapter。 |
| `export` | 从 SQLite trajectory 数据库导出已 judged 的真实对话样本。 |
| `build-groups` | 给真实样本补隐藏候选回答，构造 GRPO group。 |
| `inspect-groups` | 打印 `grpo_groups.jsonl` 的可读预览。 |
| `expand` | 计算 group advantage，并展开成 `grpo_samples.jsonl`。 |
| `ref-logprobs` | 使用 base/ref model 给样本补 `ref_logprobs`。 |
| `prepare` | 校验最终 GRPO 样本字段、长度和 assistant-only mask。 |
| `train` | 执行真正的 GRPO LoRA 训练。 |
| `eval` | 对比 base / SFT LoRA / GRPO LoRA 的回答质量。 |
| `switch` | 修改 `current_adapter.txt`，切换默认线上 adapter。 |
| `scheduler` | 判断是否满足后台训练窗口，并可触发训练。 |
| `pipeline` | 串联数据准备、训练、评估和切换。 |

## `config`

```bash
python cli.py config
```

无参数。

输出当前实际加载的配置。配置来源：

1. 默认值。
2. `openclaw_config.json`。
3. `OPENCLAW_CONFIG=/path/to/config.json` 指定的配置文件。
4. `JUDGE_API_KEY`、`JUDGE_MODEL`、`JUDGE_BASE_URL` 等环境变量覆盖 judge 配置。

注意：不要把真实 API key 提交到版本库。推荐运行时使用：

```bash
JUDGE_API_KEY=... python cli.py auto-chat
```

## `chat`

```bash
python cli.py chat -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--conversation-id` | string | `chat.conversation_id` | 当前对话写入 trajectory 数据库时使用的会话 ID。相同 ID 会延续 pending turn；不同 ID 会分开记录。 |

对话内命令：

| 输入 | 含义 |
| --- | --- |
| `/switch <adapter>` | 当前进程热切 adapter；加载成功后后续回复使用新 adapter。 |
| `/h` / `/help` | 显示所有对话内命令。 |
| `/m` / `/mode` | 查看可用对话模式。 |
| `/m <name>` / `/mode <name>` | 切换对话模式，例如 `/m detailed`、`/m repair`。 |
| `/p` / `/params` | 查看当前生成参数。 |
| `/c` / `/context` | 查看上下文轮数。 |
| `/c 6` / `/context 6` | 不重启，临时修改带入最近 6 轮上下文。 |
| `/set temp 0.2` | 不重启，临时修改当前会话生成温度。 |
| `/set tokens 500` | 不重启，临时修改当前会话最大生成 token。 |
| `/r` / `/reset` | 清空临时生成参数，保留当前模式。 |
| `/s <adapter>` / `/switch <adapter>` | 当前进程热切 adapter。 |
| `exit` / `quit` / `/q` / `/exit` / `/quit` | 退出对话。 |

## `auto-chat`

```bash
python cli.py auto-chat -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--conversation-id` | string | `chat.conversation_id` | 当前对话写入 trajectory 数据库时使用的会话 ID。 |
| `--poll-seconds` | int | `scheduler.poll_seconds` | 后台线程每隔多少秒检查一次是否满足自动训练条件。 |
| `--no-auto-train` | flag | false | 禁用后台训练，只保留对话和 trajectory 收集。 |
| `--dry-run-train` | flag | false | 满足训练条件时只打印将执行的 pipeline 命令，不实际训练。 |
| `--force-switch` | flag | false | 自动训练后强制切换 adapter，跳过评估保护。生产环境通常不要开。 |
| `--print-decisions` | flag | false | 每次后台轮询都打印 scheduler 决策，包括样本数、训练窗口、阻塞原因。 |

对话内命令：

| 输入 | 含义 |
| --- | --- |
| `/train-now` | 立即做一次 scheduler 判断；如果满足条件则触发自动训练。 |
| `/h` / `/help` | 显示所有对话内命令。 |
| `/m` / `/mode` | 查看可用对话模式。 |
| `/m <name>` / `/mode <name>` | 切换对话模式，例如 `/m detailed`、`/m repair`。 |
| `/p` / `/params` | 查看当前生成参数。 |
| `/c` / `/context` | 查看上下文轮数。 |
| `/c 6` / `/context 6` | 不重启，临时修改带入最近 6 轮上下文。 |
| `/set temp 0.2` | 不重启，临时修改当前会话生成温度。 |
| `/set tokens 500` | 不重启，临时修改当前会话最大生成 token。 |
| `/r` / `/reset` | 清空临时生成参数，保留当前模式。 |
| `/s <adapter>` / `/switch <adapter>` | 手动热切 adapter。 |
| `/t` / `/train` | 立即检查并触发自动训练。 |
| `/tf` / `/train-force` | 强制训练一次，跳过训练窗口和 cooldown。用于手动验证链路。 |
| `/e` / `/eval` | 切换自动训练后是否执行 eval。也可用 `/e on` 或 `/e off`。 |
| `/force` | 切换自动训练后是否强制 switch。也可用 `/force on` 或 `/force off`。 |
| `/tp` / `/train-params` | 查看当前训练参数和 eval/switch 设置。 |
| `/ts iters 20` | 不重启，临时修改训练步数。 |
| `/ts lr 1e-6` | 不重启，临时修改训练学习率。 |
| `/q` / `/exit` | 退出。 |

自动训练成功路径：

```text
scheduler decision true
  -> pipeline --train --eval --switch
  -> switch current_adapter.txt
  -> 当前进程 reload_current_atomically
  -> 后续对话使用新 adapter
```

## `export`

```bash
python cli.py export -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--output` | path | `data_rl/conversation_samples.jsonl` | 导出的 judged 真实对话样本文件。 |
| `--limit` | int | `10000` | 最多导出多少条 judged 样本。 |
| `--allow-empty-overwrite` | flag | false | 如果当前没有 judged 样本，允许把输出文件覆盖成空文件。默认不开，避免误删已有训练数据。 |

## `build-groups`

```bash
python cli.py build-groups -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--input` | path | `data_rl/conversation_samples.jsonl` | 输入的真实对话样本。每条样本已有 next_state reward。 |
| `--output` | path | `data_rl/grpo_groups.jsonl` | 输出的 GRPO group 文件。 |
| `--hidden-candidates` | int | `3` | 每条真实样本额外生成多少条隐藏候选回答。 |
| `--max-new-tokens` | int | `200` | 生成隐藏候选回答时最多生成多少 token。 |
| `--hidden-temperature` | float | `0.8` | 生成隐藏候选回答时的采样温度。越高越发散。 |
| `--visible-temperature` | float | `0.3` | 当真实可见回答缺少有效 old logprobs 时，重算时使用的温度参数。训练记录的 policy logprob 仍来自原始模型分布。 |
| `--judge-votes` | int | `judge.votes` | direct judge 对隐藏候选评分时投票多少次。 |
| `--limit` | int | 无 | 只处理前 N 条样本，适合 smoke test。 |

输出文件里的每个 group 包含：

- 1 条真实展示给用户的回答，reward 来自 next_state PRM。
- N 条隐藏候选回答，reward 来自 direct judge。

## `inspect-groups`

```bash
python cli.py inspect-groups
```

无参数。

读取 `data_rl/grpo_groups.jsonl`，打印：

- group id
- 用户问题
- 候选是否真实可见
- reward
- reward 来源
- judge reason
- response 预览

## `expand`

```bash
python cli.py expand -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--input` | path | `data_rl/grpo_groups.jsonl` | 输入 group 文件。 |
| `--output` | path | `data_rl/grpo_samples.jsonl` | 输出展开后的 GRPO 样本。 |
| `--no-normalize` | flag | false | 默认 advantage 会除以 group std；开启后只用 `reward - group_mean`。 |

默认 advantage：

```text
advantage = (reward - group_reward_mean) / group_reward_std
```

如果 group 内 reward 方差为 0，则不会除以 std。

## `ref-logprobs`

```bash
python cli.py ref-logprobs -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--input` | path | `data_rl/grpo_samples.jsonl` | 已包含 advantage 的 GRPO 样本。 |
| `--output` | path | `data_rl/grpo_samples_with_ref.jsonl` | 补完 `ref_logprobs` 的最终训练样本。 |
| `--model` | string | `model.name` | 参考模型名称。通常是 base model。 |
| `--temperature` | float | `1.0` | 计算 ref logprobs 使用的温度。通常保持 1.0。 |
| `--limit` | int | 无 | 只处理前 N 条样本。 |
| `--force` | flag | false | 样本已有有效 `ref_logprobs` 时也强制重算。 |

## `prepare`

```bash
python cli.py prepare -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--input` | path | `data_rl/grpo_samples_with_ref.jsonl` | 最终 GRPO 训练样本。 |
| `--batch-size` | int | `2` | 预览 batch 时使用的 batch size。 |

校验内容：

- 必需字段存在。
- token id 是整数。
- `old_token_logprobs` 和 `ref_logprobs` 长度等于 `completion_token_ids`。
- `action_mask` 只覆盖 assistant response 区域，不训练 prompt 区域。

## `train`

```bash
python cli.py train -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--input` | path | `data_rl/grpo_samples_with_ref.jsonl` | 训练输入样本。 |
| `--adapter-path` | path | `training.adapter_path` | 训练完成后保存最新 adapter 的目录。 |
| `--checkpoint-dir` | path | `training.checkpoint_dir` | 周期性 checkpoint 保存目录。 |
| `--model` | string | `model.name` | MLX base model。 |
| `--init-adapter-path` | path | `current_adapter.txt` | 初始化旧策略 adapter。传参后使用指定 adapter；未传则读取 `current_adapter.txt`。 |
| `--no-init-adapter` | flag | false | 不加载旧 adapter，直接从 base 注入 LoRA 后训练。 |
| `--resume-checkpoint` | path | 无 | 从 checkpoint 继续训练。可传 checkpoint 目录或 `adapters.safetensors`。 |
| `--iters` | int | `training.iters` | 训练迭代步数。 |
| `--batch-size` | int | `training.batch_size` | 每次 optimizer update 使用多少条样本。 |
| `--learning-rate` | float | `training.learning_rate` | Adam 学习率。 |
| `--num-layers` | int | `4` | 将最后多少层 Linear 替换成 LoRA 层。 |
| `--rank` | int | `8` | LoRA rank。越大可训练容量越高，显存和参数更多。 |
| `--scale` | float | `20.0` | LoRA scale。影响 LoRA 分支输出幅度。 |
| `--dropout` | float | `0.0` | LoRA dropout。 |
| `--clip-epsilon` | float | `0.2` | GRPO clipped ratio 范围，ratio 会裁剪到 `[1-eps, 1+eps]`。 |
| `--beta` | float | `0.04` | reference KL penalty 权重。越大越约束不要偏离 base/ref model。 |
| `--report-every` | int | `training.report_every` | 每多少 step 打印 loss、KL、ratio 等指标。 |
| `--save-every` | int | `training.save_every` | 每多少 step 保存 checkpoint。0 表示不保存中间 checkpoint。 |
| `--seed` | int | `0` | MLX 随机种子。 |
| `--shuffle` | flag | `training.shuffle` | 是否 shuffle 训练样本。 |
| `--dry-run` | flag | false | 只加载模型和数据、计算一批 loss，不更新参数。 |

训练开始后重点检查：

```text
trainable parameter groups: 56
```

如果是 `0`，说明 LoRA 参数没有接入训练图。

## `eval`

```bash
python cli.py eval -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--eval-file` | path | `data/eval.jsonl` | 评估问题集。 |
| `--output` | path | `data_rl/eval_adapter_results.jsonl` | 每个 adapter、每个问题的详细结果。 |
| `--summary` | path | `data_rl/eval_adapter_summary.json` | 聚合后的 reward、confidence、ranking。 |
| `--model` | string | `model.name` | base model。 |
| `--adapter` | repeatable | 默认 base/lora_v3/grpo_lora_v1 | 要评估的 adapter。格式 `name=path`；特殊值 `base` 表示基础模型。 |
| `--max-tokens` | int | `200` | 每个问题最大生成 token 数。 |
| `--limit` | int | 无 | 只评估前 N 个问题。 |
| `--skip-judge` | flag | false | 不调用 judge，只生成答案并把 reward 记为 0。用于 smoke test。 |

示例：

```bash
python cli.py eval -- \
  --adapter base \
  --adapter lora_v3=adapters/lora_v3 \
  --adapter openclaw_lora=adapters/openclaw_lora
```

## `switch`

```bash
python cli.py switch -- <adapter> [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `adapter` | positional path/name | 必填 | adapter 路径，或 `adapters/` 目录下的名称，例如 `openclaw_lora`。 |
| `--absolute` | flag | false | 写入 `current_adapter.txt` 时使用绝对路径。默认尽量写相对项目根目录的路径。 |
| `--dry-run` | flag | false | 只打印将写入的值，不修改 `current_adapter.txt`。 |

会校验目标 adapter 目录必须包含：

- `adapter_config.json`
- `adapters.safetensors`

## `scheduler`

```bash
python cli.py scheduler -- [options]
```

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--sample-file` | path | `scheduler.sample_file` | 用于统计样本数的最终 GRPO 样本文件。 |
| `--min-samples` | int | `scheduler.min_samples` | 样本数至少达到多少才允许训练。 |
| `--sleep-start` | string | `scheduler.sleep_start` | 睡眠训练窗口开始时间，格式 `HH:MM`。 |
| `--sleep-end` | string | `scheduler.sleep_end` | 睡眠训练窗口结束时间，格式 `HH:MM`。支持跨天窗口。 |
| `--idle-threshold-minutes` | int | `scheduler.idle_threshold_minutes` | 用户空闲超过多少分钟后允许后台训练。 |
| `--calendar-command` | string | `scheduler.calendar_command` | 自定义会议检测命令。输出 true-like 值时允许训练。 |
| `--calendar-env-var` | string | `scheduler.calendar_env_var` | 会议检测环境变量名。变量为 true-like 值时允许训练。 |
| `--adapter-path` | path | `training.adapter_path` | scheduler 触发训练时保存最新 adapter 的目录。 |
| `--checkpoint-dir` | path | `training.checkpoint_dir` | scheduler 触发训练时保存 checkpoint 的目录。 |
| `--iters` | int | `training.iters` | scheduler 触发训练时的训练步数。 |
| `--batch-size` | int | `training.batch_size` | scheduler 触发训练时的 batch size。 |
| `--learning-rate` | float | `training.learning_rate` | scheduler 触发训练时的学习率。 |
| `--report-every` | int | `training.report_every` | 训练指标打印频率。 |
| `--save-every` | int | `training.save_every` | checkpoint 保存频率。 |
| `--shuffle` | flag | `training.shuffle` | 是否 shuffle 训练样本。 |
| `--dry-run` | flag | false | 只打印 scheduler 决策和训练命令，不实际训练。 |
| `--watch` | flag | false | 持续循环检查训练条件。 |
| `--poll-seconds` | int | `scheduler.poll_seconds` | `--watch` 模式下两次检查之间的间隔秒数。 |

训练需要同时满足：

1. `sample_count >= min_samples`
2. 当前处于睡眠窗口、空闲超过阈值、或会议状态中的任意一种

## `pipeline`

```bash
python cli.py pipeline [options]
```

注意：`pipeline` 不需要 `--` 分隔参数。

| 参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--train` | flag | false | 数据准备后执行 GRPO LoRA 训练。 |
| `--eval` | flag | false | 执行 adapter 评估。 |
| `--switch` | flag | false | 评估通过后切换 `current_adapter.txt`。 |
| `--force-switch` | flag | false | 跳过评估保护，强制切换。 |
| `--iters` | int | `training.iters` | pipeline 训练步数。 |
| `--batch-size` | int | `training.batch_size` | pipeline 训练 batch size。 |
| `--learning-rate` | float | `training.learning_rate` | pipeline 训练学习率。 |
| `--adapter-path` | path | `training.adapter_path` | pipeline 训练输出和候选切换 adapter 目录。 |
| `--checkpoint-dir` | path | `training.checkpoint_dir` | pipeline checkpoint 目录。 |

pipeline 固定先执行：

```text
export -> build-groups -> expand -> ref-logprobs -> prepare
```

然后按参数决定是否：

```text
train -> eval -> switch
```
