# OpenClaw GRPO LoRA 使用文档

本文档说明如何通过 CLI 运行完整流程，以及每个 CLI 参数和配置文件字段的含义。

只看每个 CLI 参数代表什么，可以直接看 `docs/cli_parameters.md`。

## 1. 快速开始

项目根目录下运行：

```bash
python cli.py config
python cli.py chat
python cli.py auto-chat
python cli.py pipeline --train --eval --switch
```

如果需要把参数传给具体脚本，使用 `--` 分隔：

```bash
python cli.py train -- --iters 20 --batch-size 1
python cli.py scheduler -- --dry-run --idle-threshold-minutes 60
python cli.py chat -- --conversation-id my_conversation
```

CLI 默认读取项目根目录的 `openclaw_config.json`。该文件支持 `//` 和 `/* ... */` 注释。也可以指定另一份配置：

```bash
OPENCLAW_CONFIG=/path/to/openclaw_config.json python cli.py scheduler -- --dry-run
```

环境变量 `JUDGE_API_KEY`、`JUDGE_MODEL`、`JUDGE_BASE_URL` 会覆盖配置文件里的 judge 设置。

## 2. 业务流程

完整链路：

```text
chat
  -> 下一轮用户消息触发 PRM next_state 打分
  -> export 导出 judged 真实样本
  -> build-groups 为真实样本补隐藏候选回答
  -> expand 计算 group advantage 并展开为 grpo_samples.jsonl
  -> ref-logprobs 补参考模型 logprobs
  -> prepare 校验训练样本字段和 mask
  -> train 执行 GRPO LoRA 训练
  -> eval 对比 base / SFT LoRA / GRPO LoRA
  -> switch 评估通过后切换 current_adapter.txt
```

推荐的一条命令：

```bash
python cli.py pipeline --train --eval --switch
```

`pipeline --switch` 默认要求先执行 `--eval`，并且候选 adapter 在评估 ranking 中排第一才会写入 `current_adapter.txt`。如果要跳过这个保护，需要显式加：

```bash
python cli.py pipeline --train --switch --force-switch
```

## 3. 顶层 CLI

入口文件是 `cli.py`。

```bash
python cli.py <command> [command args]
```

可用 command：

| command | 含义 |
| --- | --- |
| `config` | 打印当前加载的配置，敏感字段脱敏。 |
| `chat` | 启动本地对话；记录 trajectory，并在下一轮用户消息到来时对上一轮 assistant 回复打分。 |
| `auto-chat` | 启动本地对话，同时在后台按 scheduler 条件自动跑 pipeline、评估、切换并热更新当前推理 adapter。 |
| `export` | 从 trajectory 数据库导出已打分真实对话样本。 |
| `build-groups` | 给真实样本补隐藏候选回答，构造 GRPO group。 |
| `inspect-groups` | 预览 `grpo_groups.jsonl`。 |
| `expand` | 计算 group advantage，展开为 `grpo_samples.jsonl`。 |
| `ref-logprobs` | 使用参考模型补 `ref_logprobs`。 |
| `prepare` | 加载 GRPO 样本并校验字段、batch、assistant-only mask。 |
| `train` | 执行真正的 GRPO LoRA 训练。 |
| `eval` | 自动对比 base / LoRA / GRPO adapter。 |
| `switch` | 写入 `current_adapter.txt`，切换默认线上 adapter。 |
| `scheduler` | 根据 batch、睡眠时间、空闲时间、会议状态决定是否后台训练。 |
| `pipeline` | 串联 `export -> build-groups -> expand -> ref-logprobs -> prepare`，并可选训练、评估、切换。 |

## 4. `pipeline` 参数

```bash
python cli.py pipeline [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--train` | false | 数据准备完成后执行 GRPO LoRA 训练。 |
| `--eval` | false | 训练或数据准备后执行 adapter 评估。 |
| `--switch` | false | 评估通过后切换 `current_adapter.txt` 到候选 adapter。 |
| `--force-switch` | false | 跳过“必须评估且候选排名第一”的保护，强制切换。谨慎使用。 |
| `--iters` | `training.iters` | 训练迭代步数。 |
| `--batch-size` | `training.batch_size` | 训练 batch size。 |
| `--learning-rate` | `training.learning_rate` | Adam 学习率。 |
| `--adapter-path` | `training.adapter_path` | 训练完成后保存最新 adapter 的目录，也是评估和切换的候选目录。 |
| `--checkpoint-dir` | `training.checkpoint_dir` | 周期性 checkpoint 保存目录。 |

示例：

```bash
python cli.py pipeline --train --eval --switch \
  --adapter-path adapters/openclaw_lora \
  --checkpoint-dir adapters/openclaw_lora_checkpoints \
  --iters 20
```

## 5. `chat` 参数

```bash
python cli.py chat -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--conversation-id` | `chat.conversation_id` | 写入 trajectory 数据库的会话 ID。不同 ID 会分开记录 pending/judged turn。 |

对话中可用命令：

| 输入 | 含义 |
| --- | --- |
| `/h` | 显示所有对话内命令和短别名。 |
| `/m` | 查看可用模式。 |
| `/m detailed` | 切换模式，不需要重启。 |
| `/p` | 查看当前生成参数。 |
| `/c` | 查看上下文轮数。 |
| `/c 6` | 临时修改上下文轮数。 |
| `/set temp 0.2` | 临时修改当前会话生成温度。 |
| `/set tokens 500` | 临时修改当前会话最大生成 token。 |
| `/s adapters/openclaw_lora` | 热切当前推理 adapter。 |
| `/r` | 清空临时生成参数。 |
| `exit`、`quit`、`/q`、`/exit`、`/quit` | 退出对话。 |

注意：第一轮用户消息只会生成并保存 pending turn；第二轮用户消息到来时，才会把第二轮消息作为上一轮 assistant 回复的 next_state，触发 PRM 打分。

## 6. `auto-chat` 参数

```bash
python cli.py auto-chat -- [options]
```

`auto-chat` 是“对话 + 收集训练数据 + 自动化训练 + 自动热更新”的一体化命令。它会：

- 正常进行本地对话，并把 assistant 回复保存为 pending turn。
- 下一轮用户消息到来时，对上一轮 assistant 回复触发 PRM next_state 打分。
- 后台按 `scheduler` 配置轮询训练窗口。
- 满足训练条件时运行 `pipeline --train --eval --switch`。
- pipeline 成功且评估通过后，当前进程调用 `reload_current_atomically`，把新的 adapter 热加载进当前 sampling client。
- 如果训练失败、评估不通过、保存 adapter 失败或热加载超时，继续使用旧 sampling client。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--conversation-id` | `chat.conversation_id` | 写入 trajectory 数据库的会话 ID。 |
| `--poll-seconds` | `scheduler.poll_seconds` | 后台自动训练检查间隔。 |
| `--no-auto-train` | false | 只对话和收集数据，不启动后台训练线程。 |
| `--dry-run-train` | false | 满足训练条件时只打印 pipeline 命令，不实际训练。 |
| `--force-switch` | false | 自动训练后强制切换 adapter，跳过评估保护。谨慎使用。 |
| `--print-decisions` | false | 每次后台轮询时打印 scheduler 决策。 |

对话中可用额外命令：

| 输入 | 含义 |
| --- | --- |
| `/h` | 显示所有对话内命令和短别名。 |
| `/m` | 查看可用模式。 |
| `/m detailed` | 切换模式，不需要重启。 |
| `/p` | 查看当前生成参数。 |
| `/c` | 查看上下文轮数。 |
| `/c 6` | 临时修改上下文轮数。 |
| `/set temp 0.2` | 临时修改当前会话生成温度。 |
| `/set tokens 500` | 临时修改当前会话最大生成 token。 |
| `/s adapters/openclaw_lora` | 手动热切 adapter。 |
| `/t` | 立即检查 scheduler 条件；满足窗口时触发自动训练。 |
| `/tf` | 强制训练一次，跳过训练窗口和 cooldown。 |
| `/e on` / `/e off` | 控制自动训练后是否先 eval。 |
| `/force on` / `/force off` | 控制自动训练后是否强制 switch。 |
| `/tp` | 查看当前训练参数和 eval/switch 设置。 |
| `/ts iters 20` | 临时修改训练步数。 |
| `/ts lr 1e-6` | 临时修改训练学习率。 |
| `/r` | 清空临时生成参数。 |
| `/exit` | 退出。 |

示例：

```bash
python cli.py auto-chat
python cli.py auto-chat -- --poll-seconds 60 --print-decisions
python cli.py auto-chat -- --dry-run-train
```

## 7. `export` 参数

```bash
python cli.py export -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--output` | `data_rl/conversation_samples.jsonl` | 导出的真实 judged 样本 JSONL。 |
| `--limit` | `10000` | 最多导出的样本数。 |
| `--allow-empty-overwrite` | false | 允许没有 judged 样本时覆盖已有输出为空文件。默认会保护已有训练样本。 |

## 8. `build-groups` 参数

```bash
python cli.py build-groups -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--input` | `data_rl/conversation_samples.jsonl` | 真实 next_state reward 样本。 |
| `--output` | `data_rl/grpo_groups.jsonl` | 输出 GRPO group 文件。 |
| `--hidden-candidates` | `3` | 每个真实样本额外生成多少个隐藏候选回答。 |
| `--max-new-tokens` | `200` | 隐藏候选回答最大生成 token 数。 |
| `--hidden-temperature` | `0.8` | 生成隐藏候选回答的采样温度。 |
| `--visible-temperature` | `0.3` | 当真实展示回答缺少有效 old logprobs 时，重算可见回答 logprobs 使用的温度。当前实现记录训练 logprob 时会使用模型原始 policy 分布。 |
| `--judge-votes` | `judge.votes` | direct judge 多票评分次数。 |
| `--limit` | 无 | 只处理前 N 条真实样本，常用于 smoke test。 |

## 9. `inspect-groups` 参数

```bash
python cli.py inspect-groups
```

当前无参数。默认读取 `data_rl/grpo_groups.jsonl`，打印 group、候选、reward、reason 和 response 预览。

## 10. `expand` 参数

```bash
python cli.py expand -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--input` | `data_rl/grpo_groups.jsonl` | 输入 group 文件。 |
| `--output` | `data_rl/grpo_samples.jsonl` | 输出展开后的训练样本。 |
| `--no-normalize` | false | 默认 advantage = `(reward - group_mean) / group_std`；启用后只使用 `reward - group_mean`。 |

## 11. `ref-logprobs` 参数

```bash
python cli.py ref-logprobs -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--input` | `data_rl/grpo_samples.jsonl` | 已展开、已包含 advantage 的 GRPO 样本。 |
| `--output` | `data_rl/grpo_samples_with_ref.jsonl` | 补完 `ref_logprobs` 后的最终训练输入。 |
| `--model` | `model.name` | 参考模型名称；通常是 base model。 |
| `--temperature` | `1.0` | 计算 ref logprobs 时使用的温度。通常保持 1.0。 |
| `--limit` | 无 | 只处理前 N 条样本。 |
| `--force` | false | 即使样本已有有效 `ref_logprobs`，也重新计算。 |

## 12. `prepare` 参数

```bash
python cli.py prepare -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--input` | `data_rl/grpo_samples_with_ref.jsonl` | 最终 GRPO 训练样本。 |
| `--batch-size` | `2` | 预览 batch size。 |

该命令会校验：

- 必需字段是否存在。
- `completion_token_ids`、`old_token_logprobs`、`ref_logprobs` 长度是否一致。
- `action_mask` 是否只覆盖 assistant completion 区域。

## 13. `train` 参数

```bash
python cli.py train -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--input` | `data_rl/grpo_samples_with_ref.jsonl` | 训练样本。 |
| `--adapter-path` | `training.adapter_path` | 训练完成后保存最新 adapter 的目录。 |
| `--checkpoint-dir` | `training.checkpoint_dir` | 周期性 checkpoint 目录。 |
| `--model` | `model.name` | base model 名称。 |
| `--init-adapter-path` | 无 | 初始化旧策略 adapter。未传时默认读取 `current_adapter.txt`。 |
| `--no-init-adapter` | false | 不从旧 adapter 初始化，直接从 base 注入 LoRA 后训练。 |
| `--resume-checkpoint` | 无 | 从 checkpoint 继续训练。可传 checkpoint 目录或 `adapters.safetensors`。 |
| `--iters` | `training.iters` | 训练迭代步数。 |
| `--batch-size` | `training.batch_size` | 训练 batch size。 |
| `--learning-rate` | `training.learning_rate` | Adam 学习率。 |
| `--num-layers` | `4` | 将最后多少层 Linear 替换为 LoRA 层。 |
| `--rank` | `8` | LoRA rank。 |
| `--scale` | `20.0` | LoRA scale。 |
| `--dropout` | `0.0` | LoRA dropout。 |
| `--clip-epsilon` | `0.2` | GRPO/PPO-style clipped objective 的 ratio 裁剪范围。 |
| `--beta` | `0.04` | reference KL penalty 权重。 |
| `--report-every` | `training.report_every` | 每多少 step 打印一次 loss/ratio/KL 等指标。 |
| `--save-every` | `training.save_every` | 每多少 step 保存一次 checkpoint。0 表示不保存中间 checkpoint。 |
| `--seed` | `0` | MLX 随机种子。 |
| `--shuffle` | `training.shuffle` | 是否 shuffle 样本。 |
| `--dry-run` | false | 只加载数据和模型、计算一批 loss，不更新参数。 |

训练启动后应关注：

```text
trainable parameter groups: 56
```

如果是 `0`，说明 LoRA 参数没有接入训练图，不能继续训练。

## 14. `eval` 参数

```bash
python cli.py eval -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--eval-file` | `data/eval.jsonl` | 评估问题集。 |
| `--output` | `data_rl/eval_adapter_results.jsonl` | 逐题结果输出。 |
| `--summary` | `data_rl/eval_adapter_summary.json` | 汇总结果输出。 |
| `--model` | `model.name` | base model。 |
| `--adapter` | 默认 base、`adapters/lora_v3`、`adapters/grpo_lora_v1` | 要评估的 adapter。可重复传。格式 `name=path`；特殊值 `base` 表示基础模型。 |
| `--max-tokens` | `200` | 每题最大生成 token 数。 |
| `--limit` | 无 | 只评估前 N 题。 |
| `--skip-judge` | false | 跳过 judge，只生成答案并把 reward 记为 0。用于链路 smoke test。 |

示例：

```bash
python cli.py eval -- \
  --adapter base \
  --adapter lora_v3=adapters/lora_v3 \
  --adapter openclaw_lora=adapters/openclaw_lora
```

## 15. `switch` 参数

```bash
python cli.py switch -- <adapter> [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `adapter` | 必填 | adapter 路径，或 `adapters/` 下的版本名，例如 `openclaw_lora`。 |
| `--absolute` | false | 写入 `current_adapter.txt` 时使用绝对路径。默认尽量写相对项目根目录的路径。 |
| `--dry-run` | false | 只打印将写入的值，不修改 `current_adapter.txt`。 |

该命令会校验 adapter 目录必须包含：

- `adapter_config.json`
- `adapters.safetensors`

## 16. `scheduler` 参数

```bash
python cli.py scheduler -- [options]
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--sample-file` | `scheduler.sample_file` | 用来判断 batch 是否满的样本文件。 |
| `--min-samples` | `scheduler.min_samples` | 至少多少条样本才允许训练。 |
| `--sleep-start` | `scheduler.sleep_start` | 睡眠训练窗口开始时间，格式 `HH:MM`。 |
| `--sleep-end` | `scheduler.sleep_end` | 睡眠训练窗口结束时间，格式 `HH:MM`。支持跨天窗口，例如 `23:00` 到 `07:00`。 |
| `--idle-threshold-minutes` | `scheduler.idle_threshold_minutes` | 用户空闲超过多少分钟后允许后台训练。 |
| `--calendar-command` | `scheduler.calendar_command` | 可选命令。返回 `1/true/yes/on/meeting` 且退出码为 0 时视为正在会议中，允许训练。 |
| `--calendar-env-var` | `scheduler.calendar_env_var` | 用于判断会议状态的环境变量名。该变量为 `1/true/yes/on` 时视为正在会议中。 |
| `--adapter-path` | `training.adapter_path` | 训练输出 adapter 目录。 |
| `--checkpoint-dir` | `training.checkpoint_dir` | checkpoint 输出目录。 |
| `--iters` | `training.iters` | scheduler 触发训练时的训练步数。 |
| `--batch-size` | `training.batch_size` | scheduler 触发训练时的 batch size。 |
| `--learning-rate` | `training.learning_rate` | scheduler 触发训练时的学习率。 |
| `--report-every` | `training.report_every` | 打印训练指标频率。 |
| `--save-every` | `training.save_every` | 保存 checkpoint 频率。 |
| `--shuffle` | `training.shuffle` | 是否 shuffle 样本。 |
| `--dry-run` | false | 只打印决策和训练命令，不实际训练。 |
| `--watch` | false | 循环检查是否满足训练窗口。 |
| `--poll-seconds` | `scheduler.poll_seconds` | `--watch` 模式下每隔多少秒检查一次。 |

后台训练触发条件：

- 样本数 `sample_count >= min_samples`。
- 同时满足以下任一训练窗口：
  - 当前时间在 `sleep_start` 到 `sleep_end` 之间。
  - macOS idle time 超过 `idle_threshold_minutes`。
  - 日历环境变量或命令显示正在会议中。

示例：

```bash
python cli.py scheduler -- --dry-run
python cli.py scheduler -- --watch
python cli.py scheduler -- --idle-threshold-minutes 60 --dry-run
```

## 17. 配置文件

默认配置文件是：

```text
openclaw_config.json
```

该文件支持注释，因此可以直接保留 `//` 和 `/* ... */` 说明文字。

可以通过环境变量覆盖配置文件路径：

```bash
OPENCLAW_CONFIG=/path/to/openclaw_config.json python cli.py config
```

配置文件会和代码默认值深度合并；只写需要改的字段即可。

### `model`

| 字段 | 含义 |
| --- | --- |
| `model.name` | MLX 加载的 base model 名称。训练、推理、ref logprobs、评估默认都使用它。 |

### `judge`

| 字段 | 含义 |
| --- | --- |
| `judge.base_url` | OpenAI-compatible judge API base URL。 |
| `judge.api_key` | judge API key。也可用环境变量 `JUDGE_API_KEY` 覆盖。 |
| `judge.model` | judge 模型名，例如 `gpt-4.1-mini`。也可用环境变量 `JUDGE_MODEL` 覆盖。 |
| `judge.votes` | PRM 和 hidden candidate direct judge 默认投票次数。建议为奇数，例如 3。 |
| `judge.temperature` | judge 调用温度。多票评分时可略高于 0，以降低单次误判影响。 |
| `judge.request_timeout_seconds` | judge HTTP 请求超时时间。 |

环境变量覆盖优先级高于配置文件：

```bash
JUDGE_BASE_URL=...
JUDGE_API_KEY=...
JUDGE_MODEL=...
```

### `chat`

| 字段 | 含义 |
| --- | --- |
| `chat.conversation_id` | 默认对话 ID。用于 trajectory 数据库存储。 |
| `chat.default_mode` | 默认对话模式。对话中可用 `/mode` 查看，用 `/mode detailed` 切换。 |
| `chat.context_turns` | 生成下一轮回答时带入最近多少轮 user/assistant 历史，用于理解“那/它/上面”等指代。 |
| `chat.max_new_tokens` | 对话生成最大 token 数。 |
| `chat.temperature` | 对话采样温度。 |
| `chat.system_prompt` | 对话 system prompt。建议明确要求准确、具体、不要重复。 |
| `chat.repeat_ngram_size` | 重复停止检测的 token n-gram 长度。0 表示关闭。 |
| `chat.max_repeated_ngram_count` | 同一个 n-gram 出现多少次后提前停止生成。 |
| `chat.min_tokens_before_repeat_check` | 至少生成多少 completion token 后才开始检测重复，避免短回答误停。 |
| `chat.modes` | 可在对话中切换的模式集合。每个模式可以覆盖 `system_prompt`、`temperature`、`max_new_tokens` 等字段。 |

### `scheduler`

| 字段 | 含义 |
| --- | --- |
| `scheduler.sample_file` | scheduler 判断 batch 是否满时统计的样本文件。 |
| `scheduler.min_samples` | 训练至少需要的样本数。 |
| `scheduler.sleep_start` | 睡眠训练窗口开始时间。 |
| `scheduler.sleep_end` | 睡眠训练窗口结束时间。 |
| `scheduler.idle_threshold_minutes` | 用户空闲超过多少分钟后允许后台训练。 |
| `scheduler.calendar_command` | 可选会议检测命令。 |
| `scheduler.calendar_env_var` | 可选会议检测环境变量名。 |
| `scheduler.poll_seconds` | watch 模式轮询间隔。 |

如果想“60 分钟未使用后后台训练”，改为：

```json
{
  "scheduler": {
    "idle_threshold_minutes": 60
  }
}
```

### `training`

| 字段 | 含义 |
| --- | --- |
| `training.adapter_path` | 最新训练 adapter 的保存目录。 |
| `training.checkpoint_dir` | 历史 checkpoint 保存目录。 |
| `training.iters` | 默认训练步数。 |
| `training.batch_size` | 默认训练 batch size。 |
| `training.learning_rate` | 默认学习率。 |
| `training.report_every` | 每多少步打印训练指标。 |
| `training.save_every` | 每多少步保存 checkpoint。 |
| `training.shuffle` | 默认是否 shuffle 训练样本。 |

### `auto_training`

| 字段 | 含义 |
| --- | --- |
| `auto_training.enabled` | 是否启用 `auto-chat` 的后台自动训练。 |
| `auto_training.eval_before_switch` | 自动训练后是否先评估，并要求候选 adapter 排名第一才切换。 |
| `auto_training.force_switch` | 是否跳过评估保护强制切换。生产使用建议保持 false。 |
| `auto_training.hot_reload_timeout_seconds` | 训练成功后，当前对话进程热加载新 adapter 的超时时间。 |
| `auto_training.cooldown_seconds` | 两次自动训练之间的最短间隔，避免对同一批样本反复训练。 |

## 18. 推荐日常用法

### 只聊天并积累数据

```bash
python cli.py chat
```

### 对话、收集、后台训练、自动热更新一体化

```bash
python cli.py auto-chat
```

### 手动跑完整训练，不切换线上 adapter

```bash
python cli.py pipeline --train --eval
```

### 评估通过后自动切换线上 adapter

```bash
python cli.py pipeline --train --eval --switch
```

### 后台训练，由 scheduler 决定窗口

```bash
python cli.py scheduler -- --watch
```

### 检查当前配置

```bash
python cli.py config
```
