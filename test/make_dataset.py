import json
import random
from pathlib import Path


DATA_DIR = Path("./data")
DATA_DIR.mkdir(exist_ok=True)

samples = [
    {
        "user": "什么是 LoRA？",
        "assistant": "LoRA 是一种低成本微调大模型的方法。它冻结基础模型参数，只训练少量新增的 adapter 参数，从而降低显存和训练成本。"
    },
    {
        "user": "LoRA 的核心思想是什么？",
        "assistant": "LoRA 的核心思想是不直接修改原始模型的大权重矩阵，而是增加两个小的低秩矩阵进行训练。这样可以用较少参数让模型适应新任务。"
    },
    {
        "user": "LoRA adapter 是什么？",
        "assistant": "LoRA adapter 是 LoRA 微调后保存的小型参数文件。它不能单独运行，必须和基础模型一起加载，才能得到微调后的效果。"
    },
    {
        "user": "为什么 LoRA adapter 不能单独运行？",
        "assistant": "因为 LoRA adapter 只保存了微调新增的小参数，并不包含完整模型权重。它必须依赖原始基础模型，组合后才能进行推理。"
    },
    {
        "user": "Base Model 和 LoRA adapter 的关系是什么？",
        "assistant": "Base Model 是原始基础模型，LoRA adapter 是微调得到的增量参数。推理时需要把基础模型和 adapter 一起加载。"
    },
    {
        "user": "SFT 是什么？",
        "assistant": "SFT 是监督微调，也就是用用户问题和标准答案训练模型，让模型学会按照指定格式、风格和任务要求回答。"
    },
    {
        "user": "SFT 训练需要什么数据？",
        "assistant": "SFT 需要成对的指令和答案数据。对于聊天模型，常见格式是 messages，其中包含 user 消息和 assistant 标准回答。"
    },
    {
        "user": "SFT 和 LoRA 是什么关系？",
        "assistant": "SFT 是训练方式，LoRA 是参数高效微调方法。SFT + LoRA 就是用标准答案训练模型，但只更新 LoRA adapter，不更新整个模型。"
    },
    {
        "user": "SFT + LoRA 适合做什么？",
        "assistant": "SFT + LoRA 适合训练固定回答格式、客服问答、工具调用 JSON、术语解释、代码风格和简单领域问答。"
    },
    {
        "user": "为什么本地微调推荐先做 SFT + LoRA？",
        "assistant": "因为 SFT + LoRA 实现简单、显存占用低、训练速度快，适合个人电脑先跑通完整微调流程。"
    },
    {
        "user": "QLoRA 是什么？",
        "assistant": "QLoRA 是量化版本的 LoRA 微调方法。它通常先把基础模型压缩到低比特精度，再训练 LoRA adapter，从而进一步降低显存占用。"
    },
    {
        "user": "LoRA 和 QLoRA 的区别是什么？",
        "assistant": "LoRA 主要是冻结基础模型并训练 adapter。QLoRA 在此基础上进一步量化基础模型，让训练更省显存，适合更大模型的低成本微调。"
    },
    {
        "user": "GRPO 是什么？",
        "assistant": "GRPO 是一种强化学习优化方法。它让模型对同一个问题生成多个回答，再根据奖励分数进行组内比较，强化高分回答。"
    },
    {
        "user": "GRPO 和 SFT 的区别是什么？",
        "assistant": "SFT 是让模型模仿标准答案，GRPO 是通过奖励函数判断回答好坏并优化模型。简单说，SFT 教模型怎么答，GRPO 奖励模型答得更好。"
    },
    {
        "user": "为什么 GRPO 前通常要先做 SFT？",
        "assistant": "因为 SFT 可以先让模型学会基本格式和任务要求。如果没有 SFT 冷启动，GRPO 阶段的模型可能生成混乱回答，奖励优化也不稳定。"
    },
    {
        "user": "reward function 是什么？",
        "assistant": "reward function 是奖励函数，用来给模型生成的回答打分。分数越高，说明回答越符合任务目标，训练时模型会更倾向于生成这类回答。"
    },
    {
        "user": "PRM 是什么？",
        "assistant": "PRM 可以理解为过程奖励模型，用来评估模型推理过程或回答质量。在简单实验中，也可以先用 Judge Prompt 给回答打分。"
    },
    {
        "user": "LLM-as-a-Judge 是什么？",
        "assistant": "LLM-as-a-Judge 是用另一个语言模型充当评审员，对模型回答进行评分。它常用于自动评估、奖励打分和强化学习数据筛选。"
    },
    {
        "user": "KL 惩罚是什么？",
        "assistant": "KL 惩罚用于限制训练后的模型不要偏离参考模型太远。在 RL 微调中，它可以防止模型为了追求奖励而变得不稳定或胡乱输出。"
    },
    {
        "user": "为什么 RL 微调需要 KL 惩罚？",
        "assistant": "因为奖励函数可能不完美，模型可能钻奖励漏洞。KL 惩罚可以约束模型保持接近原模型，降低训练崩坏的风险。"
    },
    {
        "user": "什么是 adapter 版本管理？",
        "assistant": "adapter 版本管理就是把每次训练得到的 LoRA adapter 分成不同版本保存，例如 lora_v1、lora_v2。这样可以对比效果，也可以在效果变差时回滚。"
    },
    {
        "user": "为什么不要直接覆盖旧的 LoRA adapter？",
        "assistant": "因为新训练的 adapter 不一定更好。如果直接覆盖旧版本，出现效果变差时很难回滚，所以建议每次训练保存成新的版本目录。"
    },
    {
        "user": "Mac 上本地微调推荐什么工具？",
        "assistant": "Mac 上本地微调推荐使用 MLX-LM。它适合 Apple Silicon，可以运行和微调小模型，并且能直接使用 Hugging Face Hub 上的模型。"
    },
    {
        "user": "MLX-LM 是什么？",
        "assistant": "MLX-LM 是基于 Apple MLX 框架的大语言模型工具，支持在 Apple Silicon 上进行模型推理、LoRA 微调和量化模型使用。"
    },
    {
        "user": "Hugging Face Hub 在本地微调中负责什么？",
        "assistant": "Hugging Face Hub 主要负责提供模型和数据集。使用 MLX-LM 时，可以直接通过模型名称从 Hugging Face Hub 下载适配的模型。"
    },
    {
        "user": "为什么 MacBook Air M4 16GB 适合先用 1.5B 模型？",
        "assistant": "因为 1.5B 模型体积较小，配合 4bit 量化和 LoRA 微调，内存占用较低，适合在 MacBook Air M4 16GB 上跑通训练流程。"
    },
    {
        "user": "1.5B 模型本地微调需要多少数据？",
        "assistant": "跑通流程可以用 20 到 50 条数据，想看到初步效果建议 100 到 300 条，高质量效果通常需要 500 条以上。"
    },
    {
        "user": "训练数据是不是越多越好？",
        "assistant": "训练数据不是越多越好，关键是质量和一致性。少量高质量、格式统一、任务明确的数据，通常比大量混乱数据更适合小模型微调。"
    },
    {
        "user": "训练集和验证集怎么划分？",
        "assistant": "常见做法是训练集占 80% 到 90%，验证集占 10% 到 20%。例如 100 条数据可以用 80 条训练，20 条验证。"
    },
    {
        "user": "valid_v1.jsonl 有什么用？",
        "assistant": "valid_v1.jsonl 是验证集，用来观察模型在未参与训练的数据上的损失。如果训练损失下降但验证损失变差，可能说明模型过拟合。"
    },
    {
        "user": "什么是过拟合？",
        "assistant": "过拟合是指模型把训练数据记得太死，但遇到新问题表现不好。小数据集训练太久、学习率太高，都容易导致过拟合。"
    },
    {
        "user": "如何避免小数据集过拟合？",
        "assistant": "可以减少训练步数、降低学习率、增加验证集、保持数据多样性，并且不要反复训练同一批高度重复的数据。"
    },
    {
        "user": "mlx_lm.lora 里的 --iters 是什么？",
        "assistant": "--iters 表示训练迭代步数。数据少时可以设置 100 到 300，数据较多时可以提高到 500 到 1000。"
    },
    {
        "user": "mlx_lm.lora 里的 --batch-size 是什么？",
        "assistant": "--batch-size 表示每次训练处理多少条样本。MacBook Air 16GB 建议先用 batch-size 1，稳定后再尝试 2。"
    },
    {
        "user": "mlx_lm.lora 里的 --learning-rate 是什么？",
        "assistant": "--learning-rate 是学习率，控制参数更新幅度。小模型 LoRA 微调可以先用 1e-5，比较稳，不容易把模型训坏。"
    },
    {
        "user": "mlx_lm.lora 里的 --num-layers 是什么？",
        "assistant": "--num-layers 表示对模型的多少层添加和训练 LoRA。数值越大，训练影响越广，但内存和时间开销也更高。"
    },
    {
        "user": "为什么训练时建议加 --mask-prompt？",
        "assistant": "--mask-prompt 可以让训练主要计算 assistant 回答部分的损失，而不是让模型学习用户问题本身。聊天 SFT 通常建议开启。"
    },
    {
        "user": "如何判断 LoRA 微调是否生效？",
        "assistant": "可以用同一个问题分别测试基础模型和加载 adapter 的模型。如果 adapter 版本更符合训练风格或任务格式，说明 LoRA 微调有一定效果。"
    },
    {
        "user": "为什么要对比 base model 和 adapter model？",
        "assistant": "因为只有对比才能知道微调带来了什么变化。如果两者输出几乎一样，可能说明数据太少、训练步数不够或任务不够明确。"
    },
    {
        "user": "本地微调完成后得到的是什么？",
        "assistant": "本地 LoRA 微调完成后通常得到的是一个 adapter 目录，里面保存了增量权重和配置文件。它需要和基础模型一起加载使用。"
    },
    {
        "user": "如何加载 LoRA adapter 推理？",
        "assistant": "加载 LoRA adapter 时，需要先加载基础模型，再通过 adapter_path 指定 adapter 目录。这样推理时会使用基础模型和微调参数的组合效果。"
    },
    {
        "user": "为什么不要一开始就训练 7B 模型？",
        "assistant": "因为 7B 模型对内存、时间和稳定性要求更高。个人本地微调应该先从 0.5B 或 1.5B 跑通流程，再考虑更大的模型。"
    },
    {
        "user": "本地 RL 微调应该怎么开始？",
        "assistant": "本地 RL 微调应该先完成 SFT + LoRA 冷启动，然后收集模型回答样本，用奖励函数打分，最后批量训练新的 adapter。"
    },
    {
        "user": "为什么不建议每个请求后立刻更新 LoRA？",
        "assistant": "因为单条样本噪声很大，立刻更新容易让模型不稳定。更稳妥的做法是收集一批样本，过滤和评估后再训练新 adapter。"
    },
    {
        "user": "ConversationSample 应该保存什么？",
        "assistant": "ConversationSample 应该保存 prompt、模型回答、奖励分数、模型版本、adapter 版本、时间戳，以及必要的技能和记忆上下文。"
    },
    {
        "user": "本地 RL 流程中 PRM 的作用是什么？",
        "assistant": "PRM 的作用是给模型回答打奖励分数。这个分数会影响后续训练，让模型更倾向于生成高质量回答。"
    },
    {
        "user": "为什么本地 RL 更适合离线批量训练？",
        "assistant": "因为个人电脑算力有限，离线批量训练更稳定，也方便过滤坏样本、评估新 adapter 和回滚旧版本。"
    },
    {
        "user": "什么是当前 adapter？",
        "assistant": "当前 adapter 是推理服务正在使用的 LoRA 版本。可以通过 current_adapter.txt 记录当前版本，方便训练新版本后进行切换。"
    },
    {
        "user": "如何设计本地微调的版本目录？",
        "assistant": "可以把 adapter 保存在 adapters/lora_v1、adapters/lora_v2、adapters/lora_v3 等目录中，每次训练生成一个新版本，便于对比和回滚。"
    },
    {
        "user": "如何扩展训练集？",
        "assistant": "扩展训练集时要围绕同一个任务增加多样化问题和高质量答案。不要简单复制同一句话，也不要把无关任务混在一个小数据集中。"
    },
    {
        "user": "什么样的数据适合微调？",
        "assistant": "适合微调的数据应该问题清楚、答案准确、格式统一、风格一致，并且和目标任务直接相关。"
    }
]


def to_messages(item):
    return {
        "messages": [
            {"role": "user", "content": item["user"]},
            {"role": "assistant", "content": item["assistant"]}
        ]
    }


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


random.seed(42)
random.shuffle(samples)

valid_size = max(10, int(len(samples) * 0.2))
valid = samples[:valid_size]
train = samples[valid_size:]

write_jsonl(DATA_DIR / "train_v1.jsonl", [to_messages(x) for x in train])
write_jsonl(DATA_DIR / "valid_v1.jsonl", [to_messages(x) for x in valid])

print(f"生成完成：train={len(train)} 条, valid={len(valid)} 条")
print(DATA_DIR / "train_v1.jsonl")
print(DATA_DIR / "valid_v1.jsonl")