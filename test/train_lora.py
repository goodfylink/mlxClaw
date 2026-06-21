import subprocess
from pathlib import Path

MODEL_NAME = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
DATA_DIR = Path("../data")
ADAPTER_DIR = Path("../adapters/lora_v3")

def check_data_files():
    train_file = DATA_DIR / "train.jsonl"
    valid_file = DATA_DIR / "valid.jsonl"

    if not train_file.exists():
        raise FileNotFoundError(f"缺少训练文件: {train_file}")

    if not valid_file.exists():
        print(f"提示：没有找到 {valid_file}，可以继续训练，但建议准备验证集。")

    print("数据文件检查完成")


def train_lora():
    ADAPTER_DIR.mkdir(parents=True,exist_ok=True)
    cmd = [
        "mlx_lm.lora",
        "--model",MODEL_NAME,
        "--train",
        "--data",str(DATA_DIR),
        "--adapter-path",str(ADAPTER_DIR),
        "--iters","150",
        "--batch-size","1",
        "--learning","1e-5",
        "--num-layers","4",
        "--mask-prompt",
    ]

    print("开始LoRA微调....")
    print("执行命令")
    print(" ".join(cmd))

    subprocess.run(cmd,check=True)
    print(f"LoRA adapter 保存位置: {ADAPTER_DIR}")


if __name__ == '__main__':
    check_data_files()
    train_lora()
