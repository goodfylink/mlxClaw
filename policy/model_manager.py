from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from runtime_config import load_config

MODEL_NAME = load_config()["model"]["name"]
ROOT_DIR = Path(__file__).resolve().parents[1]
CURRENT_ADAPTER_FILE = ROOT_DIR / "current_adapter.txt"


@dataclass(frozen=True)
class SamplingClient:
    model: object
    tokenizer: object
    adapter_path: str | None

    @property
    def adapter_version(self) -> str:
        return self.adapter_path or "base"


class ModelManager:
    def __init__(self):
        self._lock = RLock()
        self._client: SamplingClient | None = None
        self.load_current()

    def _adapter_text(self,adapter_path: Path | None) -> str:
        if adapter_path is None:
            return ""

        try:
            return str(adapter_path.relative_to(ROOT_DIR))
        except ValueError:
            return str(adapter_path)

    def _resolve_adapter_path(self,adapter_path: str | Path | None) -> Path | None:
        if adapter_path is None:
            return None

        adapter_text = str(adapter_path).strip()
        if not adapter_text or adapter_text == "base":
            return None

        path = Path(adapter_text).expanduser()
        candidates = [
            path,
            ROOT_DIR / path,
            ROOT_DIR / "adapters" / path,
        ]

        if adapter_text.startswith("../"):
            candidates.append(ROOT_DIR / adapter_text[3:])

        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

        return path if path.is_absolute() else (ROOT_DIR / path).resolve()

    def _validate_adapter(self,adapter_path: Path | None):
        if adapter_path is None:
            return

        if not adapter_path.exists():
            raise FileNotFoundError(f"adapter 目录不存在: {adapter_path}")

        missing = [
            name for name in ["adapter_config.json","adapters.safetensors"]
            if not (adapter_path / name).exists()
        ]
        if missing:
            raise FileNotFoundError(f"adapter 缺少必要文件 {missing}: {adapter_path}")

    def read_current_adapter(self) -> Path | None:
        if not CURRENT_ADAPTER_FILE.exists():
            return None

        adapter_path = CURRENT_ADAPTER_FILE.read_text(encoding="utf-8").strip()
        return self._resolve_adapter_path(adapter_path)

    def _load_sampling_client(self,adapter_path: Path | None) -> SamplingClient:
        from mlx_lm import load

        self._validate_adapter(adapter_path)

        if adapter_path:
            print(f"加载 adapter: {adapter_path}")
            model, tokenizer = load(
                MODEL_NAME,
                adapter_path=str(adapter_path)
            )
            return SamplingClient(
                model=model,
                tokenizer=tokenizer,
                adapter_path=str(adapter_path),
            )

        print("未设置 current_adapter.txt，加载 base model")
        model, tokenizer = load(MODEL_NAME)
        return SamplingClient(model=model,tokenizer=tokenizer,adapter_path=None)

    def load_current(self):
        client = self._load_sampling_client(self.read_current_adapter())
        with self._lock:
            self._client = client
        return client

    def get_client(self) -> SamplingClient:
        with self._lock:
            if self._client is None:
                raise RuntimeError("sampling client 尚未初始化")
            return self._client

    def get(self):
        client = self.get_client()
        return client.model, client.tokenizer, client.adapter_version

    def hot_swap_adapter(
            self,
            adapter_path: str | Path,
            timeout_seconds: float = 120,
            persist: bool = True,
    ) -> tuple[bool,SamplingClient,str]:
        """
        先构造新的 sampling client，成功后再原子替换当前 client。
        构造失败或超时会返回旧 client，不会修改 current_adapter.txt。
        """
        target_path = self._resolve_adapter_path(adapter_path)
        old_client = self.get_client()

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self._load_sampling_client,target_path)

        try:
            new_client = future.result(timeout=timeout_seconds)
        except TimeoutError:
            future.cancel()
            executor.shutdown(wait=False,cancel_futures=True)
            return (
                False,
                old_client,
                f"加载新 adapter 超时，继续使用旧 adapter: {old_client.adapter_version}",
            )
        except Exception as exc:
            executor.shutdown(wait=False,cancel_futures=True)
            return (
                False,
                old_client,
                f"加载新 adapter 失败，继续使用旧 adapter: {old_client.adapter_version}; {exc}",
            )
        finally:
            if future.done():
                executor.shutdown(wait=False,cancel_futures=True)

        with self._lock:
            self._client = new_client

        if persist:
            CURRENT_ADAPTER_FILE.write_text(
                self._adapter_text(target_path) + "\n",
                encoding="utf-8",
            )

        return (
            True,
            new_client,
            f"已切换到新 adapter: {new_client.adapter_version}",
        )

    def reload_current_atomically(
            self,
            timeout_seconds: float = 120,
    ) -> tuple[bool,SamplingClient,str]:
        adapter_path = self.read_current_adapter()
        if adapter_path is None:
            return self.hot_swap_adapter("base",timeout_seconds,persist=False)

        return self.hot_swap_adapter(adapter_path,timeout_seconds,persist=False)
