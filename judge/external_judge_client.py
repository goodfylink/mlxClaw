import os
import requests

from runtime_config import config_path, load_config


class ExternalJudgeClient:
    def __init__(self):
        config = load_config()
        judge_config = config["judge"]

        self.base_url = (
            os.getenv("JUDGE_BASE_URL")
            or str(judge_config.get("base_url",""))
        ).rstrip("/")
        self.api_key = os.getenv("JUDGE_API_KEY") or str(judge_config.get("api_key",""))
        self.model = os.getenv("JUDGE_MODEL") or str(judge_config.get("model",""))
        self.timeout = float(judge_config.get("request_timeout_seconds",60))

        if not self.base_url or not self.api_key or not self.model:
            raise RuntimeError(
                "请在 openclaw_config.json 或环境变量中设置 "
                "JUDGE_BASE_URL、JUDGE_API_KEY、JUDGE_MODEL。"
                f" 当前配置文件：{config_path()}"
            )

    def chat(
            self,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0,
    ) -> str:
        url = f"{self.base_url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
        }

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.timeout
        )

        response.raise_for_status()
        data = response.json()

        return data["choices"][0]["message"]["content"]
