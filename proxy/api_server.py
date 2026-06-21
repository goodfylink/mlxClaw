from proxy.turn_type import resolve_turn_type


try:
    from fastapi import FastAPI, Header, Request
except ImportError as exc:  # pragma: no cover - optional runtime dependency
    raise RuntimeError("api_server 需要安装 fastapi 和 uvicorn") from exc

from judge.external_judge_client import ExternalJudgeClient
from policy.model_manager import ModelManager
from proxy.chat_handler import ChatHandler


app = FastAPI()
model_manager = ModelManager()
judge_client = ExternalJudgeClient()
chat_handler = ChatHandler(model_manager=model_manager,judge_client=judge_client)
DEFAULT_API_TURN_TYPE = "main"


@app.post("/chat")
async def chat(
        request: Request,
        x_turn_type: str | None = Header(default=None,alias="X-Turn-Type"),
):
    body = await request.json()
    turn_type = resolve_turn_type(
        headers={"X-Turn-Type": x_turn_type} if x_turn_type is not None else {},
        body=body,
        default=DEFAULT_API_TURN_TYPE,
    )
    session_id = body.get("session_id") or body.get("conversation_id") or "api_session"
    user_message = body["message"]
    response = chat_handler.handle_user_message(
        conversation_id=session_id,
        user_message=user_message,
        turn_type=turn_type,
    )
    return {
        "session_id": session_id,
        "turn_type": turn_type,
        "response": response,
    }
