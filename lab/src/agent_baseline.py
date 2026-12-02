from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, merge_profile_facts
from model_provider import build_chat_model, input_tokens_from_usage, message_text

LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý cá nhân, trả lời bằng tiếng Việt, ngắn gọn (tối đa 3 câu hoặc 3 gạch đầu dòng). "
    "Chỉ dùng thông tin người dùng đã nói trong cuộc hội thoại này; nếu không có thì nói rõ là chưa có thông tin."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def session_key(user_id: str, thread_id: str) -> str:
    """Lịch sử được tách theo (user, thread): hai user dùng trùng tên thread không thấy nhau."""

    return f"{user_id}\x1f{thread_id}"


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Mỗi (user, thread) có một `SessionState` riêng trên RAM; không có `User.md`.
    - Mỗi lượt xử lý lại *toàn bộ* lịch sử của thread (không compact) → prompt tăng tuyến tính
      theo số lượt, tổng prompt tăng bậc hai trên thread dài.
    - Câu trả lời offline dùng chung bộ trích fact/answer với Advanced, nhưng chỉ nhìn các tin
      nhắn trong thread hiện tại, nên thread mới không biết fact cũ.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False, *, chat_model: Any = None) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_keys: dict[str, list[str]] = {}
        # Fact đã trích từ các tin nhắn user *của từng session* (cache, tránh quét lại lịch sử).
        self._session_facts: dict[str, dict[str, str]] = {}

        self.live_stats = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "fallbacks": 0}

        # Live mode (bonus B3): bật khi được tiêm model, hoặc `.env` bật live và không force_offline.
        if chat_model is not None:
            self.langchain_agent = chat_model
        elif not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()
        else:
            self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        key = session_key(user_id, thread_id)
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._thread_keys.setdefault(thread_id, []).append(key)
        if self.langchain_agent is not None:
            return self._reply_live(key, message)
        return self._reply_offline(key, message)

    def _sessions_of(self, thread_id: str) -> list[SessionState]:
        return [self.sessions[k] for k in self._thread_keys.get(thread_id, [])]

    def token_usage(self, thread_id: str) -> int:
        """Tổng token user + assistant của các lượt trong thread (mỗi message đếm đúng một lần)."""

        return sum(s.token_usage for s in self._sessions_of(thread_id))

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng context đã xử lý: ở mỗi lượt = toàn bộ lịch sử trước đó + message hiện tại."""

        return sum(s.prompt_tokens_processed for s in self._sessions_of(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline path. `thread_id` ở đây là khoá session (user, thread)."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        facts = merge_profile_facts(self._session_facts.get(thread_id, {}), extract_profile_updates(message))
        self._session_facts[thread_id] = facts
        response = answer_from_facts(facts, message)

        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, key: str, message: str) -> dict[str, Any]:
        """Bonus B3: LLM thật nhận *toàn bộ* lịch sử thread (không profile, không compact).

        Lỗi provider → fallback offline, chỉ ghi tên lớp lỗi.
        """

        session = self.sessions[key]
        session.messages.append({"role": "user", "content": message})
        estimated = sum(estimate_tokens(m["content"]) for m in session.messages)
        roles = {"user": "human", "assistant": "ai"}
        payload = [("system", LIVE_SYSTEM_PROMPT)] + [(roles[m["role"]], m["content"]) for m in session.messages]
        # Cập nhật fact cache để fallback offline vẫn đúng nếu provider lỗi giữa chừng.
        facts = merge_profile_facts(self._session_facts.get(key, {}), extract_profile_updates(message))
        self._session_facts[key] = facts
        extra: dict[str, Any] = {}
        try:
            ai_message = self.langchain_agent.invoke(payload)
            response = message_text(ai_message).strip() or answer_from_facts(facts, message)
            reported = input_tokens_from_usage([ai_message])
            usage = getattr(ai_message, "usage_metadata", None) or {}
            self.live_stats["calls"] += 1
            self.live_stats["input_tokens"] += reported or 0
            self.live_stats["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
            prompt_tokens, mode = (reported if reported is not None else estimated), "live"
            extra["estimated_prompt_tokens"] = estimated
        except Exception as error:  # noqa: BLE001
            self.live_stats["fallbacks"] += 1
            response, prompt_tokens, mode = answer_from_facts(facts, message), estimated, "offline-fallback"
            extra["live_error"] = type(error).__name__

        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode, **extra}

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model LangChain theo provider config (`LLM_PROVIDER`, `LLM_MODEL`, key trong `.env`)."""

        return build_chat_model(self.config.model)
