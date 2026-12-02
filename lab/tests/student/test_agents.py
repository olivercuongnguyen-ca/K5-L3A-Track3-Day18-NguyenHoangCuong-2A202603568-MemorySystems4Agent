from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_decay import DAY, DecayPolicy
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, threshold: int = 120, keep: int = 2, confidence: float | None = None):
    """Config cô lập cho test: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    base = load_config(tmp_path)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=threshold,
        compact_keep_messages=keep,
        confidence_threshold=base.confidence_threshold if confidence is None else confidence,
    )


def ask(agent, user: str, thread: str, message: str) -> str:
    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md tạo/đọc/sửa được, tách user, edit đúng một lần, không thoát thư mục profile."""

    config = make_config(tmp_path)
    store = UserProfileStore(config.state_dir / "profiles")
    assert store.read_text("minh_thu") == "" and store.file_size("minh_thu") == 0

    path = store.write_text("minh_thu", "- Nơi ở: Cần Thơ\n- Quê: Cần Thơ\n")
    store.write_text("quoc_bao", "- Nơi ở: Vũng Tàu\n")
    assert path == store.path_for("minh_thu") and path.name == "User.md"
    assert store.path_for("minh_thu") != store.path_for("quoc_bao")

    assert store.edit_text("minh_thu", "Cần Thơ", "Đà Lạt") is True
    assert store.read_text("minh_thu") == "- Nơi ở: Đà Lạt\n- Quê: Cần Thơ\n"  # chỉ lần xuất hiện đầu
    assert store.edit_text("minh_thu", "Singapore", "x") is False
    assert store.edit_text("chua_co_file", "a", "b") is False
    assert store.read_text("quoc_bao") == "- Nơi ở: Vũng Tàu\n"
    assert store.file_size("minh_thu") == len("- Nơi ở: Đà Lạt\n- Quê: Cần Thơ\n".encode("utf-8"))

    # instance mới đọc lại từ đĩa, không phải dict trên RAM
    assert UserProfileStore(config.state_dir / "profiles").read_text("minh_thu").startswith("- Nơi ở: Đà Lạt")

    # ID không an toàn bị chuẩn hoá vào trong root và không trùng với user khác
    root = store.root_dir.resolve()
    for unsafe in ("../../etc/passwd", "..\\evil", "C:/outside", "a/b"):
        assert store.path_for(unsafe).resolve().is_relative_to(root)
    assert store.path_for("a/b") != store.path_for("a_b")


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài kích hoạt compact: giữ đúng recent, summary giữ fact cũ, ngắn hơn lịch sử bị thay."""

    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    history = ["Mình tên là Quốc Bảo. Mình đang sống ở Vũng Tàu và làm data analyst."]
    history += [f"Ghi chú vận hành pipeline số {i}: " + "log rất dài cần nén lại. " * 15 for i in range(12)]
    for text in history:
        manager.append("long", "user", text)
    manager.append("short", "user", "Thread khác")

    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 2 and ctx["compactions"] == manager.compaction_count("long")
    assert ctx["messages"] == [{"role": "user", "content": t} for t in history[-config.compact_keep_messages:]]
    # Fact của lần compact đầu phải sống sót qua các lần compact sau (kế thừa summary cũ)
    fact_line = next(line for line in norm(ctx["summary"]).splitlines() if line.startswith("fact:"))
    assert "quốc bảo" in fact_line and "vũng tàu" in fact_line and "data analyst" in fact_line
    replaced = history[: -config.compact_keep_messages]
    assert estimate_tokens(ctx["summary"]) < sum(estimate_tokens(t) for t in replaced) / 4

    assert manager.compaction_count("short") == 0
    assert manager.context("short") == {"messages": [{"role": "user", "content": "Thread khác"}], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới (kể cả correction/nhiễu); Baseline quên ở thread mới."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    turns = [
        "Chào bạn, mình tên là Quốc Bảo. Mình đang sống ở Cần Thơ và làm data analyst.",
        "Đính chính nhé: mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Vũng Tàu.",
        "Singapore chỉ là nơi mình đi công tác tuần trước.",
        "Mình chuyển sang làm product designer rồi, không còn làm data analyst.",
        "Mình có còn ở Cần Thơ không?",
    ]
    for turn in turns:
        advanced.reply("bao", "learn", turn)
        baseline.reply("bao", "learn", turn)
    advanced.reply("other", "learn", "Mình tên là Thanh Hà. Mình ở Hải Phòng.")

    # Baseline: nhớ trong thread đang dùng, quên ở thread mới, không tạo User.md
    assert "quốc bảo" in ask(baseline, "bao", "learn", "Mình tên gì?")
    assert "quốc bảo" not in ask(baseline, "bao", "fresh", "Mình tên gì?")
    assert baseline.memory_file_size("bao") == 0

    restarted = AdvancedAgent(config, force_offline=True)
    answer = ask(restarted, "bao", "fresh", "Tên mình là gì, hiện ở đâu và làm nghề gì?")
    assert "quốc bảo" in answer and "vũng tàu" in answer and "product designer" in answer
    for stale in ("cần thơ", "singapore", "data analyst", "thanh hà", "hải phòng"):
        assert stale not in answer
    profile = norm(restarted.profile_store.read_text("bao"))
    assert "vũng tàu" in profile and "cần thơ" not in profile and "singapore" not in profile


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Trên thread dài, Advanced (profile + summary + recent) xử lý ít prompt hơn Baseline mà vẫn nhớ."""

    config = make_config(tmp_path, threshold=200, keep=4)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    first = "Mình tên là Quốc Bảo và mình làm MLOps engineer."
    long_turns = [first] + [f"Báo cáo sự cố {i}: " + "pipeline huấn luyện bị chậm do I/O. " * 12 for i in range(30)]
    per_turn_adv = []
    for turn in long_turns:
        baseline.reply("bao", "long", turn)
        per_turn_adv.append(advanced.reply("bao", "long", turn)["prompt_tokens"])

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    assert advanced.prompt_token_usage("long") == sum(per_turn_adv)
    # Prompt mỗi lượt của Advanced bị chặn trên, không tăng tuyến tính theo độ dài thread
    assert max(per_turn_adv[-10:]) < 2 * max(per_turn_adv[5:15])
    # Hai loại token tách biệt: token hội thoại của hai agent gần nhau, prompt thì không
    assert advanced.token_usage("long") < advanced.prompt_token_usage("long")
    # Compact không làm mất fact ở đầu thread
    answer = ask(advanced, "bao", "long", "Mình tên gì và làm nghề gì?")
    assert "quốc bảo" in answer and "mlops engineer" in answer


def test_confidence_threshold_filters_uncertain_facts(tmp_path: Path) -> None:
    """Bonus B1: địa danh ngoài danh sách (confidence 0.6) chỉ được ghi khi ngưỡng cho phép."""

    message = "Mình đang sống ở Ninh Bình."
    strict = AdvancedAgent(make_config(tmp_path / "strict", confidence=0.7), force_offline=True)
    loose = AdvancedAgent(make_config(tmp_path / "loose", confidence=0.5), force_offline=True)
    assert strict.reply("u", "t", message)["profile_updates"] == {}
    assert strict.memory_file_size("u") == 0
    assert loose.reply("u", "t", message)["profile_updates"] == {"location": "Ninh Bình"}
    assert "ninh bình" in ask(loose, "u", "fresh", "Mình đang ở đâu?")
    # Fact chắc chắn (địa danh đã biết) vẫn được ghi ở ngưỡng chặt
    strict.reply("u", "t", "Mình đang sống ở Đà Lạt.")
    assert "đà lạt" in ask(strict, "u", "fresh", "Mình đang ở đâu?")


def test_same_thread_name_is_isolated_between_users(tmp_path: Path) -> None:
    """Hai user dùng trùng thread_id không thấy lịch sử của nhau (cả Baseline và Advanced)."""

    config = make_config(tmp_path)
    for agent in (BaselineAgent(config, force_offline=True), AdvancedAgent(config, force_offline=True)):
        agent.reply("a", "shared", "Mình tên là Lan Anh.")
        agent.reply("b", "shared", "Mình tên là Minh Khoa.")
        answer_a = ask(agent, "a", "shared", "Mình tên gì?")
        assert "lan anh" in answer_a and "minh khoa" not in answer_a


# ---------------------------------------------------------------------------
# Bonus B2 — memory decay (đồng hồ giả, hoàn toàn xác định)
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def at_day(self, day: float) -> "FakeClock":
        self.now = day * DAY
        return self


def decay_agent(tmp_path: Path, clock: FakeClock, ttl_days: float = 10, reinforce: float = 1.0) -> AdvancedAgent:
    policy = DecayPolicy(base_ttl_seconds=ttl_days * DAY, reinforce=reinforce)
    return AdvancedAgent(make_config(tmp_path), force_offline=True, decay=policy, clock=clock)


def test_decay_forgets_fact_not_repeated_within_ttl(tmp_path: Path) -> None:
    """B2 (thời gian): fact nhắc 1 lần sống đúng TTL rồi bị quên; `name` được bảo vệ; có archive."""

    clock = FakeClock()
    agent = decay_agent(tmp_path, clock)
    agent.reply("u", "t", "Mình tên là Lan Anh. Mình đang sống ở Huế.")

    assert "huế" in ask(agent, "u", "q1", "Mình đang ở đâu?")  # ngày 0
    clock.at_day(10)
    assert "huế" in ask(agent, "u", "q2", "Mình đang ở đâu?")  # đúng TTL: chưa quá hạn
    clock.at_day(10.01)
    answer = ask(agent, "u", "q3", "Tên mình là gì và mình đang ở đâu?")
    assert "lan anh" in answer and "huế" not in answer and "chưa có thông tin" in answer
    assert "huế" not in norm(agent.profile_store.read_text("u"))
    assert [(a["key"], a["value"]) for a in agent.decay.archive("u")] == [("location", "Huế")]
    # Hỏi lại (đọc) không gia hạn fact; chỉ lời khẳng định của user mới gia hạn
    clock.at_day(500)
    assert "lan anh" in ask(agent, "u", "q4", "Mình tên gì?")


def test_decay_frequency_extends_retention(tmp_path: Path) -> None:
    """B2 (tần suất): fact nhắc 3 lần giữ 3×TTL kể từ lần nhắc cuối; fact nhắc 1 lần chỉ giữ 1×TTL."""

    clock = FakeClock()
    agent = decay_agent(tmp_path, clock, ttl_days=10, reinforce=1.0)
    agent.reply("u", "t", "Mình nuôi một con mèo tên Mướp.")
    for day in (0, 1, 2):
        clock.at_day(day)
        agent.reply("u", "t", "Đồ uống yêu thích của mình là trà đào.")
    meta = agent.decay.load_meta("u")["facts"]
    assert meta["favorite_drink"]["mentions"] == 3 and meta["pet"]["mentions"] == 1

    clock.at_day(15)  # pet: 15 > 10 → quên; drink: 13 ≤ 30 → còn
    answer = ask(agent, "u", "q1", "Đồ uống yêu thích của mình là gì và mình nuôi con gì?")
    assert "trà đào" in answer and "mèo" not in answer
    clock.at_day(32)  # drink: 30 ≤ 30 → còn
    assert "trà đào" in ask(agent, "u", "q2", "Đồ uống yêu thích của mình là gì?")
    clock.at_day(32.5)  # drink: 30.5 > 30 → quên
    assert "trà đào" not in ask(agent, "u", "q3", "Đồ uống yêu thích của mình là gì?")

    # Nhắc lại fact đã quên → khôi phục, giữ số lần nhắc cũ (+1) nên lần sau nhớ lâu hơn
    agent.reply("u", "t", "Đồ uống yêu thích của mình là trà đào.")
    assert agent.decay.load_meta("u")["facts"]["favorite_drink"]["mentions"] == 4
    assert agent.decay.archive("u") == [
        {"key": "pet", "value": "mèo tên Mướp", "last_seen": 0.0, "mentions": 1, "forgotten_at": 15 * DAY}
    ]


def test_decay_is_per_item_for_multi_value_fields_and_off_by_default(tmp_path: Path) -> None:
    """B2: interest cũ phai theo từng item; khi tắt decay thì không có metadata và không quên gì."""

    clock = FakeClock()
    agent = decay_agent(tmp_path / "on", clock)
    agent.reply("u", "t", "Mình quan tâm tới Python.")
    clock.at_day(8)
    agent.reply("u", "t", "Mình quan tâm tới RAG.")
    clock.at_day(12)
    answer = ask(agent, "u", "q", "Mình quan tâm chủ đề kỹ thuật nào?")
    assert "rag" in answer and "python" not in answer

    plain = AdvancedAgent(make_config(tmp_path / "off"), force_offline=True)
    plain.reply("u", "t", "Mình quan tâm tới Python.")
    assert plain.decay is None
    assert not list((tmp_path / "off").rglob("memory_meta.json"))
    assert "python" in ask(plain, "u", "q", "Mình quan tâm chủ đề kỹ thuật nào?")


# ---------------------------------------------------------------------------
# Bonus B3 — live mode (model giả, không cần API key / mạng)
# ---------------------------------------------------------------------------


class FakeAIMessage:
    def __init__(self, content: str, input_tokens: int, output_tokens: int) -> None:
        self.content = content
        self.usage_metadata = {"input_tokens": input_tokens, "output_tokens": output_tokens}


class FakeChatModel:
    """Giả lập chat model LangChain: ghi lại payload, trả lời cố định, báo usage."""

    def __init__(self, reply: str = "Bạn là Quốc Bảo, đang ở Vũng Tàu.", fail: bool = False) -> None:
        self.reply, self.fail, self.calls = reply, fail, []

    def invoke(self, messages):
        self.calls.append(list(messages))
        if self.fail:
            raise ConnectionError("provider down (secret sk-test-should-not-leak)")
        return FakeAIMessage(self.reply, input_tokens=100 + len(self.calls), output_tokens=7)


def test_live_mode_sends_memory_layers_and_uses_provider_usage(tmp_path: Path) -> None:
    """B3: Advanced live gửi User.md trong system prompt ở thread mới; Baseline chỉ gửi lịch sử thread."""

    config = make_config(tmp_path)
    advanced_model, baseline_model = FakeChatModel(), FakeChatModel()
    advanced = AdvancedAgent(config, force_offline=True, chat_model=advanced_model)
    baseline = BaselineAgent(config, force_offline=True, chat_model=baseline_model)
    for agent in (advanced, baseline):
        agent.reply("bao", "learn", "Mình tên là Quốc Bảo. Mình đang sống ở Vũng Tàu.")

    result = advanced.reply("bao", "fresh", "Mình tên gì?")
    assert result["mode"] == "live" and result["response"] == advanced_model.reply
    assert result["prompt_tokens"] == 102  # token do provider báo, không phải estimator
    assert advanced.prompt_token_usage("fresh") == 102 and advanced.live_stats["calls"] == 2
    system_role, system_text = advanced_model.calls[-1][0]
    assert system_role == "system" and "Quốc Bảo" in system_text and "Vũng Tàu" in system_text
    assert advanced_model.calls[-1][1:] == [("human", "Mình tên gì?")]
    # Fact vẫn được ghi bởi code (không phụ thuộc model)
    assert "vũng tàu" in norm(advanced.profile_store.read_text("bao"))

    baseline.reply("bao", "fresh", "Mình tên gì?")
    payload = baseline_model.calls[-1]
    assert payload[1:] == [("human", "Mình tên gì?")] and "Quốc Bảo" not in payload[0][1]
    assert baseline.memory_file_size("bao") == 0


def test_live_mode_falls_back_offline_and_respects_force_offline(tmp_path: Path) -> None:
    """B3: lỗi provider → fallback offline (không lộ message lỗi); force_offline không dựng model."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True, chat_model=FakeChatModel(fail=True))
    agent.reply("u", "t", "Mình tên là Lan Anh.")
    result = agent.reply("u", "fresh", "Mình tên gì?")
    assert result["mode"] == "offline-fallback" and result["live_error"] == "ConnectionError"
    assert "lan anh" in norm(result["response"]) and "sk-test" not in str(result)
    assert agent.live_stats["fallbacks"] == 2

    live_config = replace(config, live_mode=True)
    for cls in (AdvancedAgent, BaselineAgent):
        assert cls(live_config, force_offline=True).langchain_agent is None
        assert cls(config).langchain_agent is None  # .env không bật live → offline
