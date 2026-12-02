"""Bonus B2 — đo tác động của memory decay lên recall (offline, xác định).

Mô phỏng thời gian trên Standard dataset bằng đồng hồ giả:
- conversation thứ i diễn ra ở ngày (i − 1) × GAP_DAYS;
- giao thức "ngay": hỏi recall ngay sau mỗi conversation (như benchmark CP4);
- giao thức "trễ": học hết 10 conversation rồi mới hỏi toàn bộ câu recall sau DELAY_DAYS ngày.

Agent chỉ nhận `turns` và `question`; `expected_contains` chỉ dùng để chấm điểm.

Chạy: python lab/src/bonus_decay.py > lab/results/bonus-b2-decay.txt
"""

from __future__ import annotations

import tempfile
from collections import Counter
import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from benchmark import heuristic_quality, load_conversations, recall_points
from config import load_config
from memory_decay import DAY, DecayPolicy

GAP_DAYS = 3
DELAY_DAYS = 30
POLICIES: list[tuple[str, DecayPolicy | None]] = [
    ("Tắt decay", None),
    ("TTL 7 ngày, reinforce 1", DecayPolicy(base_ttl_seconds=7 * DAY, reinforce=1.0)),
    ("TTL 14 ngày, reinforce 1", DecayPolicy(base_ttl_seconds=14 * DAY, reinforce=1.0)),
    ("TTL 30 ngày, reinforce 1", DecayPolicy(base_ttl_seconds=30 * DAY, reinforce=1.0)),
    ("TTL 7 ngày, reinforce 0 (không theo tần suất)", DecayPolicy(base_ttl_seconds=7 * DAY, reinforce=0.0)),
]


class SimClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def run(conversations, base_config, policy: DecayPolicy | None, delayed: bool) -> dict:
    clock = SimClock()
    with tempfile.TemporaryDirectory(prefix="day18-decay-") as tmp:
        agent = AdvancedAgent(replace(base_config, state_dir=Path(tmp)), force_offline=True, decay=policy, clock=clock)
        pending, results = [], []
        last_day = 0.0
        for index, conv in enumerate(conversations, start=1):
            user = str(conv["user_id"])
            last_day = (index - 1) * GAP_DAYS
            clock.now = last_day * DAY
            for turn in conv["turns"]:
                agent.reply(user, f"{index:02d}:train", turn)
            questions = [(index, q_i, user, q) for q_i, q in enumerate(conv["recall_questions"], start=1)]
            if delayed:
                pending += questions
            else:
                results += [_ask(agent, *q) for q in questions]
        if delayed:
            clock.now = (last_day + DELAY_DAYS) * DAY
            results = [_ask(agent, *q) for q in pending]
        users = {str(c["user_id"]) for c in conversations}
        return {
            "recall": sum(r["recall"] for r in results) / len(results),
            "quality": sum(r["quality"] for r in results) / len(results),
            "bytes": sum(agent.memory_file_size(u) for u in users),
            "forgotten": len(agent.forgotten_log),
            "lost": [r for r in results if r["missing"]],
        }


def _ask(agent: AdvancedAgent, index: int, q_index: int, user: str, item: dict) -> dict:
    answer = agent.reply(user, f"{index:02d}:recall:{q_index:02d}", item["question"])["response"]
    expected = item["expected_contains"]
    return {
        "conv": index,
        "recall": recall_points(answer, expected),
        "quality": heuristic_quality(answer, expected),
        "missing": [e for e in expected if _norm(e) not in _norm(answer)],
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    conversations = load_conversations(root / "lab/raw-data/conversations.json")
    print(
        f"Bonus B2 — memory decay · Standard dataset ({len(conversations)} conversation) · "
        f"conversation i ở ngày (i−1)×{GAP_DAYS} · protected keys = name\n"
        "retention(mentions) = base_ttl × (1 + reinforce × (mentions − 1)); quên khi now − last_seen > retention\n"
    )
    for delayed in (False, True):
        title = f"Hỏi trễ {DELAY_DAYS} ngày sau conversation cuối" if delayed else "Hỏi ngay sau mỗi conversation"
        print(f"## {title}\n")
        print("| Policy | Recall | Quality | User.md bytes | Fact đã quên | Câu recall mất fact |")
        print("|---|---|---|---|---|---|")
        details = []
        for name, policy in POLICIES:
            r = run(conversations, config, policy, delayed)
            print(
                f"| {name} | {r['recall']:.3f} | {r['quality']:.2f} | {r['bytes']} | {r['forgotten']} | {len(r['lost'])} |"
            )
            counts = Counter(item for lost in r["lost"] for item in lost["missing"])
            if counts:
                convs = sorted({lost["conv"] for lost in r["lost"]})
                missing = ", ".join(f"{item} ×{n}" for item, n in counts.most_common())
                details.append(f"  - {name}: {missing} (conv {', '.join(f'{c:02d}' for c in convs)})")
        print()
        if details:
            print("Fact vẫn còn đúng nhưng đã bị quên (chuỗi kỳ vọng thiếu trong câu trả lời, số lần):")
            print("\n".join(details))
            print()


if __name__ == "__main__":
    main()
