from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Câu trả lời "không biết" của agent → không được điểm "có thông tin" trong quality.
_UNKNOWN_MARKERS = ("chưa có thông tin", "chưa có đủ thông tin", "không biết", "không nhớ", "chưa biết")
_CONCISE_TOKENS = 80
_ACCEPTABLE_TOKENS = 160


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


@dataclass
class RecallDetail:
    conversation_id: str
    question: str
    answer: str
    recall: float
    quality: float


@dataclass
class SuiteResult:
    row: BenchmarkRow
    details: list[RecallDetail] = field(default_factory=list)


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc JSON conversations (giữ nguyên thứ tự)."""

    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có / expected rỗng.

    So khớp sau khi chuẩn hoá Unicode NFC + `casefold()`.
    """

    if not expected:
        return 0.0
    answer_norm = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in answer_norm)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality heuristic 0–5 (KHÔNG phải đánh giá ngữ nghĩa của model thật).

    quality = 3 × coverage + 1 × concise + 1 × informative
    - coverage    = tỉ lệ chuỗi kỳ vọng xuất hiện (NFC + casefold); expected rỗng → 0
    - concise     = 1 nếu 0 < tokens ≤ 80, 0.5 nếu ≤ 160, ngược lại 0 (user muốn trả lời ngắn gọn)
    - informative = 1 nếu câu trả lời không rỗng và không phải câu "chưa có thông tin/không biết"
    """

    text = (answer or "").strip()
    if not text:
        return 0.0
    coverage = sum(1 for item in expected if _norm(item) in _norm(text)) / len(expected) if expected else 0.0
    tokens = estimate_tokens(text)
    concise = 1.0 if tokens <= _CONCISE_TOKENS else 0.5 if tokens <= _ACCEPTABLE_TOKENS else 0.0
    informative = 0.0 if any(marker in _norm(text) for marker in _UNKNOWN_MARKERS) else 1.0
    return round(min(5.0, max(0.0, 3 * coverage + concise + informative)), 3)


def run_agent_suite(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> SuiteResult:
    """Chạy một agent qua các conversation theo giao thức thống nhất và giữ chi tiết recall."""

    users = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    details: list[RecallDetail] = []

    for index, conv in enumerate(conversations, start=1):
        user_id = str(conv["user_id"])
        prefix = f"{user_id}:{index:02d}:{conv.get('id', 'conv')}"
        train_thread = f"{prefix}:train"
        threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        # Ngay sau conversation: mỗi câu recall một thread mới; chỉ đưa `question` vào agent.
        for q_index, item in enumerate(conv.get("recall_questions", []), start=1):
            recall_thread = f"{prefix}:recall:{q_index:02d}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            details.append(
                RecallDetail(
                    conversation_id=str(conv.get("id", index)),
                    question=item["question"],
                    answer=answer,
                    recall=recall_points(answer, expected),
                    quality=heuristic_quality(answer, expected),
                )
            )

    count = len(details)
    row = BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(d.recall for d in details) / count, 4) if count else 0.0,
        response_quality=round(sum(d.quality for d in details) / count, 4) if count else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(u) - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )
    return SuiteResult(row=row, details=details)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over many conversations.

    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only` and `prompt tokens processed` over ALL threads (train + recall).
    3. Give EVERY recall question its own fresh thread.
    4. Average recall and quality over all recall questions.
    5. Memory growth = sum(profile size after - before) over all users; compactions over all threads.
    """

    return run_agent_suite(agent_name, agent, conversations, config).row


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    try:
        from tabulate import tabulate

        return tabulate(table, headers=COLUMNS, tablefmt="github")
    except ImportError:  # pragma: no cover - tabulate nằm trong requirements offline
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        lines += ["| " + " | ".join(str(cell) for cell in r) + " |" for r in table]
        return "\n".join(lines)


def _suite_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c.get("turns", [])) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation · {turns} lượt · {recalls} câu recall"


def _format_details(name: str, details: list[RecallDetail]) -> str:
    lines = [f"Chi tiết recall — {name}:"]
    for d in details:
        answer = " / ".join(line.strip("- ") for line in d.answer.splitlines())
        lines.append(f"  [{d.conversation_id}] recall={d.recall:.1f} quality={d.quality:.2f} | {d.question}")
        lines.append(f"      → {answer}")
    return "\n".join(lines)


def run_suite(title: str, dataset: Path, base_config) -> list[SuiteResult]:
    conversations = load_conversations(dataset)
    results = []
    for name, factory in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        # State tạm mới cho từng suite và từng agent: lần chạy sau luôn bắt đầu sạch.
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(base_config, state_dir=Path(tmp))
            agent = factory(suite_config, force_offline=True)
            results.append(run_agent_suite(name, agent, conversations, suite_config))
    print(f"## {title} — {dataset.name} ({_suite_stats(conversations)})")
    print()
    print(format_rows([r.row for r in results]))
    print()
    return results


def main() -> None:
    """Run both benchmark suites (Standard + Long-Context Stress) for Baseline vs Advanced."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    print(
        f"Offline benchmark · estimator ~4 ký tự/token · compact threshold={config.compact_threshold_tokens} "
        f"tokens, keep={config.compact_keep_messages} messages, confidence>={config.confidence_threshold}"
    )
    print()
    all_results = {}
    for title, filename in (
        ("Standard benchmark", "conversations.json"),
        ("Long-context stress benchmark", "advanced_long_context.json"),
    ):
        all_results[title] = run_suite(title, root / "lab/raw-data" / filename, config)

    for title, results in all_results.items():
        print(f"### {title}")
        for result in results:
            print(_format_details(result.row.agent_name, result.details))
        print()


if __name__ == "__main__":
    main()
