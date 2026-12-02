"""Bonus B3 — so sánh offline và live trên cùng giao thức benchmark, log đã loại secret.

Cần `.env` ở root repo (không commit), ví dụ:

    LLM_PROVIDER=openai
    LLM_MODEL=gpt-4o-mini
    OPENAI_API_KEY=...

và cài bộ live trong môi trường riêng: `python -m pip install -r lab/config/requirements-live.txt`.

Chạy:

    python lab/src/bonus_live.py --limit 3 --out lab/results/bonus-b3-live.txt
    python lab/src/bonus_live.py --price-in 0.15 --price-out 0.60   # USD / 1M token để ước chi phí
    python lab/src/bonus_live.py --dry-run --limit 2   # không cần key/mạng: model giả qua LangChain thật

`--dry-run` chỉ kiểm tra đường ống live (message LangChain, usage, redact, bảng so sánh) bằng một
chat model giả lặp lại hồ sơ; số liệu của nó KHÔNG phải chất lượng của LLM thật.

Nếu live mode chưa bật (thiếu `LLM_PROVIDER` hoặc key, hoặc `LAB_FORCE_OFFLINE=1`), script dừng và
không in số liệu live nào. Phần bắt buộc 100 điểm không phụ thuộc file này.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from benchmark import load_conversations, run_agent_suite
from config import load_config

DATASETS = {"standard": "conversations.json", "stress": "advanced_long_context.json"}
_KEY_PATTERN = re.compile(r"\b(?:sk|rk|pk|AIza|xai|gsk)[-_A-Za-z0-9]{12,}\b")


def secrets_from(config) -> list[str]:
    values = {config.model.api_key, config.judge_model.api_key}
    values |= {v for k, v in os.environ.items() if k.endswith(("_API_KEY", "_TOKEN", "_SECRET")) and v}
    return sorted((v for v in values if v and len(v) >= 6), key=len, reverse=True)


def redact(text: str, secrets: list[str]) -> str:
    """Xoá mọi secret đã biết + chuỗi có dạng API key trước khi in/ghi log."""

    for secret in secrets:
        text = text.replace(secret, "[REDACTED]")
    return _KEY_PATTERN.sub("[REDACTED]", text)


def echo_chat_model():
    """Chat model giả *thật sự là* `BaseChatModel` của LangChain (cần langchain-core), không gọi mạng.

    Trả lời bằng các fact trong `<user_profile>` của system prompt (Advanced) hoặc "Chưa có thông tin"
    (Baseline), và báo `usage_metadata` như provider thật.
    """

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class EchoProfileModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "echo-profile-dry-run"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            system = str(messages[0].content)
            profile = system.split("<user_profile>")[-1].split("</user_profile>")[0] if "<user_profile>" in system else ""
            facts = [line.split("]: ", 1)[1] for line in profile.splitlines() if "]: " in line]
            text = ("Theo hồ sơ: " + "; ".join(facts)) if facts else "Chưa có thông tin."
            n_in = sum(len(str(m.content)) for m in messages) // 4
            usage = {"input_tokens": n_in, "output_tokens": len(text) // 4, "total_tokens": n_in + len(text) // 4}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text, usage_metadata=usage))])

    return EchoProfileModel()


def run_mode(mode: str, name: str, factory, conversations, base_config, dry_run: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"day18-{mode}-{name.lower()}-") as tmp:
        config = replace(base_config, state_dir=Path(tmp))
        if mode == "live" and dry_run:
            agent = factory(config, force_offline=True, chat_model=echo_chat_model())
        else:
            agent = factory(config, force_offline=(mode == "offline"))
        if mode == "live" and agent.langchain_agent is None:
            raise RuntimeError("live agent was not built")
        started = time.perf_counter()
        result = run_agent_suite(name, agent, conversations, config)
        return {
            "mode": mode,
            "result": result,
            "seconds": time.perf_counter() - started,
            "stats": dict(agent.live_stats),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=[*DATASETS, "both"], default="standard")
    parser.add_argument("--limit", type=int, default=0, help="chỉ chạy N conversation đầu (0 = tất cả)")
    parser.add_argument("--price-in", type=float, default=None, help="USD / 1M input tokens")
    parser.add_argument("--price-out", type=float, default=None, help="USD / 1M output tokens")
    parser.add_argument("--out", type=Path, default=None, help="ghi log (đã redact) ra file")
    parser.add_argument("--dry-run", action="store_true", help="model giả qua LangChain, không cần key/mạng")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    secrets = secrets_from(config)
    if not config.live_mode and not args.dry_run:
        print(
            "Live mode chưa bật: cần LLM_PROVIDER + credentials trong .env và không đặt LAB_FORCE_OFFLINE=1.\n"
            "Không có số liệu live nào được tạo.",
            file=sys.stderr,
        )
        return 2

    lines: list[str] = []
    emit = lines.append
    if args.dry_run:
        emit("Bonus B3 — DRY RUN: cột 'live' dùng chat model GIẢ (EchoProfileModel, LangChain BaseChatModel),")
        emit("không gọi provider. Chỉ kiểm tra đường ống live; đây KHÔNG phải kết quả của LLM thật.")
    else:
        emit(
            f"Bonus B3 — offline vs live · provider={config.model.provider} · model={config.model.model_name} · "
            f"temperature={config.model.temperature} · API key: [REDACTED]"
        )
    emit("Live: prompt tokens = input tokens do provider báo; offline: estimator ~4 ký tự/token.")
    emit("Agent tokens only luôn dùng estimator cho cả hai mode để so được với nhau.\n")

    names = list(DATASETS) if args.dataset == "both" else [args.dataset]
    for dataset in names:
        conversations = load_conversations(root / "lab/raw-data" / DATASETS[dataset])
        if args.limit:
            conversations = conversations[: args.limit]
        recalls = sum(len(c["recall_questions"]) for c in conversations)
        turns = sum(len(c["turns"]) for c in conversations)
        emit(f"## {dataset} — {len(conversations)} conversation · {turns} lượt · {recalls} câu recall\n")
        emit(
            "| Mode | Agent | Agent tokens only | Prompt tokens processed | Recall | Quality | Memory growth (bytes) "
            "| Compactions | Live calls | Fallbacks | Output tokens | Thời gian (s) | Chi phí ước tính (USD) |"
        )
        emit("|" + "---|" * 13)
        runs = []
        for mode in ("offline", "live"):
            for name, factory in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                run = run_mode(mode, name, factory, conversations, config, args.dry_run)
                runs.append(run)
                row, stats = run["result"].row, run["stats"]
                cost = "—"
                if mode == "live" and args.price_in is not None and args.price_out is not None:
                    usd = stats["input_tokens"] * args.price_in / 1e6 + stats["output_tokens"] * args.price_out / 1e6
                    cost = f"{usd:.4f}"
                emit(
                    f"| {mode} | {name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
                    f"{row.recall_score:.3f} | {row.response_quality:.2f} | {row.memory_growth_bytes} | "
                    f"{row.compactions} | {stats['calls']} | {stats['fallbacks']} | {stats['output_tokens']} | "
                    f"{run['seconds']:.1f} | {cost} |"
                )
        emit("")
        for run in runs:
            if run["mode"] != "live":
                continue
            emit(f"### Câu trả lời live — {run['result'].row.agent_name}")
            for d in run["result"].details:
                answer = " / ".join(part.strip() for part in d.answer.splitlines() if part.strip())
                emit(f"  [{d.conversation_id}] recall={d.recall:.1f} quality={d.quality:.2f} | {d.question}")
                emit(f"      → {answer}")
            emit("")

    text = redact("\n".join(lines) + "\n", secrets)
    print(text, end="")
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
