"""Bonus B2 — memory decay có kiểm soát cho `User.md`.

Ý tưởng: mỗi fact trong `User.md` có metadata (lần nhắc gần nhất, số lần nhắc). Fact không được
nhắc lại quá thời gian lưu giữ thì bị *quên* khỏi `User.md` (không còn vào prompt), nhưng được chuyển
vào archive chứ không xoá hẳn.

Thời gian lưu giữ tăng theo tần suất (fact nhắc nhiều lần thì nhớ lâu hơn):

    retention(mentions) = min(max_ttl, base_ttl × (1 + reinforce × (mentions − 1)))
    fact bị quên khi:     now − last_seen > retention(mentions)  và  key ∉ protected_keys

- Field nhiều giá trị (`interests`, `response_style`) decay theo *từng item*: item cũ phai dần,
  item vừa nhắc vẫn giữ.
- Đồng hồ được tiêm vào (`now` truyền từ agent), nên test thời gian/tần suất hoàn toàn xác định.
- Fact đã quên được nhắc lại → khôi phục và giữ lại số lần nhắc cũ (+1), tức "học lại" nhanh hơn.
- Fact có trong `User.md` nhưng chưa có metadata (ghi trước khi bật decay, hoặc sửa tay) được
  coi là vừa thấy ở lần quét đầu, không bị xoá ngay.
- Metadata nằm ở file riêng `memory_meta.json` cạnh `User.md`, chỉ tạo khi bật decay. Nhờ vậy
  `User.md` vẫn sạch và chỉ số memory growth của phần bắt buộc không đổi.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from memory_store import (
    MULTI_VALUE_FIELDS,
    MULTI_VALUE_SEP,
    UserProfileStore,
    parse_profile,
    render_profile,
    split_multi,
)

DAY = 86_400.0
META_FILENAME = "memory_meta.json"
ARCHIVE_LIMIT = 50


@dataclass(frozen=True)
class DecayPolicy:
    """Tham số decay. `base_ttl_seconds` là thời gian giữ một fact chỉ được nhắc một lần."""

    base_ttl_seconds: float
    reinforce: float = 1.0
    max_ttl_seconds: float | None = None
    protected_keys: frozenset[str] = field(default_factory=lambda: frozenset({"name"}))

    def __post_init__(self) -> None:
        if self.base_ttl_seconds <= 0:
            raise ValueError("base_ttl_seconds must be > 0")
        if self.reinforce < 0:
            raise ValueError("reinforce must be >= 0")

    def retention(self, mentions: int) -> float:
        ttl = self.base_ttl_seconds * (1 + self.reinforce * (max(1, mentions) - 1))
        return min(ttl, self.max_ttl_seconds) if self.max_ttl_seconds else ttl

    def is_expired(self, key: str, last_seen: float, mentions: int, now: float) -> bool:
        if key in self.protected_keys:
            return False
        return now - last_seen > self.retention(mentions)


@dataclass(frozen=True)
class ForgottenFact:
    key: str
    value: str
    last_seen: float
    mentions: int
    forgotten_at: float


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold().strip()


def _slot(key: str, value: str) -> str:
    """Khoá metadata: field đơn → `key`; field nhiều giá trị → `key::item` (decay theo item)."""

    return f"{key}::{_fold(value)}" if key in MULTI_VALUE_FIELDS else key


def _slots_of(facts: dict[str, str]) -> dict[str, tuple[str, str]]:
    slots: dict[str, tuple[str, str]] = {}
    for key, value in facts.items():
        items = split_multi(value) if key in MULTI_VALUE_FIELDS else [value]
        for item in items:
            slots[_slot(key, item)] = (key, item)
    return slots


class FactDecayTracker:
    """Theo dõi tần suất/thời gian của fact trong `User.md` và quên fact quá hạn."""

    def __init__(self, store: UserProfileStore, policy: DecayPolicy) -> None:
        self.store = store
        self.policy = policy

    # -- metadata ------------------------------------------------------------

    def meta_path(self, user_id: str) -> Path:
        return self.store.path_for(user_id).with_name(META_FILENAME)

    def load_meta(self, user_id: str) -> dict:
        path = self.meta_path(user_id)
        if not path.exists():
            return {"facts": {}, "archive": []}
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("facts", {})
        data.setdefault("archive", [])
        return data

    def _save_meta(self, user_id: str, meta: dict) -> None:
        path = self.meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    # -- API dùng bởi AdvancedAgent ------------------------------------------

    def observe(self, user_id: str, accepted: dict[str, str], now: float) -> None:
        """Ghi nhận các fact user vừa khẳng định (sau khi đã upsert vào `User.md`).

        Cùng giá trị → mentions + 1. Giá trị mới (correction) → bắt đầu lại từ 1, trừ khi giá trị
        đó nằm trong archive (đã từng bị quên) thì khôi phục số lần nhắc cũ + 1.
        """

        if not accepted:
            return
        meta = self.load_meta(user_id)
        records, archive = meta["facts"], meta["archive"]
        for key, value in accepted.items():
            items = split_multi(value) if key in MULTI_VALUE_FIELDS else [value]
            for item in items:
                item = item.strip()
                if not item:
                    continue
                slot = _slot(key, item)
                record = records.get(slot)
                if record and _fold(record["value"]) == _fold(item):
                    record["mentions"] += 1
                    record["last_seen"] = now
                    record["value"] = item
                    continue
                revived = next(
                    (a for a in reversed(archive) if a["key"] == key and _fold(a["value"]) == _fold(item)), None
                )
                if revived:
                    archive.remove(revived)
                mentions = (revived["mentions"] + 1) if revived else 1
                records[slot] = {"key": key, "value": item, "first_seen": now, "last_seen": now, "mentions": mentions}
        self._save_meta(user_id, meta)

    def sweep(self, user_id: str, now: float) -> list[ForgottenFact]:
        """Quên fact quá hạn khỏi `User.md` (chuyển vào archive). Trả về danh sách fact vừa quên."""

        text = self.store.read_text(user_id)
        if not text and not self.meta_path(user_id).exists():
            return []
        facts, extra_lines = parse_profile(text)
        meta = self.load_meta(user_id)
        records = meta["facts"]
        live_slots = _slots_of(facts)

        # Đồng bộ: metadata của item đã bị thay (correction) hoặc bị cắt (giới hạn N item) thì bỏ;
        # fact chưa có metadata thì coi như vừa thấy (không xoá ngay).
        changed_meta = False
        for slot in [s for s in records if s not in live_slots or _fold(records[s]["value"]) != _fold(live_slots[s][1])]:
            del records[slot]
            changed_meta = True
        for slot, (key, item) in live_slots.items():
            if slot not in records:
                records[slot] = {"key": key, "value": item, "first_seen": now, "last_seen": now, "mentions": 1}
                changed_meta = True

        forgotten: list[ForgottenFact] = []
        for slot, record in list(records.items()):
            if self.policy.is_expired(record["key"], record["last_seen"], record["mentions"], now):
                forgotten.append(
                    ForgottenFact(record["key"], record["value"], record["last_seen"], record["mentions"], now)
                )
                del records[slot]

        if forgotten:
            for item in forgotten:
                if item.key in MULTI_VALUE_FIELDS:
                    kept = [v for v in split_multi(facts.get(item.key, "")) if _fold(v) != _fold(item.value)]
                    if kept:
                        facts[item.key] = MULTI_VALUE_SEP.join(kept)
                    else:
                        facts.pop(item.key, None)
                else:
                    facts.pop(item.key, None)
                meta["archive"].append(
                    {
                        "key": item.key,
                        "value": item.value,
                        "last_seen": item.last_seen,
                        "mentions": item.mentions,
                        "forgotten_at": now,
                    }
                )
            meta["archive"] = meta["archive"][-ARCHIVE_LIMIT:]
            self.store.write_text(user_id, render_profile(user_id, facts, extra_lines) if facts or extra_lines else "")
        if forgotten or changed_meta:
            self._save_meta(user_id, meta)
        return forgotten

    def archive(self, user_id: str) -> list[dict]:
        return list(self.load_meta(user_id)["archive"])
