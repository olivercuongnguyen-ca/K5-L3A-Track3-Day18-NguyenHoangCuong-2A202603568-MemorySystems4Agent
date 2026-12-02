from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field nhiều giá trị: fact mới được *cộng dồn* (có giới hạn) thay vì ghi đè.
# Field còn lại là một giá trị: fact mới (correction) thay thế fact cũ.
MULTI_VALUE_FIELDS = {"response_style": 3, "interests": 8}
MULTI_VALUE_SEP = " | "


# ---------------------------------------------------------------------------
# Token estimator (dùng chung cho cả hai agent và benchmark)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ~4 ký tự / token, làm tròn lên.

    - Chuỗi rỗng hoặc chỉ có khoảng trắng → 0.
    - Chuỗi có nội dung → số nguyên dương.
    Chuẩn hoá NFC trước khi đếm để cùng một câu tiếng Việt gõ dạng NFD/NFC cho cùng kết quả.
    """

    stripped = unicodedata.normalize("NFC", text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


# ---------------------------------------------------------------------------
# Persistent profile: User.md
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"[\w-][\w.-]{0,63}")
_FACT_LINE = re.compile(r"^- (?P<label>.+?) \[(?P<key>[\w:]+)\]: (?P<value>.*)$")
_PROFILE_HEADERS = ("# User.md", "## Facts")


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: `<root_dir>/<user_id>/User.md`.

    - ID an toàn (chữ, số, `_`, `-`, `.` không đứng đầu) được dùng nguyên văn.
    - ID khác (có `/`, `\\`, `:`, `..`, ...) được chuẩn hoá thành slug + 8 ký tự SHA-1 của
      ID gốc, nên không thoát khỏi `root_dir` và hai user khác nhau không dùng chung file.
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if _SAFE_USER_ID.fullmatch(user_id):
            folder = user_id
        else:
            slug = re.sub(r"[^\w-]+", "_", user_id).strip("_.")[:40] or "user"
            digest = hashlib.sha1(user_id.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}-{digest}"
        root = Path(self.root_dir).resolve()
        path = (root / folder / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ lớp 2
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # -- helpers có cấu trúc (dùng bởi AdvancedAgent) ------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))[0]

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Gộp fact mới vào `User.md`; chỉ ghi file khi nội dung thực sự đổi."""

        if not updates:
            return False
        current = self.read_text(user_id)
        facts, extra_lines = parse_profile(current)
        merged = merge_profile_facts(facts, updates)
        if merged == facts:
            return False
        self.write_text(user_id, render_profile(user_id, merged, extra_lines))
        return True


def parse_profile(text: str) -> tuple[dict[str, str], list[str]]:
    """Đọc `User.md` → (facts, các dòng tự do khác cần giữ nguyên)."""

    facts: dict[str, str] = {}
    extra: list[str] = []
    for line in (text or "").splitlines():
        match = _FACT_LINE.match(line.strip())
        if match:
            facts[match.group("key")] = match.group("value").strip()
        elif line.strip() and not line.strip().startswith(_PROFILE_HEADERS):
            extra.append(line.rstrip())
    return facts, extra


def render_profile(user_id: str, facts: dict[str, str], extra_lines: list[str] | None = None) -> str:
    lines = [f"# User.md — {user_id}", "", "## Facts"]
    ordered = [k for k in PROFILE_FIELDS if k in facts] + sorted(k for k in facts if k not in PROFILE_FIELDS)
    for key in ordered:
        lines.append(f"- {PROFILE_FIELDS.get(key, key)} [{key}]: {facts[key]}")
    if extra_lines:
        lines += ["", *extra_lines]
    return "\n".join(lines) + "\n"


def split_multi(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(MULTI_VALUE_SEP) if item.strip()]


def merge_profile_facts(existing: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Single-value field: giá trị mới thay giá trị cũ (correction).

    Multi-value field: thêm item mới vào cuối, bỏ bản trùng (casefold), giữ N item gần nhất.
    """

    merged = dict(existing)
    for key, value in updates.items():
        value = (value or "").strip()
        if not value:
            continue
        if key in MULTI_VALUE_FIELDS:
            items = split_multi(merged.get(key, ""))
            for item in split_multi(value):
                items = [old for old in items if _fold(old) != _fold(item)]
                items.append(item)
            merged[key] = MULTI_VALUE_SEP.join(items[-MULTI_VALUE_FIELDS[key]:])
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, tiếng Việt)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProfileFact:
    key: str
    value: str
    confidence: float


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _has_any(text: str, phrases) -> bool:
    folded = _fold(text)
    return any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", folded) for p in phrases)


_QUESTION_PHRASES = (
    "là gì", "tên gì", "làm gì", "nghề gì", "con gì", "món gì", "ở đâu", "thế nào", "ra sao",
    "bao nhiêu", "có phải", "phải không", "hay không", "đúng không", "không nhỉ", "là ai", "chưa nhỉ",
)
_RECALL_PHRASES = ("nhắc lại", "tóm tắt", "nhớ lại", "cho mình biết", "cho tôi biết", "kể lại")

# Đính chính / phủ định: vế câu chứa các cụm này không khẳng định fact hiện tại.
_NEGATION_PHRASES = (
    "không còn", "không sống", "không ở", "không phải", "không làm", "chẳng còn", "đừng",
    "trước đó", "trước đây", "lúc đầu", "ban đầu", "hồi trước", "đã từng", "từng ở", "từng sống",
    "thông tin cũ", "ví dụ cũ", "nghề cũ",
)
# Nhiễu: nơi đi họp/công tác, câu đùa, giả định.
_NOISE_PHRASES = (
    "đi họp", "ra họp", "vào họp", "bay ra", "bay vào", "công tác", "du lịch", "ghé", "đi thăm",
    "câu đùa", "nói đùa", "đùa", "giả sử", "giả dụ", "hay là", "chỉ là nơi",
)
# Vế câu nói về người khác.
_THIRD_PARTY_PHRASES = (
    "mẹ mình", "bố mình", "ba mình", "vợ mình", "chồng mình", "anh trai", "chị gái", "em trai",
    "em gái", "đồng nghiệp", "sếp", "anh ấy", "chị ấy", "cô ấy", "bạn ấy", "bạn mình", "họ",
)
_CLAUSE_SPLIT = re.compile(r"\s*[,;:]\s*|\s+(?:chứ|nhưng|mà|mặc dù|dù|để|vì|thay vì|rồi)\s+", re.IGNORECASE)


def is_question(sentence: str) -> bool:
    text = normalize_text(sentence)
    return text.endswith("?") or _has_any(text, _QUESTION_PHRASES)


def is_recall_request(message: str) -> bool:
    return any(is_question(s) for s in split_sentences(message)) or _has_any(message, _RECALL_PHRASES)


def _clauses(sentence: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


def _is_hypothetical(sentence: str) -> bool:
    return _fold(sentence).startswith(("nếu", "giả sử", "lỡ", "khi nào"))


def _clause_is_assertive(clause: str) -> bool:
    return not (
        _has_any(clause, _NEGATION_PHRASES)
        or _has_any(clause, _NOISE_PHRASES)
        or _has_any(clause, _THIRD_PARTY_PHRASES)
    )


def _cut(value: str, stops: tuple[str, ...], max_words: int) -> str:
    value = value.strip()
    folded = _fold(value)
    end = len(value)
    for stop in stops:
        idx = folded.find(stop)
        if idx != -1:
            end = min(end, idx)
    value = value[:end].strip(" .,;:!-–")
    words = value.split()
    return " ".join(words[:max_words]) if words else ""


# --- name ------------------------------------------------------------------

_NAME_CUE = re.compile(
    r"(?:(?:mình|tôi|em|tớ)\s+tên(?:\s+là)?|tên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+là|tên\s+là)\s+(?P<rest>.+)",
    re.IGNORECASE,
)
_NAME_STOP_WORDS = {"và", "mình", "tôi", "nhé", "nha", "đang", "ở", "làm", "là", "hiện", "còn"}


def _extract_name(sentence: str) -> ProfileFact | None:
    match = _NAME_CUE.search(sentence)
    if not match:
        return None
    tokens = match.group("rest").split()
    picked: list[str] = []
    capitalised = bool(tokens) and tokens[0][:1].isupper()
    for token in tokens[:5]:
        word = token.strip(".,;:!?\"'()")
        if not word:
            break
        if capitalised and not word[:1].isupper():
            break
        if not capitalised and word.lower() in _NAME_STOP_WORDS:
            break
        picked.append(word)
        if token != word and token[-1] in ".,;:!?":
            break
    if not picked:
        return None
    return ProfileFact("name", " ".join(picked), 0.95 if capitalised else 0.6)


# --- location --------------------------------------------------------------

_LOCATION_CUES = {"ở", "sống", "sang", "về", "tại", "chuyển"}
# Fallback cho địa danh ngoài danh sách: chỉ sau "ở"/"tại" ("về", "sang" quá mơ hồ: "nói về AI").
_PLACE_AFTER_CUE = re.compile(r"(?<!\w)(?:ở|tại)\s+(?P<place>\w[\w.]*(?:\s+\w[\w.]*){0,3})")


def _leading_capitalised(words: str) -> str:
    picked = []
    for word in words.split():
        if not word[:1].isupper():
            break
        picked.append(word.rstrip("."))
    return " ".join(picked)


def _location_candidates(clause: str) -> list[tuple[str, int, float]]:
    found = [(name, pos, 0.9) for name, pos in find_known_locations(clause)]
    text = normalize_text(clause)
    for match in _PLACE_AFTER_CUE.finditer(text):
        place = _leading_capitalised(match.group("place"))
        start = match.start("place")
        if not place:
            continue
        if any(abs(start - pos) < 3 for _, pos, _ in found):
            continue
        before = _fold(text[: match.start()])
        if before.endswith(("làm việc", "làm", "học", "làm cho")):
            continue  # "làm việc ở Google" là nơi làm, không chắc là nơi ở
        found.append((place, start, 0.6))
    return sorted(found, key=lambda item: item[1])


def _extract_location(sentence: str) -> ProfileFact | None:
    if _is_hypothetical(sentence):
        return None
    best: ProfileFact | None = None
    for clause in _clauses(sentence):
        if not _clause_is_assertive(clause):
            continue
        text = normalize_text(clause)
        for place, pos, confidence in _location_candidates(text):
            before_words = _fold(text[:pos]).split()
            if before_words and before_words[-1] == "từ":
                continue  # "từ Huế sang Đà Nẵng": Huế là nơi cũ
            if not _LOCATION_CUES.intersection(before_words[-4:]):
                continue
            best = ProfileFact("location", place, confidence)  # lấy vị trí khẳng định cuối cùng
    return best


# --- profession ------------------------------------------------------------

_EN_ROLE_HEADS = (
    "engineer", "developer", "dev", "manager", "designer", "scientist", "analyst", "architect",
    "researcher", "consultant", "tester", "administrator", "admin", "lead", "intern", "founder",
    "specialist", "officer", "writer", "teacher",
)
_VI_ROLE_HEADS = (
    "kỹ sư", "lập trình viên", "giáo viên", "giảng viên", "bác sĩ", "y tá", "kế toán", "luật sư",
    "nhà thiết kế", "nhà nghiên cứu", "sinh viên", "nhân viên", "kiến trúc sư", "dược sĩ",
    "phóng viên", "nhà báo", "chuyên viên",
)
_EN_ROLE = re.compile(
    r"(?<![\w-])(?P<role>(?:[A-Za-z0-9+#./-]+\s+){0,2}(?:" + "|".join(_EN_ROLE_HEADS) + r"))(?![\w-])",
    re.IGNORECASE,
)
_VI_ROLE = re.compile(r"(?<!\w)(?P<role>(?:" + "|".join(_VI_ROLE_HEADS) + r")(?:\s+[^\s,.;:!?]+){0,3})", re.IGNORECASE)
_ROLE_MODIFIER_STOP = {
    "sang", "cho", "con", "anh", "em", "chi", "ban", "toi", "minh", "la", "lam", "va", "o", "nghe",
    "dang", "gio", "mot", "nhu", "the", "a", "an", "as", "is", "my", "team", "nhom",
}
_PROFESSION_CUES = ("làm", "nghề", "là", "chuyển sang", "công việc", "vị trí", "đảm nhận")
# Role phải đứng ngay sau một từ nối nghề nghiệp: "làm X", "là X", "nghề X", "sang X".
_ROLE_PRECEDERS = {"là", "làm", "nghề", "sang", "thành", "trí", "nghiệp"}
_VI_ROLE_TAIL_STOP = {"và", "ở", "tại", "cho", "nhé", "nha", "rồi", "được", "mình", "của"}


def _clean_role(raw: str, vietnamese: bool) -> str:
    words = raw.split()
    if vietnamese:
        head_len = next(len(h.split()) for h in _VI_ROLE_HEADS if _fold(" ".join(words)).startswith(h))
        tail = []
        for word in words[head_len:]:
            if word.lower() in _VI_ROLE_TAIL_STOP:
                break
            tail.append(word)
        return " ".join(words[:head_len] + tail)
    while len(words) > 1 and words[0].lower() in _ROLE_MODIFIER_STOP:
        words = words[1:]
    return " ".join(words)


def _extract_profession(sentence: str) -> ProfileFact | None:
    if _is_hypothetical(sentence):
        return None
    best: ProfileFact | None = None
    for clause in _clauses(sentence):
        if not _clause_is_assertive(clause) or not _has_any(clause, _PROFESSION_CUES):
            continue
        text = normalize_text(clause)
        for pattern, vietnamese in ((_EN_ROLE, False), (_VI_ROLE, True)):
            for match in pattern.finditer(text):
                role = _clean_role(match.group("role"), vietnamese)
                if not role:
                    continue
                start = text.find(role, match.start())
                before = _fold(text[:start]).split()
                if before and before[-1] == "một" and len(before) > 1:
                    before = before[:-1]
                if before and before[-1] in _ROLE_PRECEDERS:
                    best = ProfileFact("profession", role, 0.85)
    return best


# --- preferences / favourites ----------------------------------------------

_STYLE_TOPICS = ("trả lời", "câu trả lời", "style", "giải thích", "trình bày", "văn phong")
_STYLE_DESCRIPTORS = (
    "ngắn", "gọn", "bullet", "ví dụ", "cấu trúc", "rõ ý", "chi tiết", "trade-off", "so sánh",
    "lan man", "dài dòng", "súc tích", "từng bước", "định lượng", "số liệu", "bảng", "tiếng anh",
    "tiếng việt",
)
_PREFERENCE_MARKERS = ("muốn", "thích", "hãy", "ưu tiên", "nên", "cần", "giữ", "mong")


def _extract_style(sentence: str) -> ProfileFact | None:
    if is_question(sentence) or _has_any(sentence, ("hỏi lại", "sẽ hỏi", "kiểm tra xem")):
        return None
    if not (_has_any(sentence, _STYLE_TOPICS) and _has_any(sentence, _PREFERENCE_MARKERS)):
        return None
    folded = _fold(sentence)
    first_topic = min(folded.find(t) for t in _STYLE_TOPICS if t in folded)
    cuts = [(sentence.rfind(sep, 0, first_topic), len(sep)) for sep in (",", ";", ":", " và ")]
    clause_start, sep_len = max(cuts)
    value = sentence[clause_start + sep_len:].strip(" .") if clause_start >= 0 else sentence.strip(" .")
    value = re.sub(r"^(?:và|nhưng|còn)\s+", "", value, flags=re.IGNORECASE)
    if not _has_any(value, _STYLE_DESCRIPTORS):
        return None
    return ProfileFact("response_style", value.replace("|", "/"), 0.8)


_INTEREST_CUE = re.compile(
    r"(?<!yêu )(?<!ưa )(?<!giải )(?<!kích )(?<!không )(?<!chẳng )(?:thích(?!\s+hợp)|quan tâm(?:\s+nhiều)?\s+(?:đến|tới|về))\s+(?P<value>.+)",
    re.IGNORECASE,
)
_INTEREST_STOPS = (" vì ", " để ", " hơn ", " khi ", " nhưng ", " mỗi ", " lúc ")
_INTEREST_SKIP_STARTS = ("cách", "kiểu", "câu trả lời", "các câu trả lời", "style", "so sánh", "khi", "uống", "ăn")
_DEICTIC = ("này", "đó", "kia", "ấy", "trên")


def _extract_interests(sentence: str) -> ProfileFact | None:
    if is_question(sentence) or _is_hypothetical(sentence):
        return None
    match = _INTEREST_CUE.search(normalize_text(sentence))
    if not match:
        return None
    value = _cut(match.group("value"), _INTEREST_STOPS, 30)
    items = []
    for item in re.split(r",|\s+và\s+", value):
        item = re.sub(r"^(?:và|cả|cũng|nhiều)\s+", "", item.strip(" .")).strip()
        if not item or len(item.split()) > 5:
            continue
        if _fold(item).startswith(_INTEREST_SKIP_STARTS) or _has_any(item, _DEICTIC):
            continue
        items.append(item)
    if not items:
        return None
    return ProfileFact("interests", MULTI_VALUE_SEP.join(items), 0.75)


_VALUE_STOPS = (" như ", " nhưng ", " mỗi ", " vào ", " khi ", " để ", " vì ", " và ", ",", " nhé", " nha", " rồi ")
_FAVOURITE_PATTERNS = (
    ("favorite_drink", re.compile(r"đồ uống\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+(?:mình|tôi))?(?:\s+vẫn)?\s+là\s+(?P<value>.+)", re.I), 0.95),
    ("favorite_drink", re.compile(r"(?:mình|tôi)\s+(?:(?:vẫn|hay|thường|rất|thích|chỉ)\s+)+uống\s+(?P<value>.+)", re.I), 0.75),
    ("favorite_food", re.compile(r"món(?:\s+ăn)?\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+(?:mình|tôi))?(?:\s+vẫn)?\s+là\s+(?P<value>.+)", re.I), 0.95),
    ("favorite_food", re.compile(r"(?:mình|tôi)\s+(?:rất\s+)?thích\s+ăn\s+(?P<value>.+)", re.I), 0.75),
    ("pet", re.compile(r"(?:mình|tôi)\s+(?:có\s+)?nuôi\s+(?:một\s+|1\s+|hai\s+|2\s+)?(?:bé\s+|con\s+|chú\s+|em\s+|cô\s+)?(?P<value>.+)", re.I), 0.9),
)


def _extract_favourites(sentence: str) -> list[ProfileFact]:
    if is_question(sentence) or _is_hypothetical(sentence):
        return []
    facts: dict[str, ProfileFact] = {}
    for clause in _clauses(sentence):
        if not _clause_is_assertive(clause):
            continue
        text = normalize_text(clause)
        for key, pattern, confidence in _FAVOURITE_PATTERNS:
            if key in facts and facts[key].confidence >= confidence:
                continue
            match = pattern.search(text)
            if match:
                stops = tuple(s for s in _VALUE_STOPS if not (key == "pet" and s == " và "))
                value = _cut(match.group("value"), stops, 5)
                if value:
                    facts[key] = ProfileFact(key, value, confidence)
    return list(facts.values())


def extract_profile_facts(message: str) -> list[ProfileFact]:
    """Trích fact kèm độ tin cậy (0–1) từ một tin nhắn của user.

    Câu hỏi bị bỏ qua hoàn toàn. Với field một giá trị, câu khẳng định sau thắng câu trước.
    """

    facts: dict[str, ProfileFact] = {}
    multi: dict[str, list[str]] = {}
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        candidates = [
            _extract_name(sentence),
            _extract_location(sentence),
            _extract_profession(sentence),
            *_extract_favourites(sentence),
        ]
        for fact in candidates:
            if fact is not None:
                facts[fact.key] = fact
        for fact in (_extract_style(sentence), _extract_interests(sentence)):
            if fact is not None:
                multi.setdefault(fact.key, []).append(fact.value)
                prev = facts.get(fact.key)
                facts[fact.key] = ProfileFact(
                    fact.key, MULTI_VALUE_SEP.join(multi[fact.key]),
                    min(fact.confidence, prev.confidence) if prev else fact.confidence,
                )
    return list(facts.values())


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts (`dict[str, str]`).

    Trả về mọi fact tìm được; việc lọc theo ngưỡng tin cậy do agent quyết định qua
    `extract_profile_facts` + `LabConfig.confidence_threshold`.
    """

    return {fact.key: fact.value for fact in extract_profile_facts(message)}


# ---------------------------------------------------------------------------
# Trả lời từ fact (dùng chung cho Baseline và Advanced để so sánh công bằng)
# ---------------------------------------------------------------------------

_INTENT_KEYWORDS = {
    "name": ("tên",),
    "location": ("ở đâu", "nơi ở", "đang ở", "sống", "còn ở", "chỗ ở"),
    "profession": ("nghề", "làm gì", "công việc"),
    "response_style": ("style", "kiểu trả lời", "cách trả lời", "trả lời mình thích", "văn phong"),
    "interests": ("quan tâm", "sở thích"),
    "favorite_drink": ("uống",),
    "favorite_food": ("món ăn", "ăn gì", "món gì"),
    "pet": ("nuôi", "thú cưng"),
}
_OVERVIEW_PHRASES = ("là ai", "về mình", "tóm tắt", "có biết")
_OVERVIEW_FIELDS = ("name", "profession", "location", "interests")


def detect_intents(question: str) -> list[str]:
    folded = _fold(question)
    intents = [key for key, words in _INTENT_KEYWORDS.items() if any(w in folded for w in words)]
    if not intents and _has_any(question, _OVERVIEW_PHRASES):
        intents = list(_OVERVIEW_FIELDS)
    return intents


def answer_from_facts(facts: dict[str, str], message: str) -> str:
    """Câu trả lời xác định: bullet theo field được hỏi, hoặc xác nhận đã ghi nhận."""

    if not is_recall_request(message):
        return "Đã ghi nhận."
    intents = detect_intents(message)
    if not intents:
        return "Mình chưa có đủ thông tin để trả lời câu này ở chế độ offline."
    lines, missing = [], []
    for key in intents:
        value = facts.get(key)
        if not value:
            missing.append(PROFILE_FIELDS[key].lower())
            continue
        shown = ", ".join(split_multi(value)) if key == "interests" else "; ".join(split_multi(value))
        lines.append(f"- {PROFILE_FIELDS[key]}: {shown}")
    if missing:
        lines.append(f"- Chưa có thông tin về: {', '.join(missing)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_SNIPPET_WORDS = 12
_MAX_KEYWORDS = 12


def _keywords(content: str) -> list[str]:
    """Thuật ngữ riêng: cụm từ liên tiếp bắt đầu bằng chữ in hoa (Unicode), cho phép số theo sau
    (NASA, Artemis III, X-59, Mach 1.1, Đà Nẵng). Dấu câu cắt cụm. Một từ in hoa đứng đầu câu
    một mình bị bỏ vì thường chỉ là chữ hoa đầu câu ("Mình", "Tin")."""

    found: list[str] = []
    for sentence in split_sentences(content):
        group: list[str] = []
        group_start = 0

        def close() -> None:
            if group and not (group_start == 0 and len(group) == 1):
                term = " ".join(group).rstrip(".-")
                if len(term) > 1:
                    found.append(term)
            group.clear()

        for index, raw in enumerate(sentence.split()):
            word = raw.strip(",;:!?()\"'“”").rstrip(".")
            if word and (word[0].isupper() or (group and word[0].isdigit())):
                if not group:
                    group_start = index
                group.append(word)
            else:
                close()
            if raw[-1:] in ",;:!?)\"”" or (raw.endswith(".") and not raw[-2:-1].isdigit()):
                close()
        close()
    return found


def _merge_keywords(counts: dict[str, int], messages: list[dict[str, str]]) -> dict[str, int]:
    """Đếm tần suất thuật ngữ; giữ `_MAX_KEYWORDS` mục xuất hiện nhiều nhất (hoà → mới hơn)."""

    merged = dict(counts)
    for message in messages:
        if message.get("role") != "user":
            continue
        for term in _keywords(message.get("content", "")):
            merged[term] = merged.pop(term, 0) + 1  # pop + insert → term thành "mới nhất"
    ranked = sorted(enumerate(merged.items()), key=lambda item: (-item[1][1], -item[0]))
    keep = {term for _, (term, _) in ranked[:_MAX_KEYWORDS]}
    return {term: count for term, count in merged.items() if term in keep}


def _snippet(content: str) -> str:
    sentences = split_sentences(content)
    first = sentences[0] if sentences else normalize_text(content)
    words = first.split()
    return " ".join(words[:_SNIPPET_WORDS]) + (" …" if len(words) > _SNIPPET_WORDS else "")


def _facts_from_messages(messages: list[dict[str, str]], base: dict[str, str] | None = None) -> dict[str, str]:
    facts = dict(base or {})
    for message in messages:
        if message.get("role") == "user":
            facts = merge_profile_facts(facts, extract_profile_updates(message.get("content", "")))
    return facts


def _render_summary(
    facts: dict[str, str], snippets: list[str], compacted: int, keywords: dict[str, int] | None = None
) -> str:
    lines = [f"[Tóm tắt {compacted} tin nhắn cũ]"]
    if facts:
        lines.append("Fact: " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}={v}" for k, v in facts.items()))
    if keywords:
        lines.append("Chủ đề: " + ", ".join(keywords))
    lines += [f"- {s}" for s in snippets]
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: (1) fact ổn định trích từ tin nhắn user, (2) tối đa 12 thuật ngữ riêng
    xuất hiện nhiều nhất, (3) tối đa `max_items` snippet ngắn (≤12 từ đầu câu) của các tin nhắn
    user gần nhất. Không chép nguyên văn, kích thước bị chặn trên."""

    snippets = [_snippet(m["content"]) for m in messages if m.get("role") == "user" and m.get("content", "").strip()]
    keywords = _merge_keywords({}, messages)
    return _render_summary(_facts_from_messages(messages), snippets[-max_items:], len(messages), keywords)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi `summary + messages` vượt `threshold_tokens` (cùng estimator), phần cũ được nén:
      fact ổn định được *gộp* với fact của summary trước, thuật ngữ riêng được cộng tần suất
      (giữ 12 mục), snippet được nối tiếp rồi cắt còn `max_summary_items` mục → summary bị
      chặn trên, không phình theo độ dài thread.
    - `compactions` chỉ tăng khi thực sự có message cũ bị nén.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_summary_items: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id,
            {"messages": [], "summary": "", "compactions": 0, "facts": {}, "snippets": [], "keywords": {}, "compacted": 0},
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        if self.context_tokens(thread_id) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread["messages"]
        keep = max(0, self.keep_messages)
        split = len(messages) - keep
        if split <= 0:
            return  # chỉ còn phần recent: ngưỡng là điều kiện kích hoạt, không phải trần cứng
        old, recent = messages[:split], messages[split:]
        thread["facts"] = _facts_from_messages(old, thread["facts"])
        new_snippets = [_snippet(m["content"]) for m in old if m["role"] == "user" and m["content"].strip()]
        thread["snippets"] = (thread["snippets"] + new_snippets)[-self.max_summary_items:]
        thread["keywords"] = _merge_keywords(thread["keywords"], old)
        thread["compacted"] += len(old)
        thread["summary"] = _render_summary(thread["facts"], thread["snippets"], thread["compacted"], thread["keywords"])
        thread["messages"] = recent
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if thread is None:
            return 0
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
