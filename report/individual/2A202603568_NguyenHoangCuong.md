# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Hoàng Cường
- MSSV: 2A202603568
- Link repo: https://github.com/olivercuongnguyen-ca/K5-L3A-Track3-Day18-NguyenHoangCuong-2A202603568-MemorySystems4Agent
- Commit code đã chạy: `[điền hash commit nộp bài]`. Log trong `lab/results/` được sinh từ đúng working tree của commit này (base `fab9df1`).
- Môi trường: macOS 15.0, Python 3.12.16 (venv `.venv`), pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0. Phần bắt buộc chạy offline, không có API key. Bonus B3 dùng venv riêng (ngoài repo) cài `lab/config/requirements-live.txt`: langchain 1.5.2, langchain-core 1.8.5, langchain-openai 1.8.5.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py                     # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt     # 27 passed
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt     # 11 passed
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/tools/test_lab.py -q                      # 58 passed (27 autograder + 11 cá nhân + 20 hạ tầng)

# Bonus (log tách riêng)
python lab/src/bonus_decay.py 2>&1 | tee lab/results/bonus-b2-decay.txt          # B2, offline, xác định
python lab/src/bonus_live.py --dry-run --dataset both --price-in 0.15 --price-out 0.60 \
  --out lab/results/bonus-b3-live-dryrun.txt                                     # B3, venv live, không cần key
python lab/src/bonus_live.py --price-in 0.15 --price-out 0.60 --out lab/results/bonus-b3-live.txt  # B3 thật, cần .env
```

## Thiết kế CP1–CP3

**Ba lớp memory**

| Lớp | Nơi lưu | Phạm vi | Code |
|---|---|---|---|
| Short-term (recent) | `CompactMemoryManager.state[(user, thread)]["messages"]` trên RAM | một thread | `memory_store.CompactMemoryManager.append/context` |
| Persistent | `state_dir/profiles/<user>/User.md` trên đĩa | mọi thread, mọi instance | `memory_store.UserProfileStore` |
| Compact summary | `state[...]["summary"]`, gồm fact, chủ đề và snippet | một thread, bị chặn kích thước | `CompactMemoryManager._compact`, `summarize_messages` |

**Estimator** (`estimate_tokens`): chuẩn hoá NFC, `strip()`, rỗng thì trả 0, ngược lại trả `ceil(len/4)` (≥ 1). Hai agent và benchmark dùng chung đúng một hàm này.

**Định dạng `User.md`**: markdown, mỗi fact một dòng `- <Nhãn> [<key>]: <giá trị>`. Người đọc được và parse lại được (`parse_profile` / `render_profile`). Dòng tự do không đúng format được giữ nguyên khi ghi lại, nên không mất nội dung do người khác viết vào. Chỉ ghi file khi fact thực sự đổi (`upsert_facts`), để memory growth phản ánh thông tin mới chứ không phản ánh số lượt chat. Ví dụ hồ sơ sau suite Standard (781 byte):

```markdown
# User.md — dungct

## Facts
- Tên [name]: DũngCT
- Nơi ở hiện tại [location]: Huế
- Nghề nghiệp hiện tại [profession]: MLOps engineer
- Style trả lời mong muốn [response_style]: Mình vẫn muốn style trả lời ngắn gọn, có bullet và ví dụ thực chiến | Nếu bạn giải thích, hãy trả lời ngắn gọn và có ví dụ thực tế như mình từng nhắc | cách trình bày có ví dụ thực chiến
- Mối quan tâm kỹ thuật [interests]: cà phê sữa đá | chạy bộ | nghe lo-fi buổi tối | AI agent | benchmark memory | markdown | Python | AI ứng dụng
- Đồ uống yêu thích [favorite_drink]: cà phê sữa đá
- Món ăn yêu thích [favorite_food]: mì Quảng
- Thú cưng [pet]: corgi tên Bơ
```

**Trích fact** (`extract_profile_facts` → `extract_profile_updates`): tách câu bằng `vi_text.split_sentences`, rồi xử lý từng câu.

- *Câu hỏi bị bỏ:* câu kết thúc bằng `?` hoặc chứa cụm hỏi như "là gì", "ở đâu", "phải không", "hay không".
- *Tách vế:* tách theo dấu `, ; :` và các liên từ `chứ / nhưng / mà / dù / để / vì / thay vì`. Một vế bị loại nếu chứa dấu hiệu:
  - phủ định hoặc thông tin cũ: "không còn", "không phải", "đừng", "lúc đầu", "trước đó", "ví dụ cũ";
  - nhiễu: "đi họp", "bay ra", "công tác", "câu đùa", "hay là", "chỉ là nơi";
  - người thứ ba: "mẹ mình", "đồng nghiệp", "anh ấy".

  Câu điều kiện bắt đầu bằng "Nếu" / "Giả sử" không sinh fact nơi ở/nghề.
- *Nơi ở:* địa danh từ `find_known_locations`, cần có từ chỉ nơi ở (`ở/sống/sang/về/tại/chuyển`) trong 4 từ đứng trước. Địa danh ngay sau "từ" bị coi là nơi cũ ("từ Huế sang Đà Nẵng" → Đà Nẵng). Nếu trong một tin có nhiều vế khẳng định thì lấy vế cuối cùng. Địa danh ngoài danh sách chỉ được bắt sau "ở"/"tại" với confidence 0.6.
- *Nghề:* cụm role tiếng Anh (`… engineer/manager/analyst/designer…`, tối đa 2 bổ ngữ) hoặc tiếng Việt (`kỹ sư/giáo viên/bác sĩ…`). Role phải đứng **ngay sau** "làm / là / nghề / sang / thành".
- *Field một giá trị* (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng): giá trị mới **thay** giá trị cũ. Đây là cơ chế correction.
- *Field nhiều giá trị* (style trả lời, mối quan tâm): giá trị mới được **cộng dồn**, bỏ bản trùng (casefold), và chỉ giữ N mục mới nhất (style 3, interests 8). Lý do: user nêu preference nhiều lần theo nhiều cách, nên ghi đè sẽ làm mất ý "ngắn gọn" khi lượt sau chỉ nói "gọn". Giới hạn N chặn file phình to.
- Mỗi fact có **confidence**. Advanced chỉ ghi fact có `confidence >= config.confidence_threshold` (mặc định 0.7). Xem phần bonus B1.

**Tách user/thread và bảo vệ đường dẫn**

- Cả hai agent khoá lịch sử theo `(user_id, thread_id)`, nên hai user dùng trùng tên thread vẫn không thấy lịch sử của nhau (test `test_same_thread_name_is_isolated_between_users`). Counter vẫn tính theo `thread_id` như interface yêu cầu.
- `UserProfileStore.path_for`:
  - ID an toàn (`[\w-][\w.-]{0,63}`) được dùng nguyên văn.
  - ID khác (`../../x`, `C:/x`, `a/b`) được đổi thành slug kèm 8 ký tự SHA-1 của ID gốc, nên không thoát khỏi `root_dir` và `a/b` ≠ `a_b`.
  - Lớp kiểm tra thứ hai: `resolve().is_relative_to(root)`.

**Luồng một lượt của Advanced** (`AdvancedAgent._reply_offline`):

1. Trích fact và lọc theo confidence.
2. `upsert_facts` vào `User.md`.
3. Append tin nhắn user vào compact memory (có thể kích hoạt compact).
4. Đo prompt: `User.md + summary + recent`. Message hiện tại đã nằm trong recent nên chỉ được đếm đúng một lần.
5. Sinh câu trả lời từ hồ sơ đọc lại từ đĩa.
6. Append câu trả lời và cộng counter.

Không có system prompt trong chế độ offline, ở cả hai agent.

**Câu trả lời offline** (`answer_from_facts`, dùng chung cho cả hai agent để so sánh công bằng): nếu tin nhắn là câu hỏi hoặc yêu cầu "nhắc lại / tóm tắt", agent nhận diện field được hỏi bằng từ khoá ("tên", "nghề", "ở đâu/nơi ở/sống", "style/kiểu trả lời", "quan tâm", "uống", "món ăn", "nuôi") rồi trả lời dạng bullet `- Nhãn: giá trị`. Các tin nhắn khác chỉ nhận câu "Đã ghi nhận.". Baseline dùng cùng hàm này nhưng fact chỉ lấy từ tin nhắn **trong thread hiện tại**, nên nó nhớ trong thread và quên ở thread mới. Agent không bao giờ nhận `expected_contains`.

**Compact** (`CompactMemoryManager`):

- Sau mỗi `append`, nếu `tokens(summary) + Σ tokens(messages) > threshold` và còn message ngoài phần `keep_messages` thì nén: phần cũ chuyển vào summary, giữ nguyên chính xác `keep_messages` message gần nhất.
- Summary có ba phần, đều bị chặn kích thước:
  1. `Fact:` gộp với fact của summary trước, nên fact đầu thread sống sót qua nhiều lần nén.
  2. `Chủ đề:` 12 thuật ngữ riêng xuất hiện nhiều nhất (NASA, Artemis III, X-59, WMO…).
  3. Tối đa 6 snippet, mỗi snippet ≤ 12 từ đầu của tin nhắn user.
- `compactions` chỉ tăng khi thật sự có message bị nén. Ngưỡng là điều kiện kích hoạt chứ không phải trần cứng: một message dài hơn ngưỡng vẫn được giữ nguyên trong recent.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (estimator ~4 ký tự/token, `compact_threshold_tokens=600`, `keep_messages=4`, `confidence_threshold=0.7`).

**Standard**: `conversations.json`, 10 conversation, 101 lượt, 14 câu recall.

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2319 |                     10310 |                      0 |               1    |                       0 |             0 |
| Advanced |                2611 |                     27223 |                      1 |               4.96 |                     781 |             0 |

**Long-context stress**: `advanced_long_context.json`, 1 conversation, 16 lượt, 3 câu recall.

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2746 |                     22163 |                      0 |               1    |                       0 |             0 |
| Advanced |                2891 |                     10131 |                      1 |               4.67 |                     651 |            14 |

**Cách tính** (`lab/src/benchmark.py`):

- **Recall**:
  - Chuẩn hoá NFC và `casefold()` cả câu trả lời lẫn chuỗi kỳ vọng.
  - Đủ mọi chuỗi kỳ vọng = 1, có một phần = 0.5, không có chuỗi nào = 0. Danh sách kỳ vọng rỗng = 0.
  - Recall của suite là trung bình trên mọi câu recall.
- **Quality (0–5)** = `3 × coverage + 1 × concise + 1 × informative`:
  - `coverage`: tỉ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời.
  - `concise`: 1 nếu câu trả lời ≤ 80 token, 0.5 nếu ≤ 160 token, ngược lại 0. Lý do: user trong dataset yêu cầu trả lời ngắn gọn.
  - `informative`: 1 nếu câu trả lời không rỗng và không phải dạng "chưa có thông tin / không biết".

  Đây là heuristic chuỗi, **không** phải đánh giá ngữ nghĩa của một model thật. Baseline được 1 điểm vì nó trả lời ngắn nhưng không có thông tin. Advanced mất 0.5 ở 3 câu vì câu trả lời về style trích lại nguyên văn 3 câu preference dài hơn 80 token.
- **Agent tokens only**: Σ `estimate(user) + estimate(response)` của **mọi** lượt (training và recall), mỗi message tính một lần.
- **Prompt tokens processed**: Σ context thực sự dùng ở từng lượt. Với Baseline là toàn bộ lịch sử thread cộng message hiện tại; với Advanced là `User.md + summary + recent`.
- **Memory growth**: Σ trên mọi user của suite (kích thước profile sau − trước). Baseline = 0.
- **Compactions**: Σ trên mọi training thread và recall thread.

**Giao thức**:

- Hai agent nhận cùng conversation theo cùng thứ tự.
- Mỗi conversation dùng training thread `<user>:<idx>:<id>:train`. Ngay sau đó, mỗi câu recall chạy trên một thread mới `…:recall:<k>`.
- Hồ sơ Advanced được giữ qua các conversation trong cùng suite.
- Mỗi suite và mỗi agent dùng `tempfile.TemporaryDirectory()` cùng `dataclasses.replace(config, state_dir=…)`, nên mọi lần chạy bắt đầu sạch và không đụng vào `state/` thật.

**Đối chiếu hai lần chạy**: chạy `python lab/src/benchmark.py` lần hai rồi `diff` với `lab/results/benchmark.txt`: hai output giống hệt nhau từng byte, kể cả phần chi tiết recall. Lý do: offline hoàn toàn xác định, không có random, không gọi mạng, state tạm luôn mới.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced ghi fact xuống `User.md` ngay trong lượt user nói. Ở thread mới, kể cả với một `AdvancedAgent` mới tạo từ cùng `state_dir`, agent đọc lại hồ sơ từ đĩa (`profile_store.facts`), nên đạt recall 14/14 câu ở Standard và 3/3 câu ở Stress. Baseline chỉ có lịch sử trên RAM theo thread, nên ở thread recall mới nó trả "Chưa có thông tin về: …" và đạt recall 0. Correction được xử lý đúng:

- Huế thay Đà Nẵng (conv-03).
- MLOps engineer thay backend engineer (conv-06).
- Đà Nẵng thay Huế (stress).
- "Hà Nội chỉ là nơi bay ra họp" và "product manager chỉ là câu đùa" không ghi đè hồ sơ. Câu recall stress số 2 trả `Đà Nẵng / MLOps engineer` và không nhắc Huế, Hà Nội hay product manager.

**Vì sao Advanced tốn hơn ở hội thoại ngắn (Standard: 27,223 so với 10,310 prompt token, tức ×2.6).**

- Mỗi conversation Standard chỉ khoảng 10 lượt ngắn, nên lịch sử chưa bao giờ vượt ngưỡng 600 token: 0 lần compact và compact không tiết kiệm được gì.
- Advanced lại đưa `User.md` (khoảng 150–160 token khi đầy) vào **mọi** lượt, gồm 101 lượt training và 14 lượt recall. Chênh lệch 16,913 token xấp xỉ 115 lượt × ~147 token hồ sơ trung bình.
- Ở các thread recall, Baseline gần như không tốn gì vì thread rỗng, trong khi Advanced vẫn phải mang hồ sơ.
- Đổi lại, recall tăng từ 0 lên 1. "Agent tokens only" chỉ chênh 13% (2,611 so với 2,319), vì câu trả lời recall của Advanced dài hơn. Phần còn lại là cùng câu "Đã ghi nhận.".

**Compact trên thread dài (Stress: 10,131 so với 22,163, tức −54%).** Prompt từng lượt:

| Lượt | 1 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|
| Baseline | 187 | 657 | 1338 | 1961 | 2525 |
| Advanced | 261 | 515 | 677 | 661 | 657 |

- Baseline tăng tuyến tính theo số lượt, nên tổng prompt tăng bậc hai.
- Advanced ổn định quanh 650 token mỗi lượt: hồ sơ ~136, summary ~235, recent 4 message.
- Advanced đắt hơn ở lượt 1, khi hồ sơ đã có mà chưa có gì để nén. Từ lượt 4 trở đi nó rẻ hơn, và chênh lệch tiếp tục mở rộng theo độ dài thread.
- Cả 14 lần compact đều ở training thread: gần như mỗi lượt sau khi vượt ngưỡng, vì mỗi tin stress dài khoảng 150–300 token. Thread recall ngắn nên không compact.
- Summary cuối vẫn giữ `Fact: Tên=DũngCT Stress; Nơi ở hiện tại=Đà Nẵng; …` và `Chủ đề: NASA, Artemis III, X-59, WMO, BC, …`.

**Memory growth, rủi ro và giới hạn**

- *Tăng trưởng:* hồ sơ đạt 781 byte (Standard) và 651 byte (Stress). Kích thước bị chặn nhờ field một giá trị và giới hạn N mục cho field nhiều giá trị. Không có giới hạn này, mỗi câu nêu preference sẽ làm file dài thêm, và chi phí prompt của mọi lượt tương lai tăng theo.
- *Fact sai bị lưu bền:* nếu heuristic hiểu sai một câu, fact sai được đưa vào **mọi** prompt và mọi thread về sau, cho đến khi có correction. Ví dụ đã gặp: trước khi sửa, "Mình nghĩ đây là phần sinh viên học được…" bị ghi thành nghề "sinh viên học". Persistent memory khuếch đại cả lỗi trích xuất.
- *Interests lẫn hạng mục:* "Mối quan tâm kỹ thuật" có cả "cà phê sữa đá" và "chạy bộ", vì mọi câu "mình thích X" đều được tính. Recall theo chuỗi vẫn đạt, nhưng ý nghĩa chưa chính xác.
- *Summary mất thông tin:* snippet chỉ giữ 12 từ đầu và tối đa 6 mục, nên chi tiết như "Mach 1.1" hay "80% El Nino" bị mất. Chỉ fact profile và tên chủ đề sống sót. Summary cũng lặp lại fact đã có trong `User.md` (dư khoảng 100 token mỗi lượt). Đánh đổi lại là thread vẫn tự đủ thông tin khi dùng `CompactMemoryManager` độc lập.
- *Giới hạn của so khớp chuỗi:* recall bằng chuỗi con không phát hiện được câu trả lời liệt kê cả giá trị cũ lẫn giá trị mới. Vì vậy test của tôi kiểm tra thêm rằng giá trị cũ **không** xuất hiện, cả trong câu trả lời lẫn trong `User.md`.
- *Heuristic tiếng Việt dễ vỡ:* cách nói chưa gặp ("dọn ra Hà Nội", "đang theo nghề may") có thể bị bỏ sót. Địa danh ngoài danh sách chỉ đạt confidence 0.6, nên mặc định không được ghi.
- *Phạm vi của số đo:* token là ước lượng theo ký tự, không phải hoá đơn API. Response offline chỉ là template, không đo được chất lượng một LLM thật.

**Test cá nhân** (`lab/tests/student/test_agents.py`, 11 test: 6 cho phần bắt buộc + B1, 5 cho bonus B2/B3; log ở `lab/results/pytest-student.txt`). Toàn bộ dùng `tmp_path`, không cần key/mạng, và dùng tên/địa danh ngoài dataset:

1. `test_user_markdown_read_write_edit`: đọc user chưa có file trả `""`; ghi/đọc; `edit_text` chỉ thay lần xuất hiện **đầu** ("Cần Thơ" xuất hiện 2 lần); chuỗi không có hoặc user chưa có file thì trả False; tách hai user; `file_size` theo byte UTF-8; instance mới đọc lại được; ID không an toàn nằm trong root và `a/b` ≠ `a_b`.
2. `test_compact_trigger`: ≥ 2 lần compact; recent giữ đúng nội dung và thứ tự; dòng `Fact:` của summary còn tên, nơi ở và nghề (chữ thường "data analyst") từ tin đầu tiên; summary ngắn hơn 1/4 phần lịch sử bị thay; thread khác không bị ảnh hưởng.
3. `test_cross_session_recall`: các correction (Cần Thơ → Vũng Tàu, data analyst → product designer), nhiễu ("Singapore chỉ là nơi đi công tác"), một câu hỏi chứa địa danh cũ, và một user khác. Sau khi tạo lại instance, hỏi ở thread mới phải có giá trị mới, **không** có giá trị cũ/nhiễu/của user khác, và `User.md` cũng không chứa giá trị cũ. Baseline nhớ trong thread cũ, quên ở thread mới, không tạo hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt. Prompt của Advanced < 1/2 Baseline; tổng prompt bằng tổng `prompt_tokens` từng lượt (không bỏ lượt); prompt mỗi lượt bị chặn trên; token hội thoại khác token prompt; fact ở lượt 1 vẫn trả lời được sau khi compact.
5. `test_confidence_threshold_filters_uncertain_facts` (bonus B1).
6. `test_same_thread_name_is_isolated_between_users`: hai user dùng chung tên thread, ở cả hai agent.
7. `test_decay_forgets_fact_not_repeated_within_ttl` (B2, thời gian).
8. `test_decay_frequency_extends_retention` (B2, tần suất + khôi phục từ archive).
9. `test_decay_is_per_item_for_multi_value_fields_and_off_by_default` (B2).
10. `test_live_mode_sends_memory_layers_and_uses_provider_usage` (B3).
11. `test_live_mode_falls_back_offline_and_respects_force_offline` (B3).

**Kiểm tra test có bắt lỗi** (mutation test trên bản copy tạm, không sửa repo). Cả 5 biến thể cố ý sai đều bị test cá nhân từ chối:

| Biến thể sai | Test bắt được |
|---|---|
| Baseline dùng chung một session cho mọi thread | `test_cross_session_recall` |
| Advanced không đọc `User.md` khi trả lời | 4 test |
| Compact làm mất fact của summary trước | `test_compact_trigger` |
| Không bao giờ compact | `test_compact_trigger`, `test_compact_reduces_prompt_load…` |
| Bỏ qua correction (giá trị đầu tiên thắng) | `test_cross_session_recall` |

Mutation cho phần bonus (cùng cách làm, file được khôi phục sau mỗi lần): 8/8 bị bắt. Các biến thể: bỏ tăng retention theo tần suất; bỏ bảo vệ `name`; decay theo cả field thay vì từng item; không khôi phục số lần nhắc từ archive; không gọi `sweep`; live không đưa `User.md` vào system prompt; live bỏ qua usage của provider; dựng model live dù `force_offline=True`.

**Các lỗi đã tìm, cách sửa và bằng chứng kiểm lại**

- **Nơi ở bị nhận nhầm thành "Artemis III" và "RAG".** Fallback địa danh ban đầu bắt mọi cụm in hoa sau "về"/"sang", nên "đọc về Artemis III", "học về RAG" và "chuyển sang MLOps" đều bị nhận là nơi ở. Hậu quả: ở lượt 1 của stress, ứng viên sai "Artemis III" (đứng sau trong câu) thay chỗ "Huế". Vì ứng viên đó có confidence 0.6 và bị lọc ở ngưỡng 0.7, fact "Huế" bị mất. Cách sửa: fallback chỉ nhận cụm in hoa sau "ở"/"tại"; "sang"/"về" chỉ được chấp nhận cho địa danh có trong danh sách đã biết. Kiểm lại: chạy lại trích xuất trên toàn bộ 117 lượt của hai dataset. Chỉ còn địa danh thật theo đúng thứ tự correction: Đà Nẵng → Huế (Standard), Huế → Đà Nẵng (Stress).
- **Nghề bị ghi thành "sinh viên học".** Câu "đây là phần sinh viên học…" bị hiểu là nghề. Cách sửa: role phải đứng ngay sau "làm / là / nghề / sang / thành".
- **Mutation lọt qua test.** Sau khi thêm lớp "Chủ đề" vào summary, mutation "compact làm mất fact cũ" không còn bị bắt: tên in hoa "Quốc Bảo" vẫn sống sót nhờ lớp chủ đề. Cách sửa: test kiểm tra riêng dòng `Fact:` và thêm một fact chữ thường ("data analyst"). Chạy lại mutation test thì bắt được cả 5 biến thể.
- **Baseline quét lại toàn bộ lịch sử mỗi lượt (O(n²)).** Test thread dài mất 6.8 giây. Cách sửa: cache fact theo session và cập nhật dần, hành vi không đổi. Test còn 1.05 giây, benchmark cho output y hệt.

## Bonus và tự đánh giá

- **B1 — Confidence threshold (có làm).** Mỗi fact có confidence:

  | Loại fact | Confidence |
  |---|---:|
  | Tên viết hoa sau "tên là", đồ uống/món ăn nói rõ "yêu thích là" | 0.95 |
  | Địa danh đã biết | 0.9 |
  | Nghề | 0.85 |
  | Style | 0.8 |
  | Mối quan tâm, "mình vẫn uống X" | 0.75 |
  | Địa danh ngoài danh sách, tên viết thường | 0.6 |

  Advanced chỉ ghi fact có `confidence >= LabConfig.confidence_threshold`. Đối chứng trong `test_confidence_threshold_filters_uncertain_facts`: câu "Mình đang sống ở Ninh Bình." **không** được ghi ở ngưỡng 0.7 (hồ sơ 0 byte) nhưng được ghi ở ngưỡng 0.5, và lúc đó recall trả "Ninh Bình". Ở ngưỡng 0.7, "Đà Lạt" (địa danh đã biết) vẫn được ghi. Lợi ích: giảm fact rác như "Artemis III". Rủi ro: bỏ lỡ fact đúng nhưng diễn đạt lạ, nên recall có thể giảm.
- **B2 — Memory decay có kiểm soát (có làm).** Code ở `lab/src/memory_decay.py`, bật bằng `AdvancedAgent(config, decay=DecayPolicy(...), clock=...)`. **Mặc định tắt**, nên mọi số liệu CP4 không đổi (benchmark chạy lại giống hệt từng byte).
  - *Cơ chế.* Mỗi fact (với `interests`/`response_style` thì mỗi item) có `last_seen` và `mentions`, lưu ở `memory_meta.json` cạnh `User.md`. Fact bị quên khi `now − last_seen > retention(mentions)`, với `retention = base_ttl × (1 + reinforce × (mentions − 1))`. Như vậy nhắc 3 lần thì giữ 3 × TTL.
  - *Kiểm soát rủi ro.* `name` được bảo vệ, không bao giờ decay. Fact bị quên được chuyển vào archive chứ không xoá; nhắc lại thì khôi phục kèm số lần nhắc cũ + 1. Fact chưa có metadata (ghi tay, hoặc ghi trước khi bật decay) được tính là vừa thấy, không bị xoá ngay. Chỉ lời khẳng định của user mới gia hạn fact; câu hỏi không gia hạn, để fact không sống mãi chỉ vì agent hay đọc nó.
  - *Test xác định.* Đồng hồ được tiêm vào. Test 7 kiểm biên TTL: ngày 10 còn, ngày 10.01 mất, `name` vẫn còn ở ngày 500. Test 8 kiểm tần suất: nhắc 3 lần còn ở ngày 32 và mất ở ngày 32.5, trong khi fact nhắc 1 lần mất ở ngày 15; nhắc lại thì `mentions` = 4. Test 9 kiểm decay theo từng item, và khi tắt decay thì không có file metadata.
  - *Tác động recall* (`lab/results/bonus-b2-decay.txt`, Standard dataset, conversation i ở ngày (i−1)×3):

    | Policy | Recall (hỏi ngay) | User.md (bytes) | Recall (hỏi trễ 30 ngày) | User.md (bytes) |
    |---|---:|---:|---:|---:|
    | Tắt decay | 1.000 | 781 | 1.000 | 781 |
    | TTL 7 ngày | 0.857 | 397 | 0.214 | 54 |
    | TTL 14 ngày | 0.964 | 602 | 0.500 | 212 |
    | TTL 30 ngày | 1.000 | 781 | 0.679 | 290 |

  - *Nguy cơ quên fact còn đúng.* Đây chính là điều đo được. Với TTL 7 ngày, "mì Quảng", "corgi" và "ngắn gọn" bị quên trước khi được hỏi ở conv-08 và conv-10, dù user chưa từng đính chính. Món ăn và thú cưng chỉ được *khẳng định* (trích thành fact) một lần ở conv-04. Các lần nhắc sau, như "Buổi trưa mình ăn mì Quảng…" (conv-08) hay "Con corgi Bơ dạo này hay phá…" (conv-06), không được trích thành fact nên không gia hạn. Đây là điểm yếu: việc gia hạn phụ thuộc vào bộ trích xuất. Một cải tiến hợp lý là gia hạn cả khi giá trị đã lưu xuất hiện nguyên văn trong lời user. Hỏi trễ 30 ngày thì ngay cả TTL 30 ngày cũng mất món ăn, thú cưng và style. Trên dataset này decay chỉ làm giảm recall, vì correction đã được xử lý bằng cách thay giá trị cũ, nên không có fact "cũ mà chưa đính chính" nào để decay dọn hộ. Lợi ích duy nhất là `User.md` nhỏ hơn: 781 → 397 byte, tức prompt rẻ hơn mỗi lượt. Bật `reinforce` gần như không đổi kết quả trên dataset này (17 so với 18 fact bị quên), vì user hiếm khi nhắc lại đúng giá trị cũ. Hiệu ứng tần suất được chứng minh bằng test 8, không phải bằng dataset.
  - *Kết luận.* Decay chỉ nên bật cho hồ sơ sống lâu, nơi `User.md` phình to và sở thích cũ hết liên quan. Khi đó nên dùng TTL ≥ 30 ngày, bảo vệ thêm các field ổn định (nơi ở, nghề), và hỏi xác nhận ("trước đây bạn nói X, còn đúng không?") thay vì im lặng quên.
- **B3 — Live mode (có làm code, test và dry run; chưa có log LLM thật vì không có API key).**
  - *Code dùng provider config.* `_maybe_build_langchain_agent` gọi `build_chat_model(self.config.model)` (FROZEN), nên đọc `LLM_PROVIDER`/`LLM_MODEL`/key từ `.env` và hỗ trợ cả 6 provider. Live chỉ bật khi `config.live_mode` đúng và không `force_offline`; test và benchmark luôn offline, người chấm không cần key.
  - *Thiết kế.* Ba lớp memory vẫn do code quản lý: trích fact, ngưỡng confidence, correction, compact. LLM chỉ sinh câu trả lời, mỗi lượt đúng một lời gọi. Advanced gửi system prompt (hướng dẫn + `<user_profile>` + `<thread_summary>`) cộng recent messages; Baseline gửi toàn bộ lịch sử thread. `prompt_tokens` lấy theo input tokens provider báo về (`input_tokens_from_usage`), thiếu thì dùng estimator. Lỗi provider thì fallback sang câu trả lời offline, chỉ ghi tên lớp lỗi.
  - *Kiểm chứng không cần key.* Test 10–11 dùng model giả để kiểm: `User.md` có trong system prompt ở thread mới, token theo usage của provider, Baseline không thấy hồ sơ, fallback không làm lộ message lỗi, và `force_offline` thắng `.env`. Ngoài ra `bonus_live.py --dry-run` chạy toàn bộ benchmark qua LangChain thật (`BaseChatModel` giả, không gọi mạng), và tôi kiểm thêm `build_chat_model` dựng đúng `ChatOpenAI(gpt-4o-mini)` từ config. Log ở `lab/results/bonus-b3-live-dryrun.txt`, ghi rõ ở đầu file rằng đây **không** phải kết quả LLM thật.
  - *Log đã loại secret.* `.env` nằm trong `.gitignore`. `bonus_live.py` thay mọi key đã biết (biến `*_API_KEY`/`*_TOKEN`/`*_SECRET`) và mọi chuỗi có dạng key bằng `[REDACTED]` trước khi in hay ghi file; dry run với key giả xác nhận key không xuất hiện trong log. Khi live chưa bật, script thoát mã 2 và không in số liệu live nào.
  - *So sánh offline/live.* Chưa có số liệu LLM thật. Tái hiện bằng lệnh `bonus_live.py` ở đầu báo cáo, sau khi điền `.env`. Từ dry run rút ra một điểm chi phí quan trọng: câu trả lời live dài sẽ được đưa lại vào recent messages. Model giả trả về cả hồ sơ ở mỗi lượt, đẩy prompt của Advanced từ 27.223 lên 59.829 token và gây 16 lần compact trên Standard. Vì vậy system prompt yêu cầu trả lời tối đa 3 câu.
  - *Chi phí.* Mỗi lượt là một lời gọi model. Standard gồm 115 lời gọi mỗi agent (101 lượt + 14 câu recall). Chi phí ≈ input tokens × giá input + output tokens × giá output; cột chi phí được tính khi truyền `--price-in/--price-out`. Theo số đo offline, Advanced tốn input hơn Baseline ở hội thoại ngắn (27.223 so với 10.310 token) nhưng rẻ hơn ở thread dài (10.131 so với 22.163).
  - *Rủi ro.* (1) Không xác định: kể cả temperature 0, câu trả lời có thể đổi giữa các lần chạy. (2) LLM diễn đạt lại ("cafe sữa đá") làm recall theo chuỗi con tụt dù trả lời đúng. (3) Riêng tư: `User.md` được gửi cho provider bên thứ ba. (4) Prompt injection: style được lưu gần nguyên văn lời user rồi đưa vào system prompt; giảm thiểu bằng cách bọc trong thẻ và dặn model coi đó là dữ liệu. (5) Độ trễ, quota và lỗi mạng; đã có fallback offline.

**Tự chấm**

| Mã | Tiêu chí | Tự chấm | Ghi chú |
|---|---|---:|---|
| C1 | Estimator | 5/5 | test cp1 pass |
| C2 | CRUD + path | 10/10 | slug + hash, test containment |
| C3 | Compact | 15/15 | fact kế thừa qua nhiều lần nén; summary bị chặn |
| C4 | Baseline | 10/10 | |
| C5 | Persistent recall | 15/15 | |
| C6 | Correction / nhiễu / tách user | 10/10 | đạt trên dataset và ca ngoài dataset (test correction/isolation) |
| C7 | Chỉ số | 10/10 | đủ 6 cột, công thức quality và phạm vi đo được ghi rõ |
| C8 | Giao thức | 10/10 | test spy pass; chạy 2 lần cho kết quả giống hệt |
| C9 | Test cá nhân | 5/5 | 11 test; mutation bị bắt 5/5 (bắt buộc) và 8/8 (bonus) |
| C10 | Báo cáo | 10/10 | đủ các mục theo template |
| **Tổng** | | **100/100** | |
| B1 | Confidence threshold | +2/2 | có đối chứng ngưỡng 0.7 so với 0.5 |
| B2 | Memory decay | +3/3 | test thời gian/tần suất xác định; log tác động recall; phân tích nguy cơ quên fact đúng |
| B3 | Live mode | +2/4 | code theo provider config, test, dry run, log đã redact, chi phí/rủi ro; **thiếu log so sánh với LLM thật** (không có API key) |
| **Bonus** | | **+7/10** | |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code trong VS Code hỗ trợ và hướng dẫn viết code, test và báo cáo. Tự review toàn bộ code, test và số liệu trước khi nộp. Mọi số liệu được lấy từ log chạy thật trong `lab/results/`, không bịa hay sửa tay.
- **Cách kiểm chứng:** 58/58 test pass; `check_frozen` OK; benchmark chạy 2 lần giống hệt từng byte (cả trước và sau khi thêm bonus); log B2 chạy 2 lần giống hệt; mutation test 5/5 (bắt buộc) và 8/8 (bonus); đọc trực tiếp output trích xuất trên toàn bộ 117 lượt dataset và `User.md` cùng summary sinh ra.
- **Tài liệu:** `docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md` và helper `lab/src/vi_text.py`. Không dùng thư viện hay dịch vụ ngoài cho phần bắt buộc. Bonus B3 dùng LangChain theo `requirements-live.txt`, cài trong venv riêng.
- **Khó khăn và quyết định thiết kế:**
  - Phân biệt nơi ở với địa danh nhắc tới cho vui (họp, đùa, ví dụ cũ, "từ X sang Y") bằng heuristic theo vế câu, thay vì theo cả câu.
  - Cộng dồn preference thay vì ghi đè, để không mất ý "ngắn gọn".
  - Giữ summary có kích thước bị chặn, để compact thực sự giảm prompt mà vẫn giữ fact.
  - Chấp nhận Advanced tốn hơn ở hội thoại ngắn, vì đó là cái giá của việc nhớ qua phiên.
