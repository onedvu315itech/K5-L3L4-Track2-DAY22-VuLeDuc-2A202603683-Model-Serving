# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Vũ Lê Đức (2A202603683) · Máy: Windows 11, AMD Ryzen 5 7520U (4 nhân Zen 2 / 8 luồng, Radeon 610M iGPU, chạy CPU thuần `n_threads = 4`), 16 GB RAM · Engine + phiên bản: llama.cpp b13070 (1.1.1-dev, commit b40e0def7, `llama-server`)
Model: Qwen3-0.6B (`--tier smoke`; đã thử trước Qwen3-8B-Q4_K_M trên CPU: prefill lạnh ~3k token mất 260,8 s = 11,61 tok/s, TTFT có cache mất 12,55 s, decode 1,71–2,09 tok/s nên vượt xa ngân sách thời gian lab và không có file `Qwen3-8B-base.kld`) · Ngày đo: 08/12/2026

## Khuyến nghị

Trên laptop Windows 11 chạy CPU thuần AMD Ryzen 5 7520U (4 nhân / 8 luồng, không GPU rời), khuyến nghị dùng `llama-server` (`llama.cpp b13070`) với bản **`Qwen3-0.6B-Q8_0`**, bố cục prompt **A** (đặt khối cố định ~3.000 token gồm system + luật + 18 tool ở đầu), và **`-np 4`** nếu ưu tiên hấp thụ tải dồn để giữ `TTFT p95 ≤ 15 s` (đạt **knee = 0,04 req/s** với `TTFT p95 = 11,08 s`, throughput hoàn thành `0,039 req/s` / `1,25 tok/s`), hoặc **`-np 1` / `-np 2`** nếu ưu tiên nhịp stream (`-np 1` giữ `ITL p50 = 160–170 ms`, goodput cao nhất `0,017 req/s`; `-np 2` đạt throughput hoàn thành cao nhất `0,148 req/s` với `TTFT p50 = 4,78–7,84 s` nhưng `TTFT p95 = 17,35–42,25 s` vượt 15 s). Bản **`Qwen3-0.6B-Q8_0` QUA gate** (`mean KLD = 0,0013 ≤ 0,05`, trùng top-1 `97,60 % ≥ 90 %`, điểm tiếng Việt `22/30 = 73,3 %`, tụt `0,0` điểm so với `BF16`); không chọn `Qwen3-0.6B-Q4_K_M` dù decode nhanh hơn 71 % (`35,3` vs `20,6` tok/s) vì **TRƯỢT** cả cửa 1 lẫn cửa 3 (tụt xuống `17/30` câu tiếng Việt).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 (ưu tiên knee TTFT p95 ≤ 15 s; chọn 1 nếu ưu tiên ITL ~160 ms) | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.04 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 15 s · ITL ≤ 150 ms | |

## 1 · KV calculator

Công thức cho kiến trúc GQA chuẩn (không MLA, không sliding-window, không hybrid linear attention):

`bytes/token = 2 (K và V) × num_hidden_layers × num_key_value_heads × head_dim × bytes_per_element`

Với `f16` (2 byte/phần tử), kết quả tính trên 5 cấu hình Qwen3 (`-c 4096`):
- **Qwen3-0.6B & Qwen3-1.7B** (28 layers, 8 KV heads, head_dim 128): **114.688 B/token** (112 KiB/token) → **448,0 MiB** ở `-c 4096` (3.584,0 MiB ở 32k).
- **Qwen3-4B & Qwen3-8B** (36 layers, 8 KV heads, head_dim 128): **147.456 B/token** (144 KiB/token) → **576,0 MiB** ở `-c 4096` (4.608,0 MiB ở 32k).
- **Qwen3-14B** (40 layers, 8 KV heads, head_dim 128): **163.840 B/token** (160 KiB/token) → **640,0 MiB** ở `-c 4096` (5.120,0 MiB ở 32k).

Đối chiếu thực tế với `llama-server` ở `-c 4096`, `-np 1` (`results/kv.json`):
- Với `Qwen3-0.6B-Q4_K_M.gguf`:
  - **KV `f16`** (`2` B/phần tử): tính **448,00 MiB**, server báo **448,0 MiB** → lệch **0,00 %**.
  - **KV `q8_0`** (`34/32 = 1,0625` B/phần tử, 32 int8 + 1 scale fp16): tính **238,00 MiB**, server báo **238,0 MiB** → lệch **0,00 %**.
  - **KV `q4_0`** (`18/32 = 0,5625` B/phần tử, 16 byte nibble + 1 scale fp16): tính **126,00 MiB**, server báo **126,0 MiB** → lệch **0,00 %**.
- (Kiểm tra bổ sung trước đó trên `Qwen3-8B-Q4_K_M.gguf` ở `-c 4096` cũng khớp 100 %: `f16` **576,00 / 576,0 MiB**, `q8_0` **306,00 / 306,0 MiB**, lệch **0,00 %**.)

Số tính và số server cấp phát khớp tuyệt đối (0 %) vì dòng Qwen3 dùng full GQA đồng nhất ở mọi layer, không có layer tuyến tính hay sliding window.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Bố cục A (đặt khối cố định ~3.000 token gồm system prompt + luật + 18 tool schema ở đầu, giờ và câu hỏi ở cuối) tận dụng prefix cache từ lượt 2 trở đi nên chỉ phải prefill vài chục token cuối và cho TTFT thấp hơn B nhiều lần. Bố cục B đặt đồng hồ (đổi mỗi lượt) ngay dòng đầu của system prompt nên phá vỡ prefix match và phải tính lại gần hết ~3.000 token mỗi lượt. Ban đầu dễ kỳ vọng `--cache-reuse 256` sẽ cứu được B bằng KV shifting, nhưng cần kiểm tra `cache_n` và `prompt_n` thực tế.

**Kết quả đo** (`Qwen3-0.6B-Q4_K_M.gguf`, 20 lượt/biến thể, `-np 1`, `results/prompt_order.json`):
- **`A·reuse 0`**: TTFT trung vị **3792** ms (trung bình 3.701 ms), `cache_n` trung vị **2.990** token, chỉ phải tính mới `prompt_n` trung vị **42,5** token.
- **`B·reuse 0`**: TTFT trung vị **30290** ms (trung bình 32.248 ms — chậm hơn A **8,0 lần**), `cache_n` trung vị chỉ **14** token (phần `<|im_start|>system\nGiờ hiện tại: ` đầu câu), phải tính lại `prompt_n` trung vị **3.018,5** token mỗi lượt.
- **`B·reuse 256`**: TTFT trung vị **27604** ms (trung bình 28.598 ms), `cache_n` trung vị vẫn chỉ **14** token và `prompt_n` trung vị vẫn **3.018,5** token.

**Đối chiếu dự đoán & giải thích:** `--cache-reuse 256` **không** cứu được B. Trong `server-context.cpp` của `llama.cpp`, thuật toán reuse chỉ bỏ qua một đoạn token thừa *trong KV cache cũ* để dịch phần đuôi khớp với prompt mới, chứ không bỏ qua token mới bị thay đổi trong prompt mới; do đó ngay khi token chữ số phút của đồng hồ đổi, toàn bộ ~3.000 token cố định phía sau bị chặn không khớp được. Ngược lại, ở thí nghiệm `--trim-demo` (prompt mới *cắt bỏ* dòng ghi chú ca trước ở đầu, giữ nguyên phần sau): với `reuse 0`, server mất **32111** ms (`cache_n = 3`, `prompt_n = 3.000`); nhưng với `reuse 256`, TTFT giảm xuống chỉ còn **502** ms (`cache_n = 3.002`, `prompt_n = 1` — nhanh hơn **64 lần**), chứng minh đúng mục đích của `--cache-reuse` là phục vụ cắt lịch sử hội thoại (context trimming), không phải cứu thứ tự prompt đặt biến động lên đầu.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc `20:05:10`, trước khi đo lúc `21:08:07`): `max_mean_kld` ≤ **0,05**; `min_same_top_pct` ≥ **90 %**; `max_vi_drop_pts` ≤ **5** điểm % so với bản tham chiếu 16-bit (`Qwen3-0.6B-BF16.gguf`). Lý do: Trợ lý Vận hành LogiX-VN cần tra cứu mã đơn, biển số, giờ giao và cộng tải trọng chính xác bằng tiếng Việt nên chỉ chấp nhận bản quant giữ phân phối sát bản gốc và tụt tối đa 1–2/30 câu tiếng Việt.

Kết quả đo (`llama-bench` lặp 5 lần `pp512`/`tg128`, KLD trên 8 chunk × 512 token so với `Qwen3-0.6B-BF16.kld`, và 30 task tiếng Việt `vi_tasks.jsonl`, `results/quant.json`):

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | 99% KLD | PPL ratio | top-1 % | VN /30 (%) | Gate |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen3-0.6B-Q4_K_M` | 0,37 | **35,3 ± 1,4** | 157,4 ± 6,8 | 0,0592 | 0,5048 | 1,0456 | 85,40 % | 17/30 (56,7 %) | **TRƯỢT** (cả cửa 1 & 3) |
| `Qwen3-0.6B-Q8_0` | 0,60 | **20,6 ± 1,5** | 82,1 ± 7,0 | 0,0013 | 0,0126 | 1,0008 | 97,60 % | 22/30 (73,3 %) | **QUA** |
| `Qwen3-0.6B-BF16` | 1,12 | **16,9 ± 0,6** | 121,4 ± 6,1 | 0,0000 | 0,0000 | 1,0000 | 100,00 % | 22/30 (73,3 %) | **QUA** |

**Nhận xét:**
- **Pha được tăng tốc:** Quant hoá giúp **tăng tốc rõ rệt pha decode (`tg128`)** vốn bị giới hạn bởi băng thông bộ nhớ đọc trọng số từng token: từ **16,9** tok/s (`BF16`) → **20,6** tok/s (`Q8_0`, +22 %) → **35,3** tok/s (`Q4_K_M`, +109 %).
- **Pha prefill (`pp512`):** Không tăng đều theo mức nén như decode: trên CPU Ryzen 5 7520U (Zen 2, không có tập lệnh AMX/GPU), `Q8_0` đạt **82,1** tok/s (thấp hơn `BF16` 121,4 tok/s do chi phí giải lượng tử / kernel dot-product int8 trên CPU 4 nhân), còn `Q4_K_M` đạt 157,4 tok/s.
- **Đánh đổi chất lượng (Gate):** Với model nhỏ 0,6B, nén xuống 4-bit (`Q4_K_M`) làm hỏng đáng kể khả năng cộng số và suy luận luật COD/quá tải tiếng Việt (rơi từ 22/30 xuống 17/30, tụt **16,7 điểm %** > ngưỡng 5 %, đồng thời `mean KLD = 0,0592 > 0,05` và `top-1 = 85,4 % < 90 %`). Trong khi đó **`Qwen3-0.6B-Q8_0`** giảm gần một nửa dung lượng đĩa (1,12 → 0,60 GiB), nhanh hơn `BF16` 22 % ở decode và giữ nguyên điểm tiếng Việt **22/30** (`0,0` điểm tụt, `mean KLD = 0,0013`), vượt qua mọi cửa gate.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO và dự đoán trước khi đo:** Từ số đo thực tế ở Bước 2 & 3 trên CPU Ryzen 5 7520U 4 nhân (không GPU rời), ngay cả một lượt đã có sẵn ~3.000 token trong prefix cache vẫn cần ~3,8–6 s để prefill ~42 token mới ở độ sâu ngữ cảnh 3k, và 1 slot decode `Q8_0` có nhịp ~48,5 ms/token (`20,6` tok/s). Vì vậy ngưỡng mặc định 2 s dành cho GPU (như Apple M4) nhỏ hơn cả thời gian phục vụ 1 request rỗng hàng chờ trên CPU; chúng tôi ấn định trước SLO thực tế cho Trợ lý Vận hành chạy trên máy chủ/laptop chỉ có CPU là **TTFT p95 ≤ 15,0 s** (cho phép chờ hàng chờ tối đa ~1–1,5 lần thời gian phục vụ) và **ITL ≤ 150 ms** (tốc độ đọc streaming ≥ 6,7 token/s). Dự đoán: trên CPU 4 nhân vật lý, `-np 1` hoặc `-np 2` sẽ cho knee tốt nhất trên `Qwen3-0.6B-Q8_0`, còn `-np 4` chia sẻ cùng 4 nhân CPU sẽ kéo giãn ITL vượt 150 ms và không tăng được throughput thực.

**Kết quả đo** (`Qwen3-0.6B-Q8_0.gguf`, open-loop Poisson `seed = 22`, 20 request/mức, `n_predict = 32`, `ignore_eos = true`, prefix chung đã warm-up cho mọi slot, `-c = 4096 × -np`, `results/sweep.json`):

- **1 request chạy một mình sau warm-up (`cache_n = 2.986`):** `-np 1` có `TTFT = 3,18 s`, `e2e = 6,92 s`; `-np 2` có `TTFT = 7,58 s`, `e2e = 19,46 s`; `-np 4` có `TTFT = 3,90 s`, `e2e = 8,35 s`.
- **Bảng tóm tắt theo số slot (`-np`):**

| `-np` | `-c` | Knee `TTFT p95 ≤ 15 s` (req/s) | `TTFT p95` theo các mức rate `0,04 / 0,06 / 0,09 / 0,12 …` (s) | `ITL p50` lúc tải nhẹ → tải cao (ms) | Throughput hoàn thành max (req/s) | Goodput hai-SLO max (req/s) |
|---|---|---|---|---|---|---|
| `1` | 4096 | **không đạt** (`None`) | 32,38 / 24,76 / 28,94 / 76,54⚠ | **167 → 193** (thấp nhất: 160 ms ở 0,06/s) | 0,084 (vỡ hàng chờ ở 0,12/s) | **0,0169** (ở 0,09/s) |
| `2` | 8192 | **không đạt** (`None`) | 42,25 / 17,35 / 18,35 / 21,21 / 18,90 (0,16/s) / 35,27⚠ (0,22/s) / 64,19⚠ (0,30/s) | **350 → 280–320** | **0,148** (ở 0,22/s; ổn định tới 0,16/s với 0,139/s) | 0,0088 (ở 0,06/s) |
| `4` | 16384 | **0.04** | **11,08** / 31,04 / 14,35 / 54,59 | **356 → 646–874** | 0,095 (ở 0,12/s) | 0,0059 (ở 0,06/s; ở 0,04/s là 0,0000) |

*(Ký hiệu ⚠: `stable = false`, server hoàn thành < 90 % tốc độ đến sau khi trừ thời gian xả request cuối — hàng chờ đang dài ra.)*

**Phân tích kết quả & cái giá của việc thêm slot (ITL):**
1. **Vì sao `-np 4` là cấu hình duy nhất đạt knee `0.04` req/s theo TTFT p95, trái với dự đoán `-np 1 / 2` thắng:** Với luồng đến Poisson thực (`seed = 22`, không chờ nhau), ngay cả ở tốc độ trung bình rất thấp `0,04 req/s` vẫn xuất hiện cụm 2–3 request đến sát nhau. Ở `-np 1`, request thứ 2–3 bị chặn hoàn toàn ngoài hàng chờ (head-of-line blocking) chờ request trước chạy xong cả `~7–10 s` (prefill + 32 bước decode), đẩy `TTFT p95` (giá trị thứ 19/20) lên `32,38 s` dù `TTFT p50` chỉ `8,55 s`. Ở `-np 4`, cả cụm đến đồng thời được nhận ngay vào 4 slot đã có sẵn prefix cache `2.986` token và gộp batch cùng lúc, kéo `TTFT p95` ở `0,04 req/s` xuống **`11,08 s ≤ 15,0 s`**.
2. **Quy tắc dừng tại điểm trượt đầu tiên:** Ở `-np 4`, mức `0,06 req/s` vọt lên `TTFT p95 = 31,04 s` (> 15 s), rồi mức `0,09 req/s` lại rơi xuống `14,35 s` (< 15 s) do phương sai mẫu nhỏ 20 request; hàm `knee()` dừng đúng ở điểm trượt đầu tiên nên knee là **`0.04` req/s**, không tính điểm "may mắn" `0,09 req/s`.
3. **Cái giá rất đắt ở ITL trên CPU 4 nhân:** Khi 4 slot cùng chạy trên 4 nhân CPU vật lý ở độ sâu ngữ cảnh ~3.000 token (`-c 16384`), băng thông bộ nhớ bị chia sẻ khiến **`ITL p50` tăng từ `160–170 ms` (`-np 1`) lên `280–350 ms` (`-np 2`) và `356–874 ms` (`-np 4`)**. Hệ quả là ngay tại knee `0,04 req/s` của `-np 4`, dù 95 % request đạt `TTFT ≤ 15 s`, mọi request đều vượt ngưỡng `ITL ≤ 150 ms` nên `goodput_rps = 0,000` (trong khi `-np 1` đạt goodput cao nhất `0,0169 req/s` và `-np 2` giữ `TTFT p50 = 4,78–7,84 s` ổn định tới `0,16 req/s`).

![Knee](../results/sweep.svg)

## Giới hạn

1. **Giới hạn phần cứng CPU & lý do chuyển từ `Qwen3-8B` sang `Qwen3-0.6B` (`--tier smoke`):** Máy đo là laptop Windows 11 dùng CPU tiết kiệm điện AMD Ryzen 5 7520U (4 nhân Zen 2, 16 GB RAM, chạy bản build `win-cpu-x64` với `n_threads = 4`, chưa offload Vulkan lên iGPU Radeon 610M). Khi đo thử thực tế `Qwen3-8B-Q4_K_M.gguf` ở Bước 2 (`results/logs/`), một lượt prefill lạnh 3.027 token mất **260,8 s** (`11,61 tok/s`), một lượt đã có prefix cache (`42` token mới) vẫn mất `TTFT = 12,55 s`, và decode chỉ đạt `1,71–2,09 tok/s` (`ITL ≈ 500 ms`) — vừa không đạt SLO tương tác tiêu chuẩn (`TTFT ≤ 2 s, ITL ≤ 100 ms`), vừa cần > 7 giờ để chạy hết 4 bài đo, đồng thời máy không có file `Qwen3-8B-base.kld` (bản 8B BF16 cần ~16 GB không tự tính được trên laptop 16 GB). Việc đo trọn vẹn chuỗi thí nghiệm trên `Qwen3-0.6B` cho phép tự tính base logits `BF16` chuẩn 16-bit nhưng thứ tự tốc độ và mức suy giảm chất lượng của `Q4_K_M` trên 0,6B khắc nghiệt hơn nhiều so với 8B (model 8B thường chịu nén 4-bit tốt hơn 0,6B).
2. **Độ nhiễu hệ điều hành & mẫu nhỏ:** Windows 11 và các tiến trình nền dùng chung CPU/RAM làm thời gian phục vụ dao động giữa các lượt (ví dụ request đơn lẻ sau warm-up của `-np 2` mất `19,46 s` so với `6,92 s` ở `-np 1` và `8,35 s` ở `-np 4`). Mỗi mức rate chỉ bắn `n = 20` request nên `p95` chính là request chậm thứ 19/20 — chỉ cần 2 request rơi trùng một đợt CPU background spike là `p95` nhảy mạnh (như răng cưa `31,04 s → 14,35 s` ở `-np 4`).
3. **Phạm vi bộ kiểm Gate:** Cửa 1 chỉ đo KLD trên 8 chunk × 512 token văn bản LogiX tổng hợp, cửa 3 chỉ gồm 30 câu hỏi ngắn tiếng Việt (sai số 1 câu tương ứng 3,3 điểm %), và chưa đo cửa 2 (needle-in-a-haystack ở ngữ cảnh dài 16k/32k) cũng như chưa thử lượng tử hoá KV cache `q8_0` trong bài sweep nhiều slot.
