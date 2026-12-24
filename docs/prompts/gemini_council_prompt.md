# Prompt: hiện trạng nghiên cứu E2D, để xin ý tưởng mới và chạy council phản biện

> Cách dùng: dán toàn bộ phần dưới dòng kẻ vào Gemini (để sinh ý tưởng) hoặc vào hệ "council" nhiều model (để phản
> biện và chốt). Số liệu tính tới 24/12/2026, lấy từ repo github.com/KenyaWashed/seperated_models, nhánh
> autoresearch/e2d-1.2b.

---

Bạn là một nhóm nghiên cứu gồm nhiều vai, làm việc như một hội đồng (council). Đọc kỹ hiện trạng dưới đây rồi đề xuất
**ý tưởng mới**. Ý tưởng phải chạy được trong ràng buộc tài nguyên đã nêu và có cơ hội thành một đóng góp công bố được.
Đừng đề xuất lại những gì đã thử và thất bại, trừ khi chỉ ra được lý do cụ thể khiến lần thử trước sai.

## 1. Mục tiêu nghiên cứu

**E2D (Ensemble-to-Dense):** ghép nhiều mô hình nhỏ, được huấn luyện độc lập và song song, thành **một** mô hình có
khả năng cạnh tranh với mô hình dense lớn hơn. Luận điểm gốc: compute song song, không cần liên lạc giữa các máy, có
thể biến thành chất lượng ngang với compute tuần tự của một mô hình dense.

## 2. Ràng buộc tài nguyên (bắt buộc)

- Toàn bộ huấn luyện và đánh giá chạy trên **Kaggle**: 2×T4 16 GB, **30 GPU-giờ mỗi tuần**, tối đa 2 phiên GPU và 5
  phiên CPU cùng lúc, mỗi phiên tối đa 12 giờ. Máy local chỉ chạy kiểm tra vài giây với mô hình tí hon.
- Kaggle API thường trả 429 khi tải log; kết quả đọc qua log kernel, không tải được file output.
- Repo công khai, không có API trả phí. Mô hình mở trên Hugging Face, cỡ tới khoảng 9B, dùng được.

## 3. Những gì đã có, theo bốn dòng nghiên cứu

### Dòng A — Quy mô đồ chơi (LM byte-level, chuyên gia d32–d128, K=4–32, huấn luyện từ đầu)

- **Phép ghép width chính xác:** ma trận block-diagonal, hidden state nối dài, GroupRMSNorm, head = trung bình các head.
  Lúc khởi tạo, mô hình ghép **bằng đúng** ensemble trung bình logit. Sau đó chỉ huấn luyện các connector low-rank giữa
  các thành viên ("healing").
- **Cùng wall-clock** (K worker song song): E2D thắng rõ (1.704 vs 1.867 bpb khi grow từ một mô hình).
- **Cùng FLOPs:** ở width 256, nuôi lớn từ một mô hình (Net2Net) thắng E2D. Ở width 512, khi mỗi chuyên gia được huấn
  luyện đủ lâu, E2D thắng lại sát nút (1.502 vs 1.517; dense cùng FLOPs 1.562).
- **Topology quan trọng:**
  - Lợi ích tăng dưới tuyến tính theo số cạnh: ring hoặc hypercube lấy 73–83% lợi ích của all-to-all với 29–43% số
    tham số connector.
  - Cấu trúc quan trọng hơn số cạnh: ring thắng đồ thị ngẫu nhiên cùng 16 cạnh.
  - "Luật bậc": mỗi lần gấp đôi bậc thì khoảng cách còn lại giảm khoảng một nửa.
  - Ở K=32, all-to-all **tệ hơn** ring hay circulant: bậc cố định là đủ ở mọi K.
  - Chuyên gia yếu cần nối ở lớp thấp; chuyên gia mạnh chỉ cần nối ở lớp cao.
- **Kết quả âm:**
  - Chuyên gia huấn luyện tuần tự kiểu boosting cho kết quả tệ hơn chuyên gia độc lập ở mọi khâu.
  - Phân rã một LLM dense đã pretrain thành các khối topology (D2T) phá hỏng mô hình. Sau healing vẫn tệ hơn width
    pruning khoảng 8 lần perplexity.

### Dòng B — E2D-1.2B: model merging trên một base (LiquidAI/LFM2-1.2B)

- **Công thức:** 3 nhánh LoRA r64 (reading/BoolQ; knowledge/ARC, OBQA, SciQ, MMLU-aux; commonsense/WinoGrande,
  HellaSwag), huấn luyện riêng rẽ. Gộp bằng KnOTS-TIES, sau đó distill có kiểm chứng từ từng nhánh kèm mục tiêu
  hidden-state ở các lớp 4/8/12 (Depth-MOPD, 2000 bước). Mô hình cuối có đúng 1,17B tham số như base.
- **Kết quả**, 6 task đã huấn luyện, 1000 item mỗi task:

  | Phương pháp | acc | acc_norm |
  |---|---|---|
  | base | 58.05 | 60.35 |
  | Task Arithmetic | 68.05 | 69.12 |
  | KnOTS-TIES | 69.73 | 69.50 |
  | KnOTS + Depth-MOPD | 71.40 | 69.47 |
  | multi-task LoRA r64 | 71.22 | 69.50 |

  Sai số chuẩn khoảng 0,57 cho mỗi mean.
- **Đánh giá thẳng thắn:**
  - Mọi chênh lệch giữa các phương pháp **biến mất khi chấm bằng acc_norm**.
  - E2D chỉ hòa huấn luyện chung (joint) và tốn compute hơn.
  - Mức +13 điểm so với base đến từ fine-tune trên tập train của chính các benchmark dùng để đo.
  - Trên 4 task chưa thấy (CSQA, SIQA, QASC, PIQA): +4.8 so với base, nhưng multi-task LoRA tăng y như vậy.
  - IFEval và GSM8K không đổi.
- **Tín hiệu đáng chú ý nhất:** trong số item chỉ nhánh commonsense học được, phép merge giữ 43–57%, distill khôi phục
  lên 81%, còn joint chỉ giữ 62%. Mẫu rất nhỏ (13–24 item mỗi nhánh).
- **Kết luận:** chưa đủ để publish. Đây là dòng merging, không phải ensemble-to-dense đúng nghĩa.

### Dòng C — Session 4: E2D đúng tinh thần, ghép các mô hình tí hon đã pretrain

- **Ghép width chính xác** K=3 thành viên Qwen2.5-0.5B (Base, Instruct, Coder). Các thành viên giống hệt nhau về shape
  (D896, L24, H14, KV2) và tokenizer.
- **Buộc chung head với embedding** (hệ số 1/K gộp vào norm cuối) vẫn giữ phép ghép chính xác và chỉ còn 1,48B tham số,
  nhỏ hơn dense Qwen2.5-1.5B (1,54B).
- **Thước đo:** trung bình 10 task zero-shot (ARC-C, ARC-E, WG, BoolQ, MMLU, HellaSwag, CSQA, SIQA, QASC, PIQA), 500 item
  mỗi task, SE khoảng 0,68.

  | Mô hình | Điểm |
  |---|---|
  | Qwen2.5-0.5B (một thành viên) | 51.36 |
  | Ghép chính xác K=3 | 51.78 (tied 51.72) |
  | Thay Coder bằng Qwen2-0.5B (pretrain độc lập) | 51.80 |
  | **Mục tiêu: dense Qwen2.5-1.5B** | **59.98** |
  | Đối chiếu: Qwen3.5-0.8B-Base (đơn, 0,75B) | 53.4 |

  Điểm riêng của Instruct và Coder, và phép ghép K=4, đang chạy.
- **Healing:** cả ba lần thử đều thất bại vì hạ tầng, chưa phải vì ý tưởng.
  - Lần 1: stream FineWeb bị treo tới giới hạn 12 giờ.
  - Lần 2 và 3: OOM trên T4 với tensor fp32 vocab 151.936. Đã sửa: chạy bs=1, chia MinCE theo chunk.
- **Phân tích của nhóm:**
  - Các thành viên gần như chung một lần pretrain, nên tổ hợp chỉ thừa hưởng khoảng 36% compute pretrain của bản 1,5B.
  - Lượng token healing khả thi (10⁷–10⁸) chỉ bù được phần rất nhỏ khoảng thiếu đó.
  - Distill về chính ensemble cho tín hiệu bằng 0 lúc khởi tạo. Cần mục tiêu khác: MinCE, CE thật, KL giảm dần.
  - Văn liệu: growth theo depth (G_stack) thắng growth theo width; biến thể block-diagonal của HyperCloning yếu nhất;
    ensemble thường chỉ hơn thành viên tốt nhất 1–3 điểm.

### Dòng D — Hướng phụ mới: "Merge hay MOPD ở 2B"

- MOPD-Bench (arXiv 2612.36522) đã công bố 18 teacher GRPO: Qwen3.5-2B/4B/9B × {math, code, instruction following,
  ALFWorld, WebShop, Search-QA}.
- Paper báo rằng MOPD cơ bản gần mức teacher trên single-turn, nhưng **suy giảm mạnh trên agent nhiều lượt**.
- Kế hoạch: gộp 6 teacher 2B bằng TA, TIES, KnOTS (và GTA, arXiv 2612.30663, sau khi xác minh được abstract), không
  cần huấn luyện; đo single-turn và ALFWorld, rồi so với số MOPD trong paper. Chưa chạy.

## 4. Câu hỏi cần hội đồng trả lời

1. Trong ràng buộc ở mục 2, có cách nào để một tổ hợp từ các mô hình tí hon **vượt rõ thành viên tốt nhất** (hơn khoảng
   1,5 điểm, vượt nhiễu) và thu hẹp đáng kể khoảng cách tới dense lớn hơn? Hay luận điểm này bất khả thi về nguyên tắc
   ở quy mô của chúng tôi? Nếu bất khả thi, nêu lập luận định lượng.
2. Nên ghép những thành viên nào? Ví dụ các họ khác nhau sau khi căn tokenizer, chuyên gia miền khác nhau, cỡ khác nhau
   kiểu hub to và spoke nhỏ. Ghép kiểu gì: width, depth, hay router hoặc cross-attention kiểu CALM? Và healing bằng tín
   hiệu nào?
3. Kết quả ở quy mô đồ chơi (luật bậc, bậc cố định là đủ, chuyên gia mạnh chỉ cần nối lớp cao) có chuyển sang mô hình
   pretrain không? Thí nghiệm rẻ nhất để kiểm tra là gì?
4. Từ dòng B và D: có phát hiện thực nghiệm nào đủ mới để thành paper workshop hoặc main track? Ví dụ "merge giữ kỹ năng
   agent tốt hơn MOPD", "kiến thức độc quyền mất ở đâu khi merge". Cần thêm thí nghiệm gì?
5. Có hướng nào hoàn toàn khác, nằm ngoài khung của chúng tôi, mà vẫn phục vụ mục tiêu ở mục 1?

## 5. Cách làm việc của hội đồng

Đóng lần lượt các vai sau. Mỗi vai viết riêng, ngắn gọn.
- **Nhà phát minh:** đề xuất 8–12 ý tưởng, gồm ít nhất 3 ý tưởng "táo bạo".
- **Nhà lý thuyết:** với mỗi ý tưởng, nêu cơ chế khiến nó có thể đúng và giới hạn trên của lợi ích (theo compute, số
  token, tương quan giữa các thành viên).
- **Kỹ sư Kaggle:** ước tính GPU-giờ, rủi ro bộ nhớ trên T4 16 GB, và thí nghiệm rẻ nhất có thể bác bỏ ý tưởng (≤ 3
  GPU-giờ).
- **Reviewer khó tính (NeurIPS/ICLR):** tính mới so với các paper gần nhất (nêu tên), rủi ro bị xem là train trên
  benchmark, baseline nào bắt buộc phải có.
- **Chủ tọa:** tổng hợp và chấm mỗi ý tưởng theo 4 tiêu chí, thang 1–5 (khả thi trong ngân sách, kỳ vọng lợi ích, tính
  mới, khả năng publish), rồi chọn **top 3** kèm lộ trình 2 tuần.

## 6. Định dạng đầu ra

1. Bảng tất cả ý tưởng: tên | cơ chế một câu | thí nghiệm bác bỏ rẻ nhất | GPU-giờ | lợi ích kỳ vọng | điểm 4 tiêu chí.
2. Top 3, mỗi ý tưởng gồm:
   - giả thuyết có thể bác bỏ;
   - thiết kế thí nghiệm: thành viên, dữ liệu, số bước, đối chứng, thước đo, ngưỡng thành công;
   - baseline bắt buộc;
   - paper liên quan cần đọc: tên kèm arXiv ID nếu chắc chắn, ghi "không chắc" nếu không chắc;
   - rủi ro lớn nhất và cách giảm.
3. Những gì **không nên làm tiếp**, kèm lý do.
4. Trả lời bằng tiếng Việt, giữ nguyên thuật ngữ tiếng Anh. Không bịa số liệu hay trích dẫn: điều gì không chắc thì
   ghi rõ là không chắc.
