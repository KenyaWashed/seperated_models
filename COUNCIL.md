# COUNCIL — E2D: toàn cảnh nghiên cứu (cập nhật 24/12/2026)

> Tóm tắt cho chủ dự án: nhánh này làm gì, toàn dự án đã làm gì, kiến trúc và công thức, bằng chứng, kế hoạch và ý
> tưởng tiếp theo. Bản đầy đủ và mới nhất nằm ở nhánh `autoresearch/e2d-1.2b`.

## 0. Nhánh này: `autoresearch/e2d-1.2b` (đang chạy)
- **E2D-1.2B:** KnOTS-TIES rồi Depth-MOPD trên LFM2-1.2B. Model card: huggingface.co/KenyaWashed/E2D-1.2B. Các file
  `docs/*.md`: HELDOUT, MMLU_PRO, GENERATION, DEDUCTION, EXCLUSIVE, PUBLISHABILITY.
- **Session 4:** `e2d/e2dtrue`, `scripts/gpu/heal_hf.py`, `.auto/measure_true.sh`; ứng viên ở
  `.auto/candidates/true_*.py`; nhật ký ở `.auto/prompt.md` và `.auto/log.jsonl`.
  - Tốt nhất hiện tại: ghép chính xác K=3, tied, **51,72**.
  - Đang chờ: ghép K=4 và mốc Instruct, Coder, Qwen2 (chạy trên CPU); healing MinCE và star chờ quota GPU.
- **Track MOPD:** ghi ở `.auto/ideas.md` (mục cuối). **Prompt cho council:** `docs/prompts/gemini_council_prompt.md`.
- Lịch tự động: một lần kiểm tra mỗi khoảng 90 phút, tự lấy kết quả, ghi log và gửi vòng tiếp theo.

## 1. Mục tiêu và quan điểm

- **E2D (Ensemble-to-Dense):** huấn luyện K mô hình nhỏ độc lập, song song, không cần liên lạc giữa các máy; ghép thành
  **một** mô hình đủ sức cạnh tranh với dense lớn hơn.
- **Quan điểm hiện tại (rút ra từ dữ liệu):**
  - Giá trị của E2D là **compute song song và tính module**, không phải hiệu quả FLOP. Cùng FLOP thì dense, growth
    hoặc joint MoE thường thắng; cùng wall-clock thì E2D thắng.
  - **Cách sắp xếp (topology) là đòn bẩy rẻ nhất:** đồ thị thưa, bậc cố định, nối ở lớp cao.
  - Muốn vượt thành viên tốt nhất thì cần **thành viên đa dạng** và **tín hiệu healing vượt ra ngoài ensemble** (MinCE,
    CE thật). Self-distill về chính ensemble cho tín hiệu bằng 0.

## 2. Kiến trúc và công thức

**Ghép width chính xác (pretrained, `e2d/hf_merge.py`)**
- Mỗi linear: W = blockdiag(W_1..W_K); hidden h = [h_1; …; h_K].
- Mỗi thành viên có RMSNorm riêng (GroupRMSNorm); attention giữ GQA riêng cho từng thành viên.
- Logit: z = (1/K) Σ_k U_k h_k, đúng bằng ensemble trung bình logit (sai số ~1e-6).
- Buộc head với embedding (tied): U = [E_1..E_K], hệ số 1/K gộp vào norm cuối, vẫn chính xác. Với 3×Qwen2.5-0.5B: 1,48B
  tham số, nhỏ hơn dense Qwen2.5-1.5B (1,54B).

**Connector (healing)**
- y_i = W_i x_i + Σ_{j≠i} M_ij B_ij A_j x_j, với A ∈ R^{r×d}, B ∈ R^{d×r}.
- Khởi tạo B = 0 nên mô hình vẫn chính xác lúc đầu.
- Topology M: cross (đầy đủ), star (thành viên 0 làm tâm), ring, hypercube, bus (một kênh chung, chi phí tuyến tính
  theo K). Có thể chỉ đặt ở một số lớp; các lớp không có connector chỉ giữ khối đường chéo.
- Loss: L = (1+λ_t) · CE(q, p_θ), với q = (onehot(y) + λ_t p_T) / (1+λ_t) và λ_t = λ_0 (1 − t/T) nếu bật decay.
- p_T = ensemble (connector tắt), hoặc **MinCE**: p_T(·|t) = p_{k*}(·|t), với k* = argmax_k log p_k(y_t).

**E2D-1.2B (merging trên một base, LFM2-1.2B)**
- Task vector của mỗi nhánh LoRA: τ_i = (α/r) B_i A_i.
- **KnOTS:** [τ_1 … τ_K] = U S [V_1ᵀ … V_Kᵀ]; ghép τ = U S · TIES(V_1 … V_K)ᵀ. TIES gồm cắt 20% hệ số nhỏ nhất, bầu dấu,
  rồi lấy trung bình các phần cùng dấu.
- **Depth-MOPD:** loss = KL(phân phối đáp án) + 0,1·KL(token gold) + Σ_{l∈{4,8,12}} ‖h_l^S − h_l^T‖² / ‖h_l^T‖².
  Chỉ distill từ nhánh trả lời đúng ("verified"). Huấn luyện LoRA r16 trong 2000 bước rồi cộng vào trọng số.

**Thước đo**
- Session 4: trung bình 10 task zero-shot, 500 item mỗi task, SE ≈ 0,68.
- Tỷ lệ thu hẹp khoảng cách: G = (S − S_best member) / (S_dense − S_best member).
- Giữ một vòng khi Δ > 2·max(σ, σ_best). Dự kiến chuyển sang kiểm định cặp (McNemar).

## 3. Những gì đã làm (Claude, với vai trò nhà nghiên cứu)

**Quy mô đồ chơi (Stage 1–46; nhánh ccr, project-thread, main)**
- Phép ghép chính xác và healing bằng connector.
- Luật topology:
  - Gấp đôi bậc thì khoảng cách còn lại giảm khoảng một nửa (gap ∝ e^{−0,53d}).
  - Bậc cố định là đủ ở mọi K; ở K=32, all-to-all tệ hơn ring.
  - Chuyên gia mạnh chỉ cần nối ở lớp cao.
  - Hub kèm chuyên gia hẹp: star là tốt nhất.
- **Kết quả âm:**
  - Boosting tuần tự thua chuyên gia độc lập.
  - D2T (phân rã một mô hình dense) thất bại.
  - Joint MoE từ đầu thắng BTX và E2D ở d=32 (1,762 / 1,816 / 2,198).
  - Late branching không có lợi.

**E2D-1.2B (nhánh new_approach, autoresearch/e2d-1.2b)**
- Pipeline 3 nhánh LoRA, gộp KnOTS-TIES rồi Depth-MOPD. Kết quả 71,87 / 70,93, hòa multi-task LoRA.
- Đã đo: task held-out, MMLU-Pro (30,2), IFEval/GSM8K, ProofWriter (39 lên 64,4), audit kiến thức độc quyền (merge giữ
  57%, distill khôi phục lên 81%).
- Scaling: điểm ≈ 0,699 + 0,038 ln K; điểm ≈ 0,740 + 0,062 ln P_B; E2D sụp ở base < 350M; dense E2D thắng BTX-MoE.
- Đã đẩy model card lên Hugging Face. `docs/PUBLISHABILITY.md` kết luận dòng này chưa đủ để publish: lợi ích phụ thuộc
  metric và có train trên benchmark.

**Session 4 (E2D đúng tinh thần, autoresearch/e2d-1.2b)**
- Harness đầy đủ: `e2d/e2dtrue`, `heal_hf.py` (MinCE, decay, star, connector theo lớp, tied, watchdog, checkpoint),
  `measure_true.sh` (cache theo hash, alias, chạy được trên CPU).
- Kết quả:

  | Mô hình | Điểm |
  |---|---|
  | Một thành viên Qwen2.5-0.5B | 51,36 |
  | Ghép chính xác K=3 | 51,78 (tied 51,72) |
  | Thay Coder bằng Qwen2-0.5B | 51,80 |
  | Dense Qwen2.5-1.5B | 59,98 |

- Healing: 3 lần đều crash vì hạ tầng (treo khi stream dữ liệu, OOM), đã sửa.
- Báo cáo deep research: `reports/Ghép mô hình nhỏ thành lớn.md`.
- Prompt cho council: `docs/prompts/gemini_council_prompt.md`.

## 4. Hướng của từng nhánh

| Nhánh | Hướng | Trạng thái |
|---|---|---|
| main | Bài báo E2D quy mô đồ chơi (merge PR #5, 6/12) | đóng băng |
| ccr-930d032e-oleun3 | Nghiên cứu gốc: Stage 1–46, topology, D2T, merge Qwen3/LFM so với HRM-Text-1B, AdaMerging (âm) | đóng băng, tham chiếu |
| e2d_scaling_research | Trùng commit với ccr (582629d) | điểm xuất phát cho scaling |
| claude/project-thread-xtd52c | MoE và composition ở quy mô đồ chơi: joint MoE thắng, late branching âm, batch size, sync | xong |
| autoresearch/e2d-skill-test | Pilot autoresearch d=32 trên CPU: lr 6e-3 cho 2,359 so với baseline 2,531 | xong (pilot) |
| new_approach | Scaling E2D-1.2B theo K, cỡ base, so với BTX-MoE, OSRM | xong, gộp vào báo cáo |
| autoresearch/e2d-1.2b | E2D-1.2B, Session 4, track MOPD | **đang chạy** |

## 5. Kế hoạch tiếp theo (theo thứ tự)

1. **Session 4, đo nền:**
   - mốc Instruct, Coder, Qwen2 riêng; ghép K=4 (đang chạy trên CPU);
   - tính G so với thành viên tốt nhất;
   - tỷ lệ bất đồng giữa các thành viên và trần oracle-of-members.
2. **Session 4, healing (chờ quota GPU):**
   - MinCE kèm λ decay, tied, bs=1;
   - star với Base làm tâm, đặt ở các lớp 0/6/12/18;
   - đối chứng bắt buộc: LoRA trên thành viên tốt nhất với cùng số tham số và cùng token.
3. **Chuyển luật topology từ quy mô đồ chơi sang mô hình pretrain:** connector chỉ ở lớp cao, so ring và star, bậc
   cố định. Đây là thí nghiệm rẻ để kiểm tra "chuyên gia mạnh chỉ cần nối lớp cao".
4. **Track "Merge hay MOPD ở 2B":**
   - dùng 6 teacher GRPO của MOPD-Bench (Qwen3.5-2B, đã công bố);
   - gộp bằng TA, TIES, KnOTS (GTA sau khi xác minh được abstract);
   - đo single-turn và ALFWorld, so với số MOPD trong paper.
   - Giả thuyết: task vector của GRPO thưa nên merge gần mức teacher; nếu merge giữ được kỹ năng agent mà MOPD làm mất
     thì đó là phát hiện mới.
5. **Audit kiến thức độc quyền ở quy mô lớn:** hàng nghìn item, K = 3/4/6, hai base model, 3 seed, kiểm định cặp. Có
   thể ghép với track MOPD thành bài workshop.

## 6. Ý tưởng mới đang định áp dụng

- **Healing chỉ ở lớp cao, kiểu "top-star":** connector hình sao chỉ ở khoảng 1/4 số lớp trên cùng, Base làm tâm.
  - Lý do: ở quy mô đồ chơi, chuyên gia mạnh lấy được 96% lợi ích chỉ với lớp cao, và bậc cố định là đủ.
- **Router logit theo token:** z = Σ_k g_k(h) z_k, với g = softmax của một linear nhỏ trên h. Không cần healing trọng số;
  đây là đối chứng "ghép đơn giản" bắt buộc.
- **Mục tiêu ngoại suy (ExOPD):** z_T = z_base + β(z_inst − z_base) + γ(z_coder − z_base), dùng thay cho ensemble làm
  teacher. Rủi ro công bằng thấp vì không dùng mô hình lớn hơn.
- **Thành viên đa dạng thật sự:** khác họ hoặc khác dữ liệu pretrain (Qwen2 kết hợp Qwen2.5 chưa đủ khác). Có thể thử
  ghép khác tokenizer qua vocab chung.
- **Ghép theo depth (stack):** văn liệu cho thấy G_stack thắng growth theo width. Chạy như một nhánh đối chứng.
- **Kiểm định cặp thay cho quy tắc 2σ:** hạ ngưỡng phát hiện từ khoảng 1,4 xuống khoảng 0,7 điểm.

## 7. Bằng chứng củng cố quan điểm

- Cùng wall-clock: E2D 1,704 so với growth 1,867. Cùng FLOP: growth thắng ở width 256, E2D thắng lại ở width 512
  (1,502 so với 1,517).
- Topology: ring hoặc hypercube lấy 73–83% lợi ích với 29–43% tham số; ở K=32, ring (1,980) thắng all-to-all (2,001).
- Chuyên gia độc lập thắng boosting ở mọi khâu. D2T thất bại, nên phải **ghép**, không **phân rã**.
- E2D-1.2B hòa joint LoRA, và chênh lệch giữa các cách ghép biến mất dưới acc_norm. Vì vậy cần kiểm định nghiêm ngặt và
  câu chuyện "module", không phải "chính xác hơn".
- Session 4: ghép chính xác chỉ hơn thành viên tốt nhất +0,36. Các thành viên chung một lần pretrain thì ensemble gần
  như không thêm gì, khớp văn liệu (ensemble +1–3 điểm). Đa dạng và healing là bắt buộc.
- Văn liệu: BTS và CALM (composition với connector thưa), FuseLLM (MinCE), MOPD-Bench (MOPD suy giảm trên agent nhiều
  lượt), HyperCloning và G_stack (growth).
