# COUNCIL — E2D: toàn cảnh nghiên cứu (cập nhật 26/12/2026)

> Tóm tắt cho chủ dự án: nhánh này làm gì, toàn dự án đã làm gì, kiến trúc và công thức, bằng chứng, kế hoạch và ý
> tưởng tiếp theo. Bản đầy đủ và mới nhất nằm ở nhánh `autoresearch/e2d-1.2b`.

## 0. Nhánh này: `autoresearch/e2d-1.2b` (đang chạy)
- **E2D-1.2B:** KnOTS-TIES rồi Depth-MOPD trên LFM2-1.2B. Model card: huggingface.co/KenyaWashed/E2D-1.2B. Các file
  `docs/*.md`: HELDOUT, MMLU_PRO, GENERATION, DEDUCTION, EXCLUSIVE, PUBLISHABILITY.
- **Session 4:** `e2d/e2dtrue`, `scripts/gpu/heal_hf.py`, `.auto/measure_true.sh`; ứng viên ở
  `.auto/candidates/true_*.py`; nhật ký ở `.auto/prompt.md` và `.auto/log.jsonl`.
  - Mốc phải vượt: **Qwen2.5-0.5B-Instruct một mình, 52,62**. Chưa bản ghép hay healing nào vượt được.
  - Healing trên văn bản web đã chạy được (26/12) và đã thua (52,18 và 52,58). Hướng này coi như cụt; chẩn đoán và
    hướng mới ở mục 3 và 5, thí nghiệm kèm theo ở `research_notes/healing_2026-12-26/`.
  - Đang chạy: star ở lớp trên cùng (#35) và đối chứng LoRA trên Instruct (#36), cả hai vẫn trên web text.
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
  | Một thành viên Qwen2.5-0.5B (Base) | 51,36 |
  | Một thành viên Qwen2.5-0.5B-Instruct | **52,62** (thành viên tốt nhất) |
  | Một thành viên Qwen2.5-Coder-0.5B / Qwen2-0.5B | 47,44 / 47,76 |
  | Ghép chính xác K=3 (Base, Instruct, Coder) | 51,78 (tied 51,72) |
  | Thay Coder bằng Qwen2-0.5B | 51,80 |
  | Ghép chính xác K=2 (Instruct, Base) | 52,48 |
  | K=2 có trọng số fit trên wikitext (chọn hẳn Base) | 51,34 |
  | K=2 healing all-to-all r64, MinCE, FineWeb-Edu 800 bước (#33) | 52,18 (loss kiểm tra tăng) |
  | K=2 healing star (Instruct làm tâm), lớp 0/6/12/18, MinCE (#34) | 52,58 |
  | Dense Qwen2.5-1.5B | 59,98 |

- Healing: 3 lần đầu crash vì hạ tầng (treo khi stream dữ liệu, OOM), đã sửa; hai lần chạy được (#33, #34) đều không
  vượt Instruct. Lần 5–6/12 trên main (`docs/HRM_TEXT.md`, cross r64 trên WikiText-103, kể cả bản v5 có
  self-distillation) cũng không vượt bản ghép thuần.

**Chẩn đoán healing (26/12, phiên Claude Duet)**
1. **Hai thành viên gần như là một.** Instruct chỉ là Base cộng một lớp SFT mỏng, nên ensemble gain Δ (Prop 3 trong
   `docs/THEORY.md`) rất nhỏ: K=2 thấp hơn Instruct 0,14. Thành viên khác hẳn (Coder, Qwen2) lại yếu hơn 5 điểm.
2. **Healing quá nhỏ so với pretrain.** 6,6 triệu token so với khoảng 18 nghìn tỷ token. Bước train thứ hai bão hòa với
   model pretrain kỹ (arXiv 2510.06548). Ở quy mô đồ chơi healing thắng vì thành viên còn non và healing chạy trên đúng
   dữ liệu của chúng.
3. **Tín hiệu sai.** Loss trên web ưa Base, còn 10 task ưa Instruct (lần #31 chọn hẳn Base). MinCE trên web cũng nghiêng
   về Base.
4. **Khoảng cách 7,4 điểm tới Qwen2.5-1.5B** là kiến thức của 18 nghìn tỷ token ở 3 lần tham số; không lượng connector
   nào học lại được trong vài trăm bước.

**Thí nghiệm kiểm tra chẩn đoán (model đồ chơi, CPU, 2 seed; `research_notes/healing_2026-12-26/`)**
- Model byte-level d=128, 4 lớp. "Web" = python 40% + C++ 40% + văn xuôi 20%; "task" = bpb trên văn xuôi test.
  Base train trên web; "Instruct" = Base + 400 bước trên văn xuôi; thầy = model rộng gấp đôi, train kỹ hơn.
- Hai mức: thành viên train kỹ (3000 bước, giống model thật) và train ít (400 bước, giống quy mô đồ chơi cũ).
  Healing 200 bước. Bảng dưới là mức train kỹ, bpb thấp là tốt.

  | Cách | task bpb | so với Instruct (seed 0 / 1) | so với đối chứng cùng mục tiêu (seed 0 / 1) |
  |---|---|---|---|
  | Instruct một mình | 2,404 | 0 | |
  | Ghép thuần | 2,448 | +0,047 / +0,042 | |
  | Connector, CE trên web (giống #33) | 2,502 | +0,105 / +0,093 | |
  | Connector, chưng cất từ thầy trên web | 2,433 | +0,030 / +0,028 | +0,018 / +0,012 |
  | Gate theo token, dữ liệu kiểu task | 2,404 | 0,000 / 0,000 | |
  | Connector, CE trên dữ liệu kiểu task | 2,372 | −0,035 / −0,029 | −0,010 / −0,008 |
  | Connector, chưng cất từ thầy trên dữ liệu kiểu task | 2,373 | −0,041 / −0,021 | −0,016 / +0,001 |
  | Đối chứng: fine-tune Instruct một mình trên dữ liệu kiểu task | 2,381 | −0,025 / −0,021 | 0 |

- Đọc kết quả:
  - Model đồ chơi lặp lại đúng thất bại thật: healing trên web làm task tệ hơn cả Instruct lẫn bản ghép thuần.
  - Gate theo token với hai thành viên giống nhau chỉ học chọn Instruct.
  - Chưng cất từ thầy mạnh trên web không giúp task.
  - Chỉ đổi dữ liệu healing sang kiểu task mới thắng Instruct. Phần lợi của việc ghép so với fine-tune Instruct một mình
    chỉ khoảng 0,01 bpb khi thành viên đã train kỹ, so với 0,065 khi thành viên còn non: lợi thế co lại khoảng 7 lần.
- Giới hạn: model 0,8 triệu tham số trên byte, không phải Qwen. "Task" cùng phân phối với dữ liệu healing (khác file),
  dễ hơn trường hợp thật. Connector có nhiều tham số train hơn đối chứng khoảng 2 lần. Kết quả cho biết hướng của hiệu
  ứng, không cho biết điểm trên 10 task thật.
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

Đã xong (24–26/12): đo nền các thành viên, K=2, MinCE và star trên web (xem mục 3). Không thêm vòng nào chỉ đổi
topology, rank hay lớp đặt connector trên web text; #35 và #36 đã đẩy thì đọc kết quả bình thường.

1. **Hướng A, đổi tín hiệu healing (khoảng 5 GPU giờ Kaggle, ước theo thời gian vòng #34):**
   - Dữ liệu instruction/QA tổng quát, công khai. Loại mọi bộ có nguồn từ FLAN hoặc train split của 10 task, kiểm tra
     trùng 13-gram với item đánh giá và bỏ phần trùng.
   - Luật "chỉ web text" đổi thành "dữ liệu tổng quát, không có benchmark, đã khử trùng". So sánh công bằng là với đối
     chứng LoRA trên Instruct train trên cùng dữ liệu.
   - A1: star (Instruct làm tâm), cùng bước, token và tham số như #34, CE trên dữ liệu mới.
   - A2 (bắt buộc): LoRA trên Instruct một mình, cùng số tham số, cùng dữ liệu và token.
   - Giữ A1 chỉ khi thắng cả Instruct 52,62 lẫn A2. Báo A1 − A2: đó mới là phần lợi của việc ghép.
   - A3 (tùy chọn, chỉ khi A1 > A2): như A1 nhưng chưng cất từ Qwen2.5-1.5B-Instruct (cùng tokenizer), thầy ở T4 thứ hai.
2. **Hướng B, đổi thành viên để có cái mà ghép (khoảng 2–3 GPU giờ):**
   - Gate hay ghép chỉ có lợi khi thành viên khác nhau và mạnh ngang nhau. DLLG (arXiv 2606.04378) dùng
     Qwen2.5-0.5B-Instruct, Qwen2.5-Coder-0.5B-Instruct, Dolphin3.0-Qwen2.5-0.5B với gate theo token trên logit, hơn
     expert tốt nhất khoảng 2,3 điểm (gate train trên dữ liệu task).
   - Bước 1: mốc từng model và ghép chính xác K=3 của bộ ba (kiểm tra shape, tokenizer trước khi tải).
   - Bước 2: gate theo token (hidden cuối của các thành viên vào, K trọng số ra, khởi tạo 0 = bản ghép thuần), thành
     viên đóng băng, train trên dữ liệu của hướng A.
3. **Hướng C, đổi câu hỏi (chỉ phác thảo, cần chủ dự án duyệt, ước 10+ GPU giờ):** healing không bù được kiến thức
   18 nghìn tỷ token của Qwen2.5-1.5B. Điểm mạnh thật của E2D là train song song không cần giao tiếp, so ở cùng compute:
   K thành viên nhỏ train từ đầu song song trên FineWeb-Edu, ghép rồi heal, so với dense cùng tổng FLOPs.
4. **Track "Merge hay MOPD ở 2B":**
   - dùng 6 teacher GRPO của MOPD-Bench (Qwen3.5-2B, đã công bố);
   - gộp bằng TA, TIES, KnOTS (GTA sau khi xác minh được abstract);
   - đo single-turn và ALFWorld, so với số MOPD trong paper.
   - Giả thuyết: task vector của GRPO thưa nên merge gần mức teacher; nếu merge giữ được kỹ năng agent mà MOPD làm mất
     thì đó là phát hiện mới.
5. **Audit kiến thức độc quyền ở quy mô lớn:** hàng nghìn item, K = 3/4/6, hai base model, 3 seed, kiểm định cặp. Có
   thể ghép với track MOPD thành bài workshop.

## 6. Ý tưởng mới đang định áp dụng

- **Healing chỉ ở lớp cao, kiểu "top-star":** đang chạy (#35), Instruct làm tâm, lớp 16/18/20/22, vẫn trên web text.
  Theo chẩn đoán 26/12, dự kiến cũng chỉ ngang Instruct.
- **Router logit theo token:** z = Σ_k g_k(h) z_k, với g = softmax của một linear nhỏ trên h. Thử ở model đồ chơi
  (26/12): với hai thành viên giống nhau, gate chỉ học chọn thành viên tốt nhất. Chỉ đáng thử với thành viên đa dạng
  (hướng B).
- **Healing trên dữ liệu kiểu task, có đối chứng LoRA cùng dữ liệu:** hướng A ở mục 5.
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
- Healing 26/12: #33 và #34 không vượt Instruct; model đồ chơi với thành viên train kỹ lặp lại đúng điều đó, và chỉ
  dữ liệu kiểu task mới thắng thành viên tốt nhất (mục 3).
- Reusing Overtrained Language Models Saturates Scaling (arXiv 2510.06548): model pretrain càng kỹ thì CPT hoặc growth
  càng ít tác dụng.
- Văn liệu: BTS và CALM (composition với connector thưa), FuseLLM (MinCE), MOPD-Bench (MOPD suy giảm trên agent nhiều
  lượt), HyperCloning và G_stack (growth).
