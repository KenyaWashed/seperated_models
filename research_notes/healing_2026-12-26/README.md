# Healing E2D: vì sao thất bại và hướng mới (26/12/2026)

## Chẩn đoán (từ repo, nhánh autoresearch/e2d-1.2b và main)
1. **Hai thành viên gần như là một.** Instruct chỉ là Base cộng một lớp SFT mỏng, nên ensemble gần như không có gì để ghép (bản ghép K=2 52.48 < Instruct 52.62). Các thành viên khác hẳn (Coder, Qwen2) lại yếu hơn 5 điểm.
2. **Healing quá nhỏ so với lượng pretrain.** 6,6 triệu token healing so với khoảng 18 nghìn tỷ token pretrain. Paper 2510.06548 đo được: model càng được pretrain kỹ thì bước train thứ hai (CPT, mở rộng model) càng ít tác dụng. Ở model đồ chơi trong repo, healing thắng vì thành viên còn non và healing chạy trên đúng dữ liệu của chúng.
3. **Tín hiệu sai.** Loss trên văn bản web ưa Base, còn 10 task ưa Instruct (lần #31 đã cho thấy: fit trọng số trên wikitext chọn hẳn Base).
4. **Khoảng cách 7,4 điểm tới Qwen2.5-1.5B** là kiến thức của 18 nghìn tỷ token ở 3 lần tham số. Không lượng connector nào học lại được điều đó trong vài trăm bước.

## Thử trên model đồ chơi (CPU, 2 seed)
Chạy lại: `python3 code/data.py` (dựng dữ liệu byte từ file có sẵn trên máy, cần cài torch), rồi `bash code/run_all.sh`. Code: `code/heal_toy.py`, `code/run_all.sh`, bảng: `results/summary.md`, log: `results/log_*.txt`.
- Model byte-level d=128, 4 lớp. "Web" = python 40% + C++ 40% + văn xuôi 20%. "Task" = bpb trên văn xuôi test.
- Base train trên web; "Instruct" = Base + 400 bước trên văn xuôi; thầy = model rộng gấp đôi, train kỹ hơn.
- Hai mức: thành viên train kỹ (3000 bước, giống model thật) và train ít (400 bước, giống model đồ chơi cũ). Healing 200 bước.

| Cách (thành viên train kỹ) | task bpb, thấp là tốt | so với Instruct (seed 0 / 1) | so với đối chứng fine-tune Instruct (seed 0 / 1) |
|---|---|---|---|
| Instruct một mình | 2.404 | 0 | +0.025 / +0.021 |
| Ghép thuần | 2.448 | +0.047 / +0.042 | |
| Connector, CE trên web (như phiên E2D) | 2.502 | +0.105 / +0.093 | |
| Connector, chưng cất từ thầy trên web | 2.433 | +0.030 / +0.028 | |
| Gate theo token, dữ liệu kiểu task | 2.404 | 0.000 / 0.000 | |
| Connector, CE trên dữ liệu kiểu task | 2.372 | -0.035 / -0.029 | -0.010 / -0.008 |
| Connector, chưng cất từ thầy trên dữ liệu kiểu task | 2.373 | -0.041 / -0.021 | -0.016 / +0.001 (so với đối chứng chưng cất) |
| Đối chứng: fine-tune Instruct một mình trên dữ liệu kiểu task | 2.381 | -0.025 / -0.021 | 0 |

Đọc kết quả:
- Model đồ chơi lặp lại đúng thất bại thật: healing trên web làm task tệ đi so với cả Instruct lẫn bản ghép thuần.
- Chỉ đổi dữ liệu healing sang kiểu task mới thắng thành viên tốt nhất. Nhưng phần lợi của việc ghép so với fine-tune Instruct một mình chỉ khoảng 0,01 bpb khi thành viên đã train kỹ, trong khi ở mức train ít là 0,065. Lợi thế của ghép co lại khoảng 7 lần khi thành viên "chín".
- Gate theo token với hai thành viên giống nhau chỉ học cách chọn Instruct, đúng bằng Instruct.
- Chưng cất từ thầy mạnh trên web không giúp task. Trên dữ liệu kiểu task nó chỉ giúp rõ khi thành viên còn non.

Giới hạn: đây là model 0,8 triệu tham số trên byte, không phải Qwen. "Task" ở đây cùng phân phối với dữ liệu healing (khác file), dễ hơn trường hợp thật. Connector có nhiều tham số train hơn đối chứng khoảng 2 lần, nên khoản lợi 0,01 có thể một phần do số tham số. Kết quả nói được hướng của hiệu ứng, không nói được số điểm trên 10 task thật.

## Tài liệu đã đọc
- DLLG, arXiv 2606.04378: gate theo token trên logit của các expert đóng băng (Qwen2.5-0.5B-Instruct, Coder-0.5B-Instruct, Dolphin-0.5B), trung bình 33,75 so với UniTE 32,90 và expert tốt nhất 31,41. Gate được train trên dữ liệu task (GSM8K, MATH, Code-R1).
- Reusing Overtrained Language Models Saturates Scaling, arXiv 2510.06548.
- BTS (stitch layer giữa expert đóng băng), arXiv 2502.00075. CALM, arXiv 2401.02412. TARo, arXiv 2603.18411. Hard-routed MoR-LoRA, arXiv 2606.31413.
