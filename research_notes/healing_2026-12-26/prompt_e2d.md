Healing bằng connector trên văn bản web đã thất bại hai lần (#33 52.18, #34 52.58, đều không hơn Qwen2.5-0.5B-Instruct 52.62; lần 6/12 ở docs/HRM_TEXT.md trên main cũng vậy). Mình coi hướng "heal trên web" là đã cụt: không thêm vòng nào chỉ đổi topology, rank hay lớp đặt connector trên web text nữa. Hai vòng #35 star-top và #36 LoRA đã đẩy thì cứ đọc kết quả và log bình thường.

Chẩn đoán để ghi vào .auto/prompt.md:
1. Instruct và Base gần như cùng một model, nên ensemble gain Δ (THEORY.md, Prop 3) rất nhỏ.
2. Healing 6,6M token so với 18T token pretrain: bước train thứ hai bão hòa với model pretrain kỹ (arXiv 2510.06548).
3. Loss trên web ưa Base, còn 10 task ưa Instruct (#31).
Thử ở model đồ chơi (byte-level, 2 seed, thành viên train kỹ): heal trên web làm task tệ hơn cả Instruct; gate theo token với hai thành viên giống nhau chỉ học chọn Instruct; chưng cất từ thầy mạnh trên web không giúp task; chỉ heal trên dữ liệu kiểu task mới thắng Instruct, và chỉ hơn fine-tune Instruct một mình khoảng 0,01 bpb (ở thành viên còn non là 0,065).

Ba hướng mới, làm theo thứ tự, mỗi hướng một nhánh ý tưởng trong .auto/ideas.md:

A. Đổi tín hiệu healing (làm trước, khoảng 5 GPU giờ)
- Dữ liệu: một bộ instruction/QA tổng quát, công khai. Đọc dataset card và loại mọi bộ có nguồn từ FLAN hoặc từ train split của 10 task (ARC, WinoGrande, BoolQ, MMLU, HellaSwag, CSQA, SIQA, QASC, PIQA). Chạy kiểm tra trùng 13-gram với item đánh giá của 10 task và bỏ văn bản trùng. Ghi rõ lý do chọn bộ dữ liệu và kết quả kiểm tra vào .auto/prompt.md.
- Ghi rằng luật cũ "chỉ web text" đổi thành "dữ liệu tổng quát, không có benchmark, đã khử trùng". Vì vậy so sánh công bằng là với đối chứng LoRA trên Instruct train trên cùng dữ liệu, không phải chỉ với Qwen2.5-1.5B Base.
- Vòng A1: star (Instruct làm tâm), cùng số bước, token và tham số như #34, CE trên dữ liệu mới.
- Vòng A2 (đối chứng bắt buộc): LoRA trên Instruct một mình, cùng số tham số train, cùng dữ liệu và token.
- Chỉ giữ A1 nếu nó thắng cả Instruct 52.62 lẫn A2 theo luật 2 sigma. Báo thêm điểm của A1 trừ A2: đó mới là phần lợi của việc ghép.
- Tùy chọn A3: như A1 nhưng chưng cất từ Qwen2.5-1.5B-Instruct (cùng tokenizer) trên cùng dữ liệu, thầy đặt ở T4 thứ hai. Chỉ chạy nếu A1 hơn A2.

B. Đổi thành viên để có cái mà ghép (khoảng 2 đến 3 GPU giờ)
- Lý do: gate hay ghép chỉ có lợi khi các thành viên khác nhau và mạnh ngang nhau. Paper DLLG (arXiv 2606.04378) dùng Qwen2.5-0.5B-Instruct, Qwen2.5-Coder-0.5B-Instruct và Dolphin3.0-Qwen2.5-0.5B, gate theo token trên logit, hơn expert tốt nhất khoảng 2,3 điểm (nhưng gate train trên dữ liệu task).
- Bước 1: đo tham chiếu từng model và bản ghép chính xác K=3 của bộ ba này (kiểm tra cùng shape và tokenizer trước khi tải).
- Bước 2: gate theo token (đọc hidden state cuối của các thành viên, ra K trọng số, khởi tạo 0 = bản ghép thuần), thành viên đóng băng, train trên dữ liệu của hướng A. Chỉ cần forward của thành viên nên rẻ.
- Giữ nếu thắng thành viên tốt nhất của bộ mới theo luật 2 sigma.

C. Đổi câu hỏi (ghi vào ideas.md, chưa chạy)
Healing không thể bù 7,4 điểm tới Qwen2.5-1.5B vì đó là kiến thức của 18T token. Điểm mạnh thật của E2D ở model đồ chơi là train song song không cần giao tiếp, so ở cùng compute. Phác thảo một thí nghiệm compute-matched: K thành viên nhỏ train từ đầu song song trên FineWeb-Edu, ghép rồi heal, so với một model dense cùng tổng FLOPs. Ước lượng GPU giờ và đưa cho mình duyệt trước khi chạy.

Giới hạn: không đẩy model hay dữ liệu lên Hugging Face; không đụng nhánh khác; ghi mỗi vòng vào .auto/log.jsonl như cũ; báo kết quả ngắn gọn.
