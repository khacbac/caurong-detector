# Báo cáo cá nhân Lab 1 và Lab 2 – Hồ Khắc Bắc

18/12/2026 · Hồ Khắc Bắc

## Thông tin chung

| Mục | Nội dung |
| --- | --- |
| Trường | FPT School of Business & Technology (FSB), Trường Đại học FPT |
| Chương trình | Thạc sĩ Kỹ thuật phần mềm (Master of Software Engineering) |
| Địa điểm học | Nhà C, Tòa nhà Việt Úc, Lưu Hữu Phước, Nam Từ Liêm, Hà Nội |
| Môn học | AI in DevOps, DataOps, MLOps (AI trong sản xuất) |
| Mã môn / lớp | DDM501 / DDM501.22 |
| Số tín chỉ | 3 tín chỉ, 10 buổi (150 giờ học: 30 giờ lên lớp, 12 giờ thực hành, 105 giờ tự học, 3 giờ thi) |
| Môn tiên quyết | PPR501, MLE501, AIN501 |
| Giảng viên | Tuan Pham |
| Học kỳ | \[Học kỳ, năm học\] |
| Bài | Lab 1 – Custom CV Object Detection with YOLO26 (5%) và Lab 2 – Inference Acceleration & Batch Processing (15%); hai lab thuộc phần Lab nhóm (40% tổng điểm môn) |
| Nhóm | ABNQ: Hồ Khắc Bắc, Đặng Thành Nhân, Lê Trọng Quang, Nguyễn Việt Anh |
| Người viết | Hồ Khắc Bắc – MSHV: \[mã số học viên\] |
| Ngày nộp | \[dd/mm/2026\] |
| Mã nguồn | Repo GitHub riêng tư `khacbac/caurong-detector` (đã cấp quyền xem cho giảng viên) |
| Chuẩn trình bày | Cấu trúc IMRaD của báo cáo thí nghiệm (Giới thiệu – Phương pháp – Kết quả – Thảo luận), kèm tóm tắt, mục đánh số và tài liệu tham khảo dạng \[n\] theo quy ước báo cáo kỹ thuật IEEE \[1\], \[2\] |

Đề Lab 1 và Lab 2 không quy định mẫu báo cáo riêng: cả hai là lab nhóm, nộp mã nguồn hoặc link repo \[3\], \[4\]. Báo cáo này trình bày phần việc chung của nhóm qua góc nhìn và phần đóng góp của người viết (mục 6).

## Tóm tắt

Hai lab xây dựng một hệ thống đếm ô tô và xe máy tại nút giao Tây Cầu Rồng (Đà Nẵng) từ camera giao thông công khai, thay cho bối cảnh bãi đỗ xe trong đề. Ở Lab 1, nhóm fine-tune YOLO26s từ model VisDrone trên 30 ô ảnh tự gán nhãn, đóng gói thành hai microservice (đọc luồng RTSP và inference qua gRPC) chạy bằng Docker Compose, kèm 16 test tự động. So với 650 xe đếm tay trên 9 khung hình, hệ thống đếm lệch +8% với ô tô và −7% với xe máy, tương quan theo khung r = 0,99 và 0,92.

Ở Lab 2, model được xuất sang ONNX và OpenVINO (FP32, FP16, INT8), server nhận cả lô khung hình qua RPC `DetectBatch`, và phía client gom khung từ 8 camera. Trên CPU 2 nhân, OpenVINO INT8 xử lý một khung trong khoảng 0,17 s, nhanh gấp 5,5 lần PyTorch, model nhỏ còn 27% (9,9 MB) mà sai lệch đếm gần như giữ nguyên. Phát hiện chính: trên CPU nhỏ, gom lô không tăng thông lượng; lợi ích của nó là giảm 8 lần số lời gọi mạng.

## 1. Giới thiệu

Camera giao thông của Đà Nẵng phát hình công khai nhưng không cho ra số liệu: muốn biết mật độ xe phải đếm tay theo từng đợt. Nhóm chọn bài toán ước lượng số ô tô và xe máy đang có trong vùng nút giao Tây Cầu Rồng, mỗi khung lấy mẫu một lần, chạy trên máy chỉ có CPU.

**Mục tiêu theo đề:**

- **Lab 1:** fine-tune YOLO26 cho lớp đối tượng tự định nghĩa; dựng server inference gRPC xử lý input lỗi; dựng dịch vụ đọc luồng camera RTSP có tự kết nối lại; đóng gói bằng Docker Compose; viết test gRPC tự động \[3\].
- **Lab 2:** xuất model sang định dạng tăng tốc (ONNX, OpenVINO, TensorRT) ở FP16 hoặc INT8; server nhận cả lô ảnh và tự chọn engine nhanh nhất; giả lập 8 camera và gom lô phía client; đo độ trễ và thông lượng theo kích thước lô \[4\].

**Phạm vi và khác biệt so với đề:** nhóm giữ bối cảnh giao thông thay cho bãi đỗ xe và dùng YOLO26s thay cho YOLO26-Nano, vì xe máy trong khung chỉ rộng 6–10 px. Máy chạy không có GPU nên TensorRT có code nhưng chưa được kiểm thử.

## 2. Phương pháp – Lab 1: phát hiện xe và hai microservice

### 2.1. Dữ liệu

Nhóm cắt 15 khung hình của camera thành 30 ô ảnh 480×500 quanh nút giao (24 ô train, 6 ô val), gồm 803 hộp: 317 ô tô, 474 xe máy, 2 xe buýt, 10 xe tải. Model VisDrone gán nhãn trước, người sửa lại trên CVAT. Riêng để đánh giá số đếm, nhóm đếm tay 650 xe trong vùng đếm trên 9 khung hình trải từ 15:47 đến 17:56.

### 2.2. Model

YOLO26s khởi tạo từ trọng số đã học trên VisDrone (ảnh giao thông nhìn từ trên cao), đóng băng 10 lớp đầu, AdamW lr0 = 0,002, ảnh 640, batch 8, 60 epoch. Train trên CPU 2 nhân mất 20,7 phút. Model giữ 10 lớp VisDrone ở đầu ra và ánh xạ về 4 lớp của dự án (car, motorbike, bus, truck).

Vì xe máy quá nhỏ, detector không chạy trên cả khung mà:

1. thu khung về 1290×725;
2. cắt 4 ô 240×250 quanh nút giao, phóng 2× và chạy chung một lô;
3. đưa hộp về toạ độ khung, gộp trùng giữa các ô bằng NMS (IoU 0,5);
4. lọc theo ngưỡng từng lớp (ô tô 0,45, lớp khác 0,25) và đếm xe có tâm trong đa giác vùng đếm.

### 2.3. Server inference gRPC

Hợp đồng `protos/detector.proto` có ba RPC: `Detect` (một ảnh), `StreamDetect` (luồng hai chiều) và `HealthCheck`. Server lắng nghe cổng 50051. Ảnh hỏng hoặc tham số sai trả mã `INVALID_ARGUMENT`, lỗi trong model trả `INTERNAL`, không làm sập server.

### 2.4. Dịch vụ đọc luồng camera

Ingestion đọc luồng RTSP qua TCP, thu khung về 1290×725, nén JPEG chất lượng 85 rồi gọi `Detect`. Khi mất luồng, nó tự kết nối lại với thời gian chờ tăng dần 1, 2, 4, 8 giây. Kết quả đếm ghi ra file CSV.

### 2.5. Đóng gói và kiểm thử

Một `Dockerfile` nhiều target (inference, ingestion, camera giả lập) cùng MediaMTX làm máy chủ RTSP, nối bằng mạng bridge trong `docker-compose.yml`. Bộ `tests/test_grpc.py` gồm 16 test: trường hợp đúng, input lỗi, mất kết nối và chạy trọn luồng, dùng server giả của pytest-grpc.

## 3. Phương pháp – Lab 2: tăng tốc inference và xử lý theo lô

### 3.1. Xuất model sang định dạng tăng tốc

Từ `best.pt` của Lab 1, nhóm xuất 5 bản: ONNX FP32 (batch động), ONNX FP16, OpenVINO FP32, FP16 và INT8. Bản INT8 được lượng tử hoá bằng NNCF, hiệu chỉnh trên 30 ô ảnh của tập dữ liệu. Mỗi bản được chạy lại trên 9 khung đếm tay để kiểm tra độ chính xác đếm không bị giảm. TensorRT FP16 có code và `Dockerfile.gpu` nhưng chỉ build được khi có GPU NVIDIA.

### 3.2. Server batch

`server_accelerated.py` thêm RPC `DetectBatch` nhận 1–8 khung từ bất kỳ camera nào; mọi ô của mọi khung (4 ô mỗi khung) đi qua model trong một lần gọi. Server tự chọn engine theo thứ tự lấy từ benchmark: TensorRT FP16 (khi có CUDA), rồi OpenVINO INT8, FP16, FP32, ONNX và cuối cùng PyTorch. Cách xử lý lỗi:

- batch rỗng, quá 8 khung hoặc `confidence` ngoài \[0, 1) → từ chối cả batch bằng `INVALID_ARGUMENT`;
- một khung hỏng chỉ làm khung đó có trường `error`, các khung còn lại vẫn có kết quả;
- lỗi khi chạy model → `INTERNAL`.

### 3.3. Ingestion 8 camera và gom lô phía client

Tám camera giả lập phát lại cùng một đoạn video thật của nút giao, lệch nhau 37 giây. `ingest_batched.py` mở một thread cho mỗi camera, giữ luồng RTSP luôn được đọc và tự kết nối lại. Cả 8 camera lấy khung theo cùng một nhịp đồng hồ (15 giây), nên 8 khung của một nhịp vào hàng đợi gần như cùng lúc. Lô được gửi khi đủ `BATCH_SIZE` khung hoặc khi khung chờ lâu nhất quá `MAX_WAIT_MS`; hàng đợi có giới hạn, khi server không theo kịp thì khung mới bị bỏ và được đếm.

### 3.4. Cách đo

`scripts/benchmark.py` chạy mỗi runtime trong một tiến trình riêng, với lô 1, 2, 4 và 8 khung; mỗi cấu hình gồm 1 lần làm nóng và 5 lần đo trên khung hình thật. Máy đo: Intel Xeon 2,1 GHz, 2 vCPU (có AVX-512 VNNI và AMX), 7,8 GB RAM, không GPU. Bộ `tests/test_benchmark.py` gồm 13 test cho việc chọn engine, `DetectBatch`, khung hỏng trong lô, ngân sách thời gian thực và phần gom lô.

## 4. Kết quả

### 4.1. Lab 1: độ chính xác phát hiện và đếm

Trên 6 ô val, model đạt mAP50 = 0,808 và mAP50-95 = 0,615 (bảng 1). Precision thấp vì Ultralytics chọn ngưỡng theo F1 lớn nhất; khi chạy thật hệ thống dùng ngưỡng riêng từng lớp.

**Bảng 1. Kiểm định trên 6 ô val**

| Lớp | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| Tất cả | 0,449 | 0,796 | 0,808 | 0,615 |
| Ô tô | 0,624 | 0,924 | 0,896 | 0,702 |
| Xe máy | 0,364 | 0,890 | 0,774 | 0,452 |
| Xe tải | 0,358 | 0,575 | 0,752 | 0,690 |

Số đếm mới là thứ hệ thống cần. Trên 9 khung đếm tay, model đếm 240 ô tô (thực tế 223) và 399 xe máy (thực tế 427). Model VisDrone gốc chưa fine-tune đếm thiếu 76% xe máy trên cùng dữ liệu.

**Bảng 2. Số đếm trong vùng đếm so với đếm tay (9 khung, 650 xe)**

| Lớp | Model / đếm tay | Lệch tổng | MAE mỗi khung | Tương quan r |
| --- | --- | --- | --- | --- |
| Ô tô | 240 / 223 | +8% | 2,1 | 0,99 |
| Xe máy | 399 / 427 | −7% | 10,7 | 0,92 |

Lab 1 đạt đủ các yêu cầu chức năng: 3 RPC chạy được, input lỗi trả đúng mã gRPC, ingestion tự kết nối lại, toàn bộ hệ thống lên bằng một lệnh `docker compose up`, và 16 test gRPC đều qua.

### 4.2. Lab 2: kích thước, độ chính xác và tốc độ sau khi xuất

OpenVINO INT8 là lựa chọn tốt nhất: nhỏ nhất, gần nhanh nhất, và sai lệch đếm chỉ đổi 1–2 điểm phần trăm (bảng 3).

**Bảng 3. Các bản xuất: dung lượng và độ chính xác đếm (9 khung đếm tay)**

| Định dạng | Dung lượng (MB) | Ô tô: lệch · MAE · r | Xe máy: lệch · MAE · r |
| --- | --- | --- | --- |
| PyTorch / ONNX FP32 | 19,4 / 36,8 | +8% · 2,1 · 0,99 | −7% · 10,7 · 0,92 |
| ONNX FP16 | 18,7 | +8% · 2,1 · 0,99 | −7% · 10,8 · 0,92 |
| OpenVINO FP32 | 36,5 | +7% · 2,2 · 0,98 | −9% · 10,1 · 0,92 |
| OpenVINO FP16 | 18,6 | +7% · 2,1 · 0,98 | −9% · 10,4 · 0,92 |
| OpenVINO INT8 | 9,9 | +8% · 2,4 · 0,98 | −6% · 11,4 · 0,89 |

**Bảng 4. Tốc độ trên CPU 2 vCPU (1 lần làm nóng, 5 lần đo)**

| Runtime | ms/khung, lô 1 | ms/khung, lô 8 | Khung/s, lô 8 |
| --- | --- | --- | --- |
| PyTorch | 937 | 1157 | 0,86 |
| ONNX Runtime FP32 | 828 | 908 | 1,10 |
| ONNX Runtime FP16 | 922 | hết RAM (7,8 GB) | – |
| OpenVINO FP32 | 173 | 177 | 5,66 |
| OpenVINO FP16 | 164 | 177 | 5,64 |
| OpenVINO INT8 | 170 | 167 | 5,98 |
| OpenVINO INT8 qua gRPC `DetectBatch` | – | 181 | 5,53 |

Một lô 8 camera qua gRPC mất khoảng 1,45 s (p95 1,51 s); chạy trong Docker là 1,7–1,9 s. Với nhịp lấy mẫu 15 giây, hệ thống chỉ cần 0,53 khung/s, nên OpenVINO INT8 còn dư hơn 10 lần.

## 5. Thảo luận

### 5.1. Các đánh đổi chính

- **Cắt ô và phóng 2× thay vì chạy cả khung.** Xe máy chỉ rộng 6–10 px, dưới mức YOLO phát hiện ổn định. Cắt 4 ô làm chi phí mỗi khung tăng khoảng 4 lần, đổi lại đưa sai lệch xe máy từ −76% (model gốc) về −7%.
- **YOLO26s thay cho Nano.** Bản Small chậm hơn nhưng giữ được vật nhỏ tốt hơn; sau khi xuất OpenVINO INT8, tốc độ vẫn dư hơn 10 lần nhu cầu.
- **INT8 trên CPU có AMX.** CPU này tính FP32 và FP16 bằng bfloat16 nên ba độ chính xác chạy gần bằng nhau; riêng phần model, INT8 nhanh hơn FP32 khoảng 20% (35,5 so với 44,7 ms mỗi ô). Lợi ích lớn nhất của INT8 ở đây là model nhỏ hơn 3,7 lần.
- **Gom lô không tăng thông lượng trên CPU 2 nhân.** Mỗi khung đã là một lô 4 ô, đủ dùng hết hai nhân, nên thêm khung chỉ làm độ trễ tăng gần tuyến tính. Giá trị của lô ở đây là 1 lời gọi mạng cho 8 camera thay vì 8; trên GPU, lô mới tăng thông lượng rõ.
- **ONNX FP16 không có lợi trên CPU.** CPU không tính FP16 trực tiếp nên runtime phải đổi kiểu qua lại: chậm hơn FP32 và hết RAM ở lô 8 khung.

### 5.2. Hạn chế

- Tập dữ liệu nhỏ: 30 ô train/val, chỉ 2 xe buýt và 10 xe tải, nên kết quả hai lớp này chưa đáng tin.
- Ngưỡng 0,45 cho ô tô được chọn trên chính 9 khung đánh giá, nên sai lệch +8% có thể hơi lạc quan; cần thêm khung đếm tay độc lập.
- 9 khung đánh giá đều là ban ngày hoặc chạng vạng; chưa kiểm tra ban đêm và trời mưa.
- TensorRT chưa được chạy thử vì không có GPU; số liệu tốc độ chỉ đúng cho CPU có AMX đã đo.
- 8 camera Lab 2 là một video thật phát lại lệch thời gian, không phải 8 góc quay khác nhau.

### 5.3. Khác biệt so với đề

| Yêu cầu của đề | Nhóm làm | Lý do |
| --- | --- | --- |
| Bãi đỗ xe, YOLO26-Nano | Giao thông nút giao, YOLO26s | Giữ một bài toán xuyên suốt đến Final; xe máy quá nhỏ cho Nano |
| TensorRT FP16 trên GPU | OpenVINO INT8 trên CPU, TensorRT có code nhưng chưa chạy | Máy không có GPU |
| Đo thông lượng tăng theo lô | Đo đủ lô 1/2/4/8, kết quả không tăng | Giới hạn phần cứng, đã giải thích ở 5.1 |

## 6. Đóng góp cá nhân và bài học

### 6.1. Phần việc của người viết

Các ô trong ngoặc vuông cần người viết điền theo phân công thực tế của nhóm.

| Hạng mục | Lab | Việc đã làm | Sản phẩm |
| --- | --- | --- | --- |
| \[Ví dụ: gán nhãn và chia tập dữ liệu\] | 1 | \[mô tả ngắn\] | \[file, commit hoặc kết quả\] |
| \[Ví dụ: server gRPC và xử lý lỗi\] | 1 | \[mô tả ngắn\] | \[file, commit hoặc kết quả\] |
| \[Ví dụ: xuất OpenVINO INT8 và benchmark\] | 2 | \[mô tả ngắn\] | \[file, commit hoặc kết quả\] |
| \[Ví dụ: ingestion 8 camera, gom lô\] | 2 | \[mô tả ngắn\] | \[file, commit hoặc kết quả\] |

Ước lượng tỷ lệ đóng góp của người viết trong hai lab: \[..%\].

### 6.2. Bài học

- **Đo bằng số đếm, không chỉ bằng mAP.** mAP50 0,808 không nói được hệ thống đếm thiếu bao nhiêu xe; bộ 9 khung đếm tay mới cho thấy vấn đề của model gốc (−76% xe máy) và giá trị của việc cắt ô.
- **Benchmark trước khi tin vào lý thuyết.** Kỳ vọng ban đầu là INT8 nhanh hơn nhiều và lô lớn tăng thông lượng; đo thật trên CPU có AMX cho thấy cả hai giả định đều không đúng ở phần cứng này.
- **Thiết kế lỗi theo từng phần tử.** Để một khung hỏng không làm hỏng cả lô 8 camera cần trả lỗi ở cấp khung, không ở cấp RPC.
- **Kiểm tra lại độ chính xác sau mỗi lần xuất.** Mỗi định dạng được chạy lại trên cùng 9 khung, nên việc chọn INT8 dựa trên số liệu chứ không chỉ dựa trên tốc độ.
- &#91;Bài học riêng của người viết, nếu có\]

## 7. Kết luận

Hai lab tạo ra một hệ thống đếm xe chạy được từ camera đến số liệu: model đếm lệch trong khoảng ±8% so với đếm tay, và bản OpenVINO INT8 9,9 MB xử lý 8 camera trong khoảng 1,45 s mỗi nhịp trên CPU 2 nhân. Kết quả quan trọng nhất về kỹ thuật là cách cắt ô cho vật nhỏ (Lab 1) và việc đo chứng minh rằng trên CPU nhỏ, lợi ích của lô nằm ở số lời gọi mạng chứ không ở thông lượng (Lab 2). Hai bước tiếp theo hợp lý nhất: mở rộng tập đánh giá độc lập (ban đêm, trời mưa) và đo lại TensorRT trên GPU.

## Tài liệu tham khảo

1. MIT Writing and Humanistic Studies, [“Writing a Research Report”](https://web.mit.edu/21w732/www/Handouts/scientific-paper.htm) – cấu trúc IMRaD của báo cáo kỹ thuật.
2. IEEE Student Branch, [“Paper Structure”](https://edu.ieee.org/eg-ejust/paper-structure) – bố cục báo cáo theo IEEE: Title, Abstract, Introduction, Methodology, Results, Discussion, Conclusions, References.
3. DDM501.22, Đề Lab 1 – Custom CV Object Detection with YOLO26 (tài liệu môn học).
4. DDM501.22, Đề Lab 2 – Inference Acceleration & Batch Processing (tài liệu môn học).
5. Ultralytics, tài liệu YOLO26 và chức năng export (ONNX, OpenVINO, TensorRT).
6. P. Zhu và cộng sự, “Detection and Tracking Meet Drones Challenge”, IEEE TPAMI, 2021 – bộ dữ liệu VisDrone.
7. Intel, tài liệu OpenVINO và NNCF (lượng tử hoá sau huấn luyện).
8. Nhóm ABNQ, repo `khacbac/caurong-detector` (README mục 3–10, `runs/benchmark/benchmark.md`).

## Phụ lục. Đối chiếu tiêu chí chấm

**Lab 1 (5%)**

| Tiêu chí (trọng số) | Bằng chứng trong báo cáo | Trạng thái |
| --- | --- | --- |
| Working ML Model (25%) | Mục 2.2, bảng 1–2; đường cong mAP trong `runs/train/caurong_ft/` | Đạt (dùng YOLO26s) |
| gRPC Inference Server (25%) | Mục 2.3: 3 RPC, cổng 50051, `INVALID_ARGUMENT` và `INTERNAL` | Đạt |
| Stream Ingestion (20%) | Mục 2.4: RTSP qua TCP, resize, JPEG, tự kết nối lại 1–2–4–8 s | Đạt |
| Docker & Orchestration (15%) | Mục 2.5: Dockerfile nhiều target, Compose mạng bridge, test qua gRPC giả | Đạt |
| Documentation & Quality (15%) | README có sơ đồ và bảng mã lỗi; ruff check và format đều qua; 16 test | Đạt |

**Lab 2 (15%)**

| Tiêu chí (trọng số) | Bằng chứng trong báo cáo | Trạng thái |
| --- | --- | --- |
| Model Optimization & Export (25%) | Mục 3.1, bảng 3: INT8 = 27% dung lượng FP32, độ chính xác đếm giữ nguyên | Đạt (TensorRT chưa chạy thử) |
| Batched Inference Server (25%) | Mục 3.2: `DetectBatch` 1–8 khung, tự chọn engine, lỗi theo từng khung | Đạt |
| Multi-Stream Ingestion (20%) | Mục 3.3: 8 camera, thread mỗi camera, lấy mẫu đồng bộ, hàng đợi có giới hạn | Đạt |
| Stress Benchmark & Testing (20%) | Mục 3.4, bảng 4, mục 5.1; 13 test trong `tests/test_benchmark.py` | Đạt |
| Documentation (10%) | README mục 9: cấu hình máy, bảng dung lượng, benchmark, giải thích bf16/AMX | Đạt |

Docker cho Lab 2: `Dockerfile.cpu` (OpenVINO, ONNX Runtime) và `docker-compose.accelerated.yml` chạy đủ 8 camera; `Dockerfile.gpu` có nhưng chưa kiểm thử.
