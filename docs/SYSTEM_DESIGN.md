# Thiết kế hệ thống

Tài liệu mô tả kiến trúc tổng thể, luồng dữ liệu, cách triển khai và các quyết định thiết kế kèm đánh đổi. Bài toán và yêu cầu (FR, NFR) ở [PROBLEM_DEFINITION.md](PROBLEM_DEFINITION.md).

## 1. Kiến trúc tổng thể

Hệ thống gồm hai vòng: **vòng phục vụ** chạy liên tục để đếm xe, và **vòng phát triển model** tạo ra model mới một cách có kiểm soát. Hai vòng nối với nhau qua registry: chỉ model mang alias `@champion` mới được đưa vào phục vụ.

```mermaid
flowchart LR
    subgraph serving["Vòng phục vụ (docker-compose.accelerated.yml)"]
        CAM["8 camera RTSP<br/>(giả lập: ffmpeg + MediaMTX)"] -->|RTSP/TCP| ING["ingestion<br/>8 thread đọc camera<br/>lấy mẫu 15 s, JPEG<br/>gom batch ≤ 8"]
        ING -->|"gRPC DetectBatch"| INF["inference<br/>OpenVINO INT8<br/>4 ô ×2, NMS, ROI"]
        INF -->|"box + số xe trong vùng"| ING
        ING --> CSV[("counts CSV")]
    end
    subgraph obs["Giám sát"]
        PROM["Prometheus<br/>8 luật cảnh báo"] --> GRAF["Grafana<br/>dashboard"]
    end
    ING -.->|"metrics :9102<br/>số xe, drift ảnh, khung bỏ"| PROM
    INF -.->|"metrics :9101<br/>độ trễ, độ tin cậy"| PROM
    subgraph dev["Vòng phát triển model"]
        DATA[("data/: 30 ô ảnh có nhãn<br/>9 khung đếm tay")] --> PIPE["pipeline.run<br/>kiểm tra dữ liệu → train → đánh giá<br/>→ INT8 → cổng kiểm định"]
        PARAMS["params.yaml"] --> PIPE
        PIPE --> MLF["MLflow<br/>tracking + registry"]
    end
    MLF -->|"models:/caurong-vehicle-counter@champion"| INF
    subgraph ci["GitHub Actions"]
        LINT["ruff"] --> TEST["kiểm tra dữ liệu<br/>79 test, coverage ≥ 80%"] --> BUILD["build 4 image Docker"]
    end
```

Sơ đồ dạng chữ:

```
camera x8 --RTSP--> ingestion --gRPC DetectBatch--> inference(OpenVINO INT8)
                       |  \                              |
                       |   `--> counts.csv               |
                       `--metrics--> Prometheus <--metrics-'  --> Grafana, cảnh báo

data/ + params.yaml --> pipeline.run --> MLflow (runs, registry) --@champion--> inference
git push --> GitHub Actions: lint --> data checks + test --> docker build
```

## 2. Các thành phần

| Thành phần | Trách nhiệm | Công nghệ | Mã nguồn |
|---|---|---|---|
| Camera giả lập | Phát 8 luồng RTSP từ khung hình thật, lặp vô hạn; có chế độ làm tối camera để thử cảnh báo | ffmpeg, MediaMTX | `simulator/` |
| Ingestion | Đọc RTSP, lấy mẫu đồng bộ, resize 1290×725, JPEG, gom batch, tự kết nối lại, tính đặc trưng drift, ghi CSV | OpenCV, gRPC client, prometheus-client | `stream_ingestion/` |
| Inference | Chia ô, chạy model, gộp trùng giữa các ô, đếm trong vùng; tự chọn engine nhanh nhất | gRPC server, OpenVINO / ONNX Runtime / PyTorch | `inference_service/` |
| Hợp đồng | `Detect`, `StreamDetect`, `DetectBatch`, `HealthCheck`; mã lỗi chuẩn gRPC | Protocol Buffers | `protos/detector.proto` |
| Giám sát | Thu metric, cảnh báo, dashboard | Prometheus 3.8, Grafana 12.3 | `monitoring/` |
| Pipeline ML | Kiểm tra dữ liệu, train, đánh giá, export, đóng gói, cổng kiểm định, đăng ký | Ultralytics, MLflow 3.18 | `pipeline/`, `params.yaml` |
| Responsible AI | Đánh giá công bằng theo nhóm, độ bền theo điều kiện ảnh, EigenCAM | numpy, OpenCV | `responsible_ai/` |
| CI | Lint, kiểm tra dữ liệu, test, coverage, build image | GitHub Actions | `.github/workflows/ci.yml` |

## 3. Luồng dữ liệu của một nhịp đếm

1. Cứ 15 giây, 8 thread camera cùng lấy khung mới nhất (thread luôn đọc hết luồng nên không bị khung cũ).
2. Mỗi khung được resize về 1290×725, tính độ sáng, tương phản, độ nét, độ nhiễu để so với dữ liệu tham chiếu, rồi nén JPEG (khoảng 180 KB) và vào hàng đợi có giới hạn.
3. Ingestion gửi một `DetectBatch` khi đủ 8 khung hoặc khung chờ lâu nhất đã chờ 1 s.
4. Inference giải mã từng khung, cắt 4 ô 240×250 quanh nút giao, phóng 2×, chạy cả batch qua model, đưa box về toạ độ khung, NMS giữa các ô (IoU 0,5), lọc theo ngưỡng từng lớp (ô tô 0,45, còn lại 0,25) và đếm xe có tâm trong đa giác vùng đếm.
5. Ingestion ghi số đếm vào CSV và metric; khung lỗi được trả lỗi riêng, không làm hỏng các khung khác.

Một batch 8 khung mất khoảng 1,45 s qua gRPC, tức dưới 10% của chu kỳ 15 s.

## 4. Triển khai

| Môi trường | Cách chạy | Dùng cho |
|---|---|---|
| Lab 1 | `docker compose up` (`docker-compose.yml`): 1 camera, inference PyTorch | Kiểm tra chức năng |
| Phục vụ nhiều camera | `docker compose -f docker-compose.accelerated.yml up` | 8 camera, OpenVINO INT8, Prometheus `:9090`, Grafana `:3000` |
| Quản lý model | `docker compose -f docker-compose.mlflow.yml up -d` | MLflow `:5000` |
| Phân tích video ghi sẵn | `scripts/count_video_frames.py` | Đếm lại cả buổi (2 giờ trong 84 s) |

Hai mạng Docker tách nhau: `backend` (camera, ingestion, inference, không ra ngoài) và `monitoring`. Các cổng UI chỉ mở trên `127.0.0.1`. Ảnh Docker được build trong CI ở mỗi lần push.

**Thay model đang chạy:** pipeline đăng ký model mới và chỉ chuyển alias `@champion` khi qua cổng. Bản INT8 được export và kiểm tra ngay trong pipeline, nên bản đưa vào inference chính là bản đã đo.

**Mở rộng:** chỉ riêng inference xử lý khoảng 6 khung/s trên 2 nhân, tức về lý thuyết đủ cho khoảng 80 camera (5,5 khung/s × 15 s) ở chu kỳ 15 s. Thực tế giới hạn sớm hơn vì giải mã các luồng RTSP chạy trên cùng máy: thử chu kỳ 5 s với 8 camera đã bật cảnh báo `FramesDropped`. Hướng mở rộng là tách ingestion sang máy khác và chạy nhiều bản inference sau một load balancer gRPC; giao thức không phải đổi.

## 5. Quyết định thiết kế và đánh đổi

Mỗi quyết định ghi: các phương án, lựa chọn, bằng chứng đo được, và cái giá phải trả. Theo khung của môn học: xác định thuộc tính chất lượng → ưu tiên theo yêu cầu → đo → chọn và ghi lại → xem lại khi yêu cầu đổi.

### 5.1. Đếm mật độ theo khung lấy mẫu, không theo dõi từng xe

- **Phương án:** (a) phát hiện trên khung lấy mẫu mỗi 15 s; (b) chạy mọi khung và tracking để đếm lưu lượng.
- **Chọn (a).** Người dùng cần xu hướng mật độ, và (b) cần khoảng 25 khung/s mỗi camera, gấp hơn 300 lần, không thể trên CPU 2 nhân. (a) cũng tốt hơn cho quyền riêng tư vì không gán định danh cho xe.
- **Giá phải trả:** không biết lưu lượng (xe/giờ đi qua), chỉ biết số xe đang có trong vùng.

### 5.2. Chia ô và phóng to thay vì chạy trên cả khung

- **Bối cảnh:** xe máy chỉ rộng 6–10 px trong khung camera; model nhìn ảnh 640 px.
- **Chọn:** 4 ô 240×250 quanh nút giao, phóng 2×, chạy chung một batch, NMS giữa các ô.
- **Giá phải trả:** tốn 4 lần tính toán so với một ảnh; xe ở mép ô có thể bị cắt (giảm bằng NMS); vị trí ô phụ thuộc góc camera cố định. Ô tô dưới 10 px vẫn chỉ được tìm thấy 31%.

### 5.3. YOLO26s thay vì YOLO26-Nano

- **Chọn bản Small** vì xe máy rất nhỏ, cần nhiều năng lực hơn bản Nano mà đề Lab 1 gợi ý.
- **Bằng chứng:** với bản Small, OpenVINO INT8 vẫn đạt 0,17 s/khung, dư nhiều so với ngân sách 15 s, nên bản Nano không cần thiết về tốc độ. Nhóm chưa train bản Nano trên dữ liệu này để so độ chính xác; đây là một thí nghiệm có thể thêm vào pipeline (`--set train.base_model=...`).

### 5.4. Fine-tune từ VisDrone, đóng băng 10 lớp đầu

- **Chọn:** khởi tạo từ model đã học ảnh giao thông nhìn từ trên cao, giữ 10 lớp VisDrone ở đầu ra để dùng lại phần head, ánh xạ về 4 lớp của dự án theo tên.
- **Bằng chứng:** từ VisDrone gốc, sai lệch xe máy giảm từ −76% xuống −7% chỉ với 24 ảnh train.
- **Giá phải trả:** xe tải từ 89% về 0% recall sau fine-tune vì dữ liệu chỉ có 10 xe tải; ít dữ liệu nên kết quả dao động mạnh giữa các seed.

### 5.5. OpenVINO INT8 thay vì PyTorch

| Runtime | ms/khung | Dung lượng | Sai lệch xe máy |
|---|---|---|---|
| PyTorch | 937 | 36,5 MB (trọng số FP32) | −6,6% |
| OpenVINO INT8 | 170 | 9,9 MB | −7,3% |

- **Chọn INT8:** nhanh gấp 5,5 lần, nhỏ 3,7 lần, độ chính xác gần như giữ nguyên. Pipeline đo lại INT8 mỗi lần và cổng chặn nếu lệch quá 5 điểm %.
- **Giá phải trả:** thêm bước export và hiệu chỉnh (30 ô ảnh); trên CPU có AMX, INT8 không nhanh hơn FP16/FP32 của OpenVINO nhiều, lợi ích chính là dung lượng. TensorRT có code nhưng chưa chạy được vì không có GPU.

### 5.6. gRPC thay vì REST

- **Chọn gRPC:** gửi ảnh nhị phân không cần base64, hợp đồng có kiểu (`detector.proto`) sinh code cho cả hai phía, có streaming (`StreamDetect`), mã lỗi chuẩn (`INVALID_ARGUMENT`, `INTERNAL`).
- **Giá phải trả:** khó gọi thử bằng trình duyệt hay curl; cần bước sinh code từ proto (CI kiểm tra file sinh còn khớp).

### 5.7. Gom batch phía client

- **Bằng chứng:** trên CPU, batch 8 không tăng thông lượng (5,9 so với 6,0 khung/s) vì mỗi khung đã là batch 4 ô dùng hết 2 nhân; độ trễ mỗi batch tăng gần tuyến tính.
- **Vẫn chọn batch** vì giảm 8 lần số lời gọi mạng, và trên GPU batch sẽ tăng thông lượng rõ. Lấy mẫu đồng bộ giữa camera để 8 khung đến cùng lúc; `MAX_WAIT_MS` giới hạn độ trễ khi một camera rớt.
- **Giá phải trả:** độ trễ một nhịp khoảng 1,5 s thay vì 0,2 s; chấp nhận được với chu kỳ 15 s.

### 5.8. Hàng đợi có giới hạn, bỏ khung khi quá tải

- **Chọn bỏ khung mới và đếm số khung bỏ** thay vì để hàng đợi dài ra. Với bài toán mật độ, khung trễ vài phút ít giá trị hơn khung bị bỏ.
- **Giá phải trả:** có khoảng trống trong chuỗi số đếm khi quá tải; cảnh báo `FramesDropped` báo cho người vận hành.

### 5.9. Giám sát drift trên đặc trưng ảnh, không trên nhãn

- **Bối cảnh:** khi chạy thật không có đếm tay, nên không đo trực tiếp được độ chính xác.
- **Chọn:** so 4 đặc trưng ảnh (độ sáng, tương phản, độ nét vùng chi tiết, độ nhiễu) với 44 khung tham chiếu bằng z-score, kèm phân bố độ tin cậy của model (`ConfidenceDrop`).
- **Bằng chứng:** đánh giá độ bền cho thấy bản đầu chỉ dùng ảnh thu nhỏ nên không phát hiện được mờ và nhiễu; sau khi đo trên vùng chi tiết, mọi điều kiện làm sai số đếm hơn 10% đều có |z| > 3, còn khung bình thường cao nhất 2,97.
- **Giá phải trả:** drift ảnh là chỉ báo gián tiếp: không bắt được trường hợp ảnh vẫn bình thường mà phân bố xe thay đổi (ví dụ đông bất thường). Cần đếm tay định kỳ một số khung để kiểm tra lại.

### 5.10. Cổng kiểm định xét theo từng khung, không chỉ tổng

- **Chọn:** ngoài sai lệch tổng, cổng yêu cầu r xe máy ≥ 0,85, recall xe máy phía xa ≥ 75% và MAE không tệ hơn champion quá 1 xe/khung.
- **Bằng chứng:** lần train lại với seed 2 có tổng sai lệch chỉ −7% (như champion) nhưng r 0,84 và MAE 13,1; chỉ xét tổng thì model này đã thay champion.
- **Giá phải trả:** đánh giá trên 9 khung nên chính các ngưỡng cũng nhiễu; một model tốt hơn thật có thể bị chặn. Cách giảm: tăng số khung đếm tay.

### 5.11. MLflow tự host, backend sqlite

- **Chọn:** MLflow trong Docker, metadata trong sqlite, artifact do server phục vụ; registry với alias thay cho stage (cách MLflow 3 khuyến nghị).
- **Giá phải trả:** sqlite chỉ hợp một máy và ít người ghi đồng thời; khi nhiều người train song song nên chuyển sang PostgreSQL và lưu artifact trên object storage.

### 5.12. Không lưu ảnh

- **Chọn:** khung hình chỉ nằm trong bộ nhớ; chỉ số đếm và đặc trưng tổng hợp được lưu. Có test quét mã nguồn service để chặn việc ghi ảnh.
- **Giá phải trả:** khi số đếm bất thường, không thể xem lại đúng khung đó; muốn điều tra phải dùng lại luồng hoặc video ghi riêng.

## 6. Tóm tắt đánh đổi

| Thuộc tính | Ưu tiên | Đạt được nhờ | Hy sinh |
|---|---|---|---|
| Chạy trên CPU rẻ | Bắt buộc | Lấy mẫu 15 s, INT8, chia ô có giới hạn | Không đếm lưu lượng, không tracking |
| Độ chính xác đếm | Bắt buộc (≤ 15%) | Fine-tune, chia ô, ngưỡng theo lớp | Xe buýt và xe tải gộp vào ô tô |
| Tin được số liệu | Bắt buộc | Drift ảnh, cổng kiểm định, cảnh báo | Thêm hạ tầng (Prometheus, Grafana, MLflow) |
| Độ trễ | Mong muốn | Batch, gRPC | Một nhịp chậm hơn (1,5 s), vẫn dưới chu kỳ |
| Quyền riêng tư | Bắt buộc | Không lưu ảnh, không định danh | Không xem lại được khung bất thường |
| Mở rộng | Mong muốn | Service tách rời, giao thức ổn định | Hiện chạy một máy, chưa có load balancer |
