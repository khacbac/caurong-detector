# caurong-detector: đếm xe từ camera Tây Cầu Rồng bằng YOLO26 và gRPC

[![CI](https://github.com/khacbac/caurong-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/khacbac/caurong-detector/actions/workflows/ci.yml)

**Môn:** DDM501.22 – AI trong sản xuất: DevOps, DataOps, MLOps · **Lab 1:** Custom Computer Vision Object Detection with YOLO26 · **Lab 2:** Production Inference Acceleration and Batch Processing (mục 9) · **Chạy lại video 2 giờ:** mục 10 · **Monitoring:** mục 11 · **Responsible AI:** mục 12, [MODEL_CARD.md](MODEL_CARD.md)
**Nhóm ABNQ:** Hồ Khắc Bắc · Đặng Thành Nhân · Lê Trọng Quang · Nguyễn Việt Anh

Hệ thống phát hiện và đếm **ô tô, xe máy, xe buýt, xe tải** trong vùng nút giao của camera giao thông Tây Cầu Rồng (Đà Nẵng). Model hiện tại đếm tốt ô tô và xe máy, nhưng gộp xe buýt và xe tải vào ô tô (xem mục 10). Định nghĩa bài toán, mục tiêu và yêu cầu ở [docs/PROBLEM_DEFINITION.md](docs/PROBLEM_DEFINITION.md); kiến trúc tổng thể và các quyết định thiết kế kèm đánh đổi ở [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md). Kiến trúc tách thành hai microservice như đề Lab 1:

- **StreamIngestion:** đọc luồng RTSP của camera, cứ mỗi N giây lấy một khung hình, giảm kích thước, nén JPEG rồi gửi qua gRPC. Kết quả được ghi vào CSV.
- **ObjectDetectionInference:** server gRPC (cổng 50051) chạy model YOLO26s đã fine-tune, trả về các box, tên lớp, độ tin cậy và số xe trong vùng đếm.

Bối cảnh của nhóm là camera giao thông thay cho bãi đỗ xe trong đề mẫu. Model là YOLO26s thay cho YOLO26-Nano, vì xe máy ở camera này chỉ rộng 6–10 px và bản Nano khó bắt được.

## 1. Kiến trúc

```mermaid
flowchart LR
    subgraph backend["Docker network: backend (bridge, internal)"]
        SIM["camera-sim<br/>ffmpeg phát lại video<br/>đúng tốc độ, lặp vô hạn"] -->|RTSP publish| MTX["rtsp-server<br/>MediaMTX :8554"]
        MTX -->|RTSP / TCP| ING["ingestion<br/>stream_ingestion.ingest<br/>grab, lấy mẫu 15 s, resize 1290x725, JPEG q85"]
        ING -->|"gRPC Detect(DetectRequest)<br/>bytes JPEG ~180 KB"| INF["inference :50051<br/>inference_service.server<br/>YOLO26s, 4 ô x2, NMS, ROI"]
        INF -->|"DetectResponse<br/>boxes, class, conf, roi_counts"| ING
    end
    ING -->|append| CSV[("output/counts.csv")]
```

Sơ đồ dạng chữ, cho trình xem không hiển thị được Mermaid:

```
camera-sim --RTSP--> rtsp-server:8554 --RTSP/TCP--> ingestion --gRPC:50051--> inference
                                                         |  <-- DetectResponse --|
                                                         v
                                                output/counts.csv
```

**Cách model nhìn một khung hình.** Ở camera trên cao, xe máy chỉ vài pixel, nên detector không chạy model trên cả khung hình. Nó resize khung về 1290×725, cắt vùng quanh nút giao thành 2×2 ô 240×250 px, phóng mỗi ô lên 2 lần và chạy cả 4 ô trong một batch. Sau đó detector đưa box về toạ độ khung gốc, gộp trùng giữa các ô bằng NMS và đánh dấu box có tâm nằm trong đa giác vùng đếm (ROI).

## 2. Cấu trúc thư mục

```
caurong-detector/
├── protos/
│   ├── detector.proto            # Hợp đồng gRPC
│   └── detector_pb2*.py, .pyi    # Code Python sinh từ proto (đã compile sẵn)
├── inference_service/
│   ├── detector.py               # Nạp YOLO26, chia ô, NMS, ánh xạ lớp, ROI
│   ├── server.py                 # gRPC server cổng 50051
│   ├── detector_accelerated.py   # Lab 2: tự chọn engine nhanh nhất, batch nhiều khung
│   ├── server_accelerated.py     # Lab 2: gRPC server có DetectBatch
│   └── healthcheck.py            # Dùng cho Docker HEALTHCHECK
├── stream_ingestion/
│   ├── ingest.py                 # Đọc RTSP, lấy mẫu, JPEG, gọi gRPC, tự kết nối lại
│   └── ingest_batched.py         # Lab 2: 8 camera, hàng đợi chung, gom batch phía client
├── data/
│   ├── dataset.yaml              # Cấu hình train YOLO
│   ├── train/{images,labels}/    # 24 ô ảnh
│   ├── val/{images,labels}/      # 6 ô ảnh
│   └── eval/                     # 9 khung hình đếm tay để đánh giá số đếm
├── models/
│   ├── best.pt                   # Model đã fine-tune (dùng khi chạy)
│   ├── yolo26s_visdrone.pt       # Điểm khởi đầu: YOLO26s train trên VisDrone
│   └── accelerated/              # Lab 2: ONNX FP32/FP16, OpenVINO FP32/FP16/INT8 + export_report.json
├── runs/train/caurong_ft/        # Log train: results.csv, results.png, đường cong PR/F1, confusion matrix
├── runs/train/caurong_ft_val/    # Kiểm định cuối trên tập val
├── runs/benchmark/               # Lab 2: benchmark.csv, benchmark.md, fps_vs_batch.png
├── runs/video_2h/                # Số đếm 481 khung của video 2 giờ, ảnh kiểm tra khung 17
├── simulator/media/sample_caurong.mp4   # Video 140 s ghép từ 35 khung hình thật của camera (Lab 1)
├── simulator/media/caurong_live.mp4     # 5 phút video thật của camera, 720p 15 fps, phát lại như 8 camera live
├── simulator/publish_cameras.sh  # Lab 2: phát 8 luồng RTSP cam1..cam8 từ video
├── scripts/evaluate_counts.py    # So số đếm của model với đếm tay
├── scripts/benchmark.py          # Lab 2: latency/FPS theo batch size và runtime
├── scripts/count_video_frames.py # Đếm xe trên các khung cắt từ video ghi sẵn (mục 10)
├── tests/test_grpc.py            # Test tích hợp Lab 1 (pytest-grpc)
├── tests/test_benchmark.py       # Test Lab 2: engine, DetectBatch, tải, gom batch
├── tests/test_responsible_ai.py  # Test ghép box, nhóm, điều kiện ảnh, EigenCAM, quyền riêng tư
├── tests/test_monitoring.py      # Test metrics, drift, và cấu hình Prometheus/Grafana khớp với code
├── tests/test_pipeline.py        # Test kiểm tra dữ liệu, ánh xạ lớp, cổng kiểm định, model pyfunc
├── tests/test_units.py           # Unit test: health check, lỗi model, cấu hình, camera và server không phản hồi
├── .github/workflows/ci.yml      # CI: lint → kiểm tra dữ liệu + test + coverage → build Docker
├── train_yolo26.py               # Script fine-tune
├── export_accelerated.py         # Lab 2: xuất ONNX / OpenVINO / TensorRT
├── Dockerfile                    # Multi-target: inference, ingestion, camera-sim
├── Dockerfile.cpu                # Lab 2: inference OpenVINO + ONNX Runtime
├── Dockerfile.gpu                # Lab 2: inference TensorRT (chưa kiểm thử, không có GPU)
├── docker-compose.yml            # Lab 1: 4 service trên một mạng bridge nội bộ
├── docker-compose.accelerated.yml  # Lab 2: 8 camera + ingestion batch + inference CPU + Prometheus + Grafana
├── monitoring/                   # Prometheus (scrape, cảnh báo), Grafana (dashboard), drift_reference.json
├── inference_service/metrics.py  # Metrics của inference: độ trễ, batch, độ tin cậy, engine
├── stream_ingestion/metrics.py   # Metrics của ingestion: số xe theo camera, khung bỏ/lỗi, hàng đợi, drift
├── stream_ingestion/viewer.py    # Trang xem trực tiếp: video camera, khung vừa phân tích có box, số đếm, drift
├── demo/                         # start.sh, incident.sh, reset.sh và dữ liệu MLflow rút gọn cho demo
├── .devcontainer/                # GitHub Codespaces: mở codespace là cả hệ thống tự chạy
├── stream_ingestion/drift.py     # Độ sáng, độ tương phản, độ nét của khung và z-score so với tham chiếu
├── scripts/build_drift_reference.py  # Tạo monitoring/drift_reference.json từ 44 khung tham chiếu
├── responsible_ai/               # Đánh giá công bằng, độ bền theo điều kiện ảnh, EigenCAM
├── scripts/responsible_ai_report.py  # Chạy toàn bộ đánh giá, ghi docs/rai/*.json và hình
├── docs/RESPONSIBLE_AI.md        # Báo cáo Responsible AI
├── MODEL_CARD.md                 # Model card: mục đích, dữ liệu, kết quả, giới hạn
├── params.yaml                   # Tham số train, ngưỡng phát hiện, luật cổng kiểm định, tên MLflow
├── pipeline/                     # Pipeline ML: kiểm tra dữ liệu → train → đánh giá → INT8 → MLflow → cổng → registry
├── docker-compose.mlflow.yml     # MLflow tracking server + registry (cổng 5000)
├── docs/PROBLEM_DEFINITION.md    # Bài toán, người dùng, mục tiêu 3 tầng, yêu cầu, ràng buộc
├── docs/SYSTEM_DESIGN.md         # Kiến trúc tổng thể, triển khai, 12 quyết định thiết kế và đánh đổi
├── docs/DEMO_SCRIPT.md          # Kịch bản live demo, phương án dự phòng, câu hỏi có thể gặp
├── docs/EXPERIMENTS.md           # Lịch sử model, sinh từ MLflow bằng python -m pipeline.report
├── requirements.txt
└── pyproject.toml                # Cấu hình ruff (PEP8, docstring)
```

## 3. Chạy nhanh bằng Docker Compose

Yêu cầu: Docker 24+ và Docker Compose v2. Không cần GPU.

```bash
docker compose up --build              # lần đầu build mất vài phút (PyTorch CPU)
# Một cửa sổ khác:
tail -f output/counts.csv
docker compose logs -f ingestion inference
docker compose down
```

Mặc định cứ 15 giây phân tích một khung hình. Muốn xem kết quả nhanh hơn khi demo:

```bash
SAMPLE_INTERVAL_S=4 docker compose up
```

Kiểm tra khả năng tự kết nối lại: `docker compose stop camera-sim`, đợi vài giây rồi `docker compose start camera-sim`. Log của ingestion sẽ hiện `retrying in 1 s, 2 s, 4 s…`, sau đó `connected` và tiếp tục đếm.

Mạng `backend` có `internal: true`, nên các container không ra được internet và không mở cổng nào ra máy chủ. Muốn gọi gRPC từ máy chủ, chạy server ngoài Docker như mục 4.

## 4. Chạy không dùng Docker

```bash
python -m venv .venv && source .venv/bin/activate          # Python 3.10+
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# (tuỳ chọn) compile lại proto sau khi sửa detector.proto
python -m grpc_tools.protoc -I. --python_out=. --pyi_out=. --grpc_python_out=. protos/detector.proto

# Terminal 1: inference
python -m inference_service.server

# Terminal 2: camera giả lập (cần MediaMTX và ffmpeg)
docker run --rm -p 8554:8554 bluenviron/mediamtx:1.22.1
ffmpeg -re -stream_loop -1 -i simulator/media/sample_caurong.mp4 -c copy \
       -rtsp_transport tcp -f rtsp rtsp://localhost:8554/caurong

# Terminal 3: ingestion
python -m stream_ingestion.ingest --source rtsp://localhost:8554/caurong --interval 4
```

`--source` nhận cả đường dẫn file video, ví dụ `--source video.mp4 --interval 0 --max-frames 10`.

### Biến môi trường

| Service | Biến | Mặc định | Ý nghĩa |
|---|---|---|---|
| inference | `MODEL_PATH` | `models/best.pt` | File weights |
| inference | `DEVICE` | `cpu` | `cpu` hoặc chỉ số GPU (`0`) |
| inference | `CLASS_CONFIDENCE` | `car=0.45,motorbike=0.25,bus=0.25,truck=0.25` | Ngưỡng tin cậy riêng cho từng lớp |
| inference | `GRPC_PORT` / `GRPC_MAX_WORKERS` / `MAX_MESSAGE_MB` | `50051` / `4` / `10` | Cấu hình server |
| ingestion | `RTSP_URL` | `rtsp://localhost:8554/caurong` | Luồng camera hoặc file video |
| ingestion | `INFERENCE_ADDR` | `localhost:50051` | Địa chỉ gRPC |
| ingestion | `SAMPLE_INTERVAL_S` | `15` | Số giây giữa hai khung được phân tích |
| ingestion | `FRAME_WIDTH` / `FRAME_HEIGHT` / `JPEG_QUALITY` | `1290` / `725` / `85` | Kích thước và chất lượng ảnh gửi đi |
| ingestion | `OUTPUT_CSV` / `MAX_FRAMES` | `output/counts.csv` / `0` | Nơi ghi kết quả; dừng sau N khung (0 = chạy mãi) |

## 5. Hợp đồng gRPC

Service `caurong.detector.v1.VehicleDetector` (`protos/detector.proto`):

| RPC | Kiểu | Dùng khi |
|---|---|---|
| `Detect(DetectRequest) → DetectResponse` | unary | Một khung hình mỗi lần gọi (ingestion dùng cách này) |
| `StreamDetect(stream DetectRequest) → stream DetectResponse` | bidirectional | Nhiều khung liên tục trên một kết nối HTTP/2 |
| `HealthCheck → HealthCheckResponse` | unary | Kiểm tra model đã sẵn sàng (Docker healthcheck) |

`DetectRequest` gồm `image` (bytes JPEG/PNG), `camera_id`, `frame_id`, `captured_at` và `confidence` (tuỳ chọn: 0 giữ ngưỡng riêng từng lớp, giá trị khác 0 áp một ngưỡng cho mọi lớp). `DetectResponse` gồm danh sách `detections` (`class_name`, `class_id`, `confidence`, `box` theo pixel của ảnh đã gửi, `in_roi`), `roi_counts` (số xe trong vùng đếm theo lớp), kích thước ảnh và `inference_ms`.

**Mã lỗi:**

| Trường hợp | Status code |
|---|---|
| Payload rỗng, không giải mã được thành ảnh, JPEG bị cắt | `INVALID_ARGUMENT` |
| Ảnh có cạnh nhỏ hơn 64 px | `INVALID_ARGUMENT` |
| `confidence` ngoài khoảng [0, 1) | `INVALID_ARGUMENT` |
| Request lớn hơn `MAX_MESSAGE_MB` | `RESOURCE_EXHAUSTED` (gRPC tự trả) |
| Lỗi khi chạy model | `INTERNAL` |
| Server không chạy | `UNAVAILABLE` phía client; ingestion bỏ qua khung đó và thử lại ở khung sau |

Gọi thử bằng Python:

```python
import grpc
from protos import detector_pb2, detector_pb2_grpc

stub = detector_pb2_grpc.VehicleDetectorStub(grpc.insecure_channel("localhost:50051"))
with open("data/eval/frames/17_0139.jpg", "rb") as f:
    reply = stub.Detect(detector_pb2.DetectRequest(image=f.read(), camera_id="demo", frame_id=1))
print(dict(reply.roi_counts), f"{reply.inference_ms:.0f} ms")
```

## 6. Dữ liệu và train

- **Dữ liệu train:** 30 ô ảnh 480×500 px (24 train, 6 val), cắt từ 15 khung hình camera ngày 26/08/2026. Có 803 box: 317 ô tô, 474 xe máy, 2 xe buýt, 10 xe tải. Nhãn do model VisDrone gán trước, sau đó người sửa trên CVAT.
- **Lớp:** `dataset.yaml` giữ 10 lớp VisDrone để dùng lại được phần head của model nền. Detector ánh xạ đầu ra về 4 lớp của dự án: car và van → `car`, motor → `motorbike`, bus → `bus`, truck → `truck`. Các lớp người và xe đạp bị bỏ.
- **Lệnh train:**

```bash
python train_yolo26.py --device cpu --promote      # hoặc --device 0 nếu có GPU
```

Cấu hình: khởi tạo từ `models/yolo26s_visdrone.pt`, đóng băng 10 lớp đầu, AdamW lr0 0.002, ảnh 640, batch 8, 60 epoch, patience 20, seed 0. Trên CPU 2 nhân, train mất 20,7 phút.

**Kết quả kiểm định trên 6 ô val** (`runs/train/caurong_ft_val/`):

| Lớp | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Tất cả | 0,449 | 0,796 | 0,808 | 0,615 |
| car | 0,624 | 0,924 | 0,896 | 0,702 |
| motor (xe máy) | 0,364 | 0,890 | 0,774 | 0,452 |
| truck | 0,358 | 0,575 | 0,752 | 0,690 |

Precision và recall ở bảng trên được tính tại ngưỡng mà Ultralytics chọn để F1 lớn nhất trên đường cong. Khi chạy thật, hệ thống dùng ngưỡng riêng cho từng lớp ở mục 3–4.

**Số đếm trong vùng đếm, so với đếm tay trên 9 khung hình** (`python scripts/evaluate_counts.py`):

| Lớp | Model / đếm tay | Sai lệch tổng | Sai lệch trung bình mỗi khung | Tương quan r |
|---|---|---|---|---|
| Ô tô | 240 / 223 | +8% | 2,1 | 0,99 |
| Xe máy | 399 / 427 | −7% | 10,7 | 0,92 |

Ngưỡng 0,45 cho ô tô được chọn trên chính 9 khung hình này, nên con số ô tô có thể hơi lạc quan. Cần thêm ảnh đếm tay độc lập để kiểm tra lại.

> **Ghi chú:** bản fine-tune trước đây trên Colab dừng sớm ở epoch 21 và đếm thiếu khoảng 72% xe máy, nên khi đó nhóm phải nhân số xe máy với hệ số 3,5. Lần train lại đủ 60 epoch trong repo này đã bỏ được hệ số đó.

## 7. Test

```bash
pytest                       # 84 test: 16 Lab 1, 13 Lab 2, 13 unit, 10 monitoring, 12 Responsible AI, 15 pipeline, 5 viewer
pytest --cov                 # kèm coverage của inference_service và stream_ingestion (ngưỡng 80%, hiện 90%)
pytest tests/test_grpc.py --grpc-fake-server   # Lab 1 qua server giả lập trong tiến trình (1 test cần cổng thật bị bỏ qua)
ruff check . && ruff format --check .
```

| Nhóm | Test |
|---|---|
| Happy path | HealthCheck; khung hình thật trả về đúng 4 lớp, box nằm trong ảnh, `roi_counts` khớp với các box `in_roi`; box theo đúng kích thước ảnh đã gửi; `confidence` override; `StreamDetect` trả lời đủ và đúng thứ tự |
| Input lỗi | payload rỗng, bytes rác, JPEG bị cắt, ảnh quá nhỏ, `confidence` ngoài khoảng → `INVALID_ARGUMENT` |
| Lỗi kết nối | inference server không chạy → ingestion bỏ qua khung, không crash; camera chết → thử lại theo backoff rồi dừng sau `max_reconnects` |
| End-to-end | file video → ingestion → gRPC → CSV |
| Hàm phụ | resize + nén JPEG, backoff 1-2-4-8 giây, đọc ngưỡng theo lớp |

### CI trên GitHub Actions

Mỗi lần push lên `main` hoặc mở pull request, `.github/workflows/ci.yml` chạy ba job theo thứ tự:

| Job | Làm gì | Dừng khi |
|---|---|---|
| `lint` | `ruff check` (PEP8, docstring, import) và `ruff format --check` | Có lỗi style |
| `test` | Cài PyTorch CPU và `requirements.txt`, kiểm tra file sinh từ `detector.proto` còn khớp, chạy toàn bộ pytest kèm coverage | Có test lỗi hoặc coverage dưới 80% |
| `docker` | Build 4 image: `inference`, `ingestion`, `camera-sim` (Dockerfile) và `Dockerfile.cpu`, không push | Một image build lỗi |

Báo cáo coverage hiện ở trang tóm tắt của mỗi lần chạy; `coverage.xml` và `test-results.xml` được lưu làm artifact.

## 8. Hiệu năng đo được

| Môi trường | Một khung hình (4 ô) | Ghi chú |
|---|---|---|
| Docker, CPU 2 nhân Xeon 2,1 GHz, PyTorch | khoảng 1,0–1,2 s | Đo bằng `inference_ms` trong log; vòng gọi gRPC thêm khoảng 10–35 ms |
| CPU 2 nhân, OpenVINO INT8 (Lab 2) | khoảng 0,17 s | Xem mục 9.5 |
| Colab GPU T4 | 0,08 s cho model, 0,75 s tính cả đọc khung | Số đo của nhóm ngày 13/12/2026 |

Với nhịp lấy mẫu 15 giây, mọi cấu hình đều kịp xử lý theo thời gian thực.

## 9. Lab 2: tăng tốc inference và xử lý theo batch

Lab 2 mở rộng hệ thống từ 1 camera lên **8 camera**. Có ba thay đổi:
- Model được biên dịch sang runtime tối ưu cho phần cứng.
- Server nhận nhiều khung trong một lần gọi (`DetectBatch`).
- Phía client gom khung của 8 camera thành batch.

### 9.1. Máy đo

| Thành phần | Cấu hình |
|---|---|
| CPU | Intel Xeon 2,1 GHz, **2 vCPU**, có AVX-512 VNNI và AMX |
| RAM | 7,8 GB |
| GPU | Không có (TensorRT chưa đo được) |
| Phần mềm | Python 3.13, PyTorch 2.15 (CPU), Ultralytics 8.4.229, ONNX Runtime 1.29.0, OpenVINO 2026.5.1 |

### 9.2. Xuất model (`export_accelerated.py`)

```bash
python export_accelerated.py                          # mọi định dạng máy này hỗ trợ
python export_accelerated.py --targets openvino_int8  # chỉ một định dạng
```

| Định dạng | Dung lượng | So với FP32 | Thời gian xuất | Ghi chú |
|---|---|---|---|---|
| PyTorch `best.pt` | 19,38 MB | – | – | Ultralytics lưu trọng số FP16, khi chạy tính bằng FP32 |
| ONNX FP32 | 36,80 MB | 100% | 7,4 s | batch động |
| ONNX FP16 | 18,74 MB | 51% | 0,4 s | đổi từ FP32 bằng công cụ của ONNX Runtime, giữ đầu vào/ra FP32 |
| OpenVINO FP32 | 36,51 MB | 100% | 3,3 s | |
| OpenVINO FP16 | 18,58 MB | 51% | 3,2 s | |
| OpenVINO INT8 | 9,93 MB | 27% | 24,9 s | lượng tử hoá bằng NNCF, hiệu chỉnh trên 30 ô ảnh (`data/calibration.yaml`) |
| TensorRT FP16 | – | – | – | chỉ build khi có GPU NVIDIA (`Dockerfile.gpu`) |

**Độ chính xác đếm sau khi xuất** (`python scripts/evaluate_counts.py --model <đường dẫn>`, 9 khung đếm tay):

| Định dạng | Ô tô (lệch tổng · MAE/khung · r) | Xe máy (lệch tổng · MAE/khung · r) |
|---|---|---|
| PyTorch, ONNX FP32 | +8% · 2,1 · 0,99 | −7% · 10,7 · 0,92 |
| ONNX FP16 | +8% · 2,1 · 0,99 | −7% · 10,8 · 0,92 |
| OpenVINO FP32 | +7% · 2,2 · 0,98 | −9% · 10,1 · 0,92 |
| OpenVINO FP16 | +7% · 2,1 · 0,98 | −9% · 10,4 · 0,92 |
| OpenVINO INT8 | +8% · 2,4 · 0,98 | −6% · 11,4 · 0,89 |

FP16 và INT8 gần như không làm giảm độ chính xác đếm. INT8 chỉ giảm nhẹ tương quan xe máy, từ 0,92 xuống 0,89.

### 9.3. Server batch (`server_accelerated.py`)

```bash
python -m inference_service.server_accelerated     # ENGINE=auto: chọn engine nhanh nhất có sẵn
ENGINE=openvino_fp16 python -m inference_service.server_accelerated
```

- **Chọn engine tự động** theo thứ tự `tensorrt_fp16` (khi có CUDA) → `openvino_int8` → `openvino_fp16` → `openvino_fp32` → `onnx_fp32` → `onnx_fp16` → `pytorch`. Thứ tự này lấy từ kết quả benchmark ở mục 9.5. `HealthCheck` trả về engine đang dùng và kích thước batch tối đa.
- **`DetectBatch`** nhận 1–8 khung, thuộc bất kỳ camera nào. Tất cả các ô ảnh (4 ô mỗi khung) được đưa qua model trong một lần gọi.
- **Kiểm tra đầu vào:**
  - Batch rỗng, batch quá `MAX_BATCH_FRAMES` hoặc `confidence` ngoài [0, 1) bị từ chối cả batch bằng `INVALID_ARGUMENT`.
  - Một khung hỏng **không làm hỏng cả batch**: kết quả của khung đó có trường `error`, các khung còn lại vẫn được xử lý.
  - Lỗi khi chạy model trả về `INTERNAL`.
- Các RPC của Lab 1 (`Detect`, `StreamDetect`) vẫn dùng được trên server này.

### 9.4. Ingestion 8 camera (`ingest_batched.py`)

```bash
python -m stream_ingestion.ingest_batched --rtsp-base rtsp://localhost:8554/cam --cameras 8 --interval 15
```

- **Đọc camera:** mỗi camera có một thread riêng. Thread giữ luồng RTSP luôn được đọc hết và tự kết nối lại theo backoff.
- **Lấy mẫu đồng bộ:** cả 8 camera lấy khung theo **cùng nhịp đồng hồ** (mỗi 15 giây). Nhờ vậy 8 khung của một nhịp vào hàng đợi gần như cùng lúc và đi chung một batch.
- **Gom batch:** gửi ngay khi đủ `BATCH_SIZE` khung, hoặc khi khung chờ lâu nhất đã chờ `MAX_WAIT_MS`. Một camera bị rớt không giữ các camera khác lại.
- **Hàng đợi có giới hạn** (`QUEUE_SIZE`): khi server không theo kịp, khung mới bị bỏ và được đếm, thay vì để độ trễ tăng mãi.

### 9.5. Benchmark (`scripts/benchmark.py`)

```bash
python scripts/benchmark.py --batches 1 2 4 8 --repeats 5 --grpc
```

Mỗi runtime chạy trong một tiến trình riêng. Mỗi cấu hình gồm 1 lần chạy làm nóng và 5 lần đo, trên khung hình thật. Bảng đầy đủ nằm trong `runs/benchmark/benchmark.md`; dưới đây là trích batch 1 và batch 8:

| Runtime | Batch (khung) | Latency/batch (ms, mean · p95) | ms/khung | Khung/s |
|---|---|---|---|---|
| PyTorch | 1 | 937 · 997 | 937 | 1,07 |
| PyTorch | 8 | 9254 · 9384 | 1157 | 0,86 |
| ONNX Runtime FP32 | 1 | 828 · 881 | 828 | 1,21 |
| ONNX Runtime FP32 | 8 | 7268 · 7931 | 908 | 1,10 |
| ONNX Runtime FP16 | 1 | 922 · 995 | 922 | 1,08 |
| ONNX Runtime FP16 | 8 | hết bộ nhớ (7,8 GB) | | |
| OpenVINO FP32 | 1 | 173 · 191 | 173 | 5,79 |
| OpenVINO FP32 | 8 | 1413 · 1498 | 177 | 5,66 |
| OpenVINO FP16 | 1 | 164 · 190 | 164 | 6,11 |
| OpenVINO FP16 | 8 | 1418 · 1503 | 177 | 5,64 |
| OpenVINO INT8 | 1 | 170 · 180 | 170 | 5,87 |
| OpenVINO INT8 | 8 | 1337 · 1487 | 167 | 5,98 |
| OpenVINO INT8 qua gRPC `DetectBatch` | 8 | 1448 · 1511 | 181 | 5,53 |

![Throughput và latency theo batch size](runs/benchmark/fps_vs_batch.png)

**Nhận xét:**

1. **OpenVINO nhanh hơn PyTorch khoảng 5,5 lần** trên CPU này: 165–175 ms/khung so với khoảng 940 ms. Với 8 camera lấy mẫu 15 giây/lần (cần 0,53 khung/s), mọi runtime đều đủ, nhưng OpenVINO còn dư hơn 10 lần.
2. **Trên OpenVINO, INT8, FP16 và FP32 chạy gần bằng nhau.** CPU này có AMX nên OpenVINO mặc định tính FP32 và FP16 bằng bfloat16 (`INFERENCE_PRECISION_HINT = bf16`). Đo riêng phần model: INT8 mất 35,5 ms mỗi ô, FP32 44,7 ms mỗi ô, tức INT8 nhanh hơn khoảng 20%; phần còn lại (cắt ô, phóng ảnh, NMS, lọc vùng đếm) tốn 12–19 ms mỗi khung. Lợi ích lớn nhất của INT8 ở đây là **model nhỏ hơn 3,7 lần**. Trên CPU không có AMX, khoảng cách tốc độ sẽ lớn hơn.
3. **Batch lớn không tăng throughput trên 2 vCPU.** Mỗi khung đã là một batch 4 ô, đủ dùng hết 2 nhân, nên gom thêm khung chỉ làm latency tăng gần tuyến tính. Batching sẽ có ích rõ trên GPU, nơi một ô 640×640 chưa đủ làm GPU bận. Trên CPU nhỏ, giá trị của batch nằm ở chỗ **giảm số lần gọi mạng**: 1 RPC cho 8 camera thay vì 8 RPC.
4. **ONNX Runtime FP16 trên CPU không có lợi.** CPU không tính FP16 trực tiếp nên runtime phải chuyển kiểu qua lại: chậm hơn FP32 và hết 7,8 GB RAM ở batch 8 khung (32 ô).
5. **gRPC gần như không thêm chi phí:** 169 ms/khung qua gRPC so với 170 ms khi gọi trực tiếp ở batch 1.

### 9.6. Chạy bằng Docker

```bash
python export_accelerated.py                                   # tạo models/accelerated/
docker compose -f docker-compose.accelerated.yml up --build
tail -f output/counts_batched.csv                              # mỗi dòng: camera, số xe, batch_size, thời gian chờ
SAMPLE_INTERVAL_S=5 docker compose -f docker-compose.accelerated.yml up   # nhịp nhanh hơn để demo
```

- **`Dockerfile.cpu`** đóng gói OpenVINO và ONNX Runtime cùng các model đã xuất. Engine được chọn bằng biến `ENGINE` (mặc định `auto`).
- **Kết quả chạy thử trong Docker** trên máy ở mục 9.1: mỗi nhịp gom đủ 8 khung của 8 camera; một batch xử lý trên OpenVINO INT8 mất **1,7–1,9 giây**. Thời gian này cao hơn mục 9.5 vì 8 tiến trình ffmpeg và 8 bộ giải mã RTSP cùng dùng chung 2 vCPU.
- **Thử ngắt camera:** khi tắt cả 8 camera giả lập rồi bật lại, ingestion tự kết nối lại. Trong lúc các camera kết nối lại ở các thời điểm khác nhau, batch tạm nhỏ lại (1–6 khung), rồi trở về 8 khung từ nhịp tiếp theo.
- **`Dockerfile.gpu`** (TensorRT FP16) **chưa được kiểm thử** vì không có GPU NVIDIA. Engine TensorRT gắn với từng GPU, nên container sẽ tự build `best.engine` từ `best.pt` ở lần khởi động đầu.

### 9.7. Test Lab 2 (`tests/test_benchmark.py`, 13 test)

| Nhóm | Test |
|---|---|
| Model đã xuất | `auto` chọn đúng engine ưu tiên cao nhất đang có; FP16 nhỏ hơn 60% FP32 và INT8 nhỏ hơn 35% FP32; tên engine lạ bị từ chối; batch cho cùng số đếm với từng khung riêng (lệch tối đa 1) |
| DetectBatch | HealthCheck báo engine và giới hạn batch; 8 khung trả về đúng 8 kết quả theo thứ tự camera; một khung hỏng không làm hỏng batch; batch rỗng hoặc 9 khung → `INVALID_ARGUMENT` |
| Tải | Batch 8 khung trả về trong giới hạn `LATENCY_BUDGET_S` (mặc định 15 s) và đạt ít nhất 8/15 khung/s; batch 8 không làm throughput giảm dưới 70% so với gọi từng khung |
| Gom batch phía client | `collect_batch` gửi khi đủ batch hoặc hết thời gian chờ; 3 camera qua `BatchedIngestor` cho ra các batch nhiều khung trong CSV |

## 10. Chạy lại video 2 giờ bằng model mới (15/12/2026)

Video camera chiều 26/08/2026 (YouTube, 1080p, 120 phút) được cắt mỗi 15 giây một khung (481 khung, xem docstring của `scripts/count_video_frames.py`), rồi đếm bằng OpenVINO INT8:

```bash
python scripts/count_video_frames.py frames/ --start 15:43:49 --out runs/video_2h/counts_15s.csv
```

481 khung xong trong 84 giây trên CPU 2 nhân. Kết quả nằm trong `runs/video_2h/counts_15s.csv`.

| Khung giờ | Ô tô | Xe máy | Tổng | Tỉ lệ xe máy |
|---|---|---|---|---|
| 15:43–16:13 | 20,5 | 38,4 | 58,9 | 65% |
| 16:13–16:43 | 27,9 | 46,8 | 74,6 | 63% |
| 16:43–17:13 | 30,6 | 65,2 | 95,8 | 68% |
| 17:13–17:43 | 25,5 | 62,6 | 88,1 | 71% |

Đơn vị là số xe trong vùng đếm, trung bình mỗi khung hình. Khung 5 phút đông nhất là 17:08–17:13 với 106,4 xe.

**Hạn chế:** model train lại không còn tách được xe buýt và xe tải. Dữ liệu train chỉ có 2 xe buýt và 10 xe tải, nên model gộp chúng vào ô tô. Model gốc VisDrone (`models/yolo26s_visdrone.pt`) vẫn nhận ra khoảng 1,5 xe buýt/xe tải mỗi khung trên cùng video.

## 11. Monitoring: Prometheus, Grafana và phát hiện drift

```bash
docker compose -f docker-compose.accelerated.yml up --build
# Grafana:    http://localhost:3000  (mở thẳng dashboard, xem không cần đăng nhập; admin / caurong để sửa)
# Prometheus: http://localhost:9090  (tab Alerts)
```

![Dashboard Grafana khi camera 8 bị làm tối](docs/images/grafana_dashboard.png)

### 11.1. Số liệu thu thập

Hai service tự xuất metrics, Prometheus lấy mỗi 5 giây qua mạng nội bộ `backend`. Cổng metrics không mở ra ngoài; chỉ Prometheus (9090) và Grafana (3000) mở trên `localhost`.

| Service (cổng) | Metric chính | Dùng để |
|---|---|---|
| inference (9101) | `caurong_inference_requests_total{method,code}`, `caurong_inference_request_seconds`, `caurong_inference_batch_frames`, `caurong_inference_frames_total{result}`, `caurong_detection_confidence{vehicle_class}`, `caurong_model_info{engine}` | Lỗi theo mã gRPC, độ trễ phía server, cỡ batch, khung hỏng, độ tin cậy của model, engine đang chạy |
| ingestion (9102) | `caurong_vehicles_in_zone{camera,vehicle_class}`, `caurong_camera_last_frame_timestamp_seconds`, `caurong_frames_{sampled,analysed,dropped,failed}_total`, `caurong_camera_reconnects_total`, `caurong_queue_wait_seconds`, `caurong_batch_round_trip_seconds`, `caurong_image_feature`, `caurong_image_drift_zscore` | Mật độ giao thông, camera sống/chết, khung bị bỏ, độ trễ đầu-cuối, drift hình ảnh |

### 11.2. Phát hiện drift

Model chỉ được kiểm chứng trên khung hình ban ngày của một buổi chiều. Khi hình ảnh đổi khác (trời tối, mưa, chói, ống kính bẩn hoặc lệch góc), số đếm sai trước khi có ai nhận ra. Hệ thống theo dõi hai loại drift:

- **Drift dữ liệu (hình ảnh):** với mỗi khung được lấy mẫu, ingestion tính độ sáng, độ tương phản, độ nét (phương sai Laplacian) và mức nhiễu (phương pháp Immerkær), rồi so với 44 khung tham chiếu (`monitoring/drift_reference.json`: 9 khung đếm tay và 35 khung của video giả lập). Kết quả là z-score, tức số độ lệch chuẩn so với tham chiếu. Độ nét và mức nhiễu được đo trên vùng đếm ở đúng độ phân giải model nhìn thấy, và so theo thang log. Trung bình 2 phút vượt ±3 trong 1 phút thì bật cảnh báo `ImageDrift`. Phần đánh giá độ bền (mục 12) cho thấy mọi điều kiện ảnh làm số xe máy sai hơn 10% đều vượt ngưỡng này.
- **Drift model:** server ghi độ tin cậy của mọi xe được đếm. Trên khung tham chiếu, độ tin cậy trung bình là 0,81 với ô tô và 0,56 với xe máy. Giảm hơn 0,10 trong 10 phút thì bật cảnh báo `ConfidenceDrop`.

Khi model được train lại với điều kiện mới (ví dụ ban đêm), chạy lại `python scripts/build_drift_reference.py` để các điều kiện đó không còn bị coi là drift.

**Demo drift:** cho camera 8 tối dần sau 90 giây, giống lúc chạng vạng:

```bash
DARK_CAMERAS=8 DARK_AFTER_S=90 SAMPLE_INTERVAL_S=5 docker compose -f docker-compose.accelerated.yml up
```

Chạy thử trên máy ở mục 9.1: độ sáng camera 8 giảm từ khoảng 127 xuống 38 (z ≈ −15 đến −21), và khoảng 3 phút sau khi bắt đầu tối, `ImageDrift` bật cho camera 8 với hai đặc trưng độ sáng và độ tương phản. Bảy camera còn lại giữ |z| dưới 3.

### 11.3. Cảnh báo (`monitoring/prometheus/alerts.yml`)

| Cảnh báo | Điều kiện | Ý nghĩa |
|---|---|---|
| `InferenceDown`, `IngestionDown` | Không lấy được `/metrics` trong 1 phút | Service dừng, không có số đếm |
| `CameraStale` | Camera không có khung mới quá 60 giây | Luồng camera rớt hoặc treo |
| `SlowBatches` | p95 thời gian một batch > 10 giây trong 5 phút | Server sắp không theo kịp nhịp 15 giây |
| `FramesDropped`, `FramesFailed` | Có khung bị bỏ (hàng đợi đầy) hoặc mất do gọi lỗi trong 5 phút | Quá tải hoặc lỗi mạng |
| `ImageDrift` | \|z\| trung bình 2 phút > 3 | Hình ảnh khác xa dữ liệu model đã được kiểm chứng |
| `ConfidenceDrop` | Độ tin cậy trung bình 10 phút giảm hơn 0,10 | Model kém chắc chắn hơn: drift model |

Khi chạy thử với nhịp 5 giây trên máy 2 nhân (8 luồng camera, Prometheus, Grafana và trình duyệt chụp màn hình dùng chung CPU), hàng đợi có lúc đầy và `FramesDropped` bật đúng. Với nhịp mặc định 15 giây thì không có khung nào bị bỏ.

### 11.4. Kiểm thử

`tests/test_monitoring.py` (10 test) kiểm tra:

- **Đặc trưng ảnh:** đổi đúng chiều khi khung tối hoặc mờ; khung ban ngày thật nằm trong ±3 độ lệch chuẩn, còn khung bị làm tối thì vượt.
- **Metrics:** gọi lỗi được đếm theo mã gRPC; chỉ xe trong vùng đếm mới đi vào thống kê độ tin cậy; khung mất được tính đúng camera.
- **Cấu hình:** mọi metric mà cảnh báo và dashboard dùng đều thật sự được code xuất ra, nên đổi tên metric mà quên sửa dashboard sẽ làm test lỗi.

**Lưu ý:** video giả lập `simulator/media/sample_caurong.mp4` đã được dựng lại ngày 15/12. Bản cũ ghép 35 khung có kích thước khác nhau, nên khoảng 80 giây cuối chỉ lặp lại một khung, và phần lớn camera giả lập cho cùng một kết quả. Bản mới đủ 35 khung khác nhau, mỗi khung 4 giây.

## 12. Responsible AI

Báo cáo đầy đủ ở [docs/RESPONSIBLE_AI.md](docs/RESPONSIBLE_AI.md), tóm tắt model ở [MODEL_CARD.md](MODEL_CARD.md). Tạo lại mọi con số và hình bằng:

```bash
python scripts/responsible_ai_report.py
```

| Câu hỏi | Kết quả chính |
|---|---|
| Có đếm đều tay với mọi nhóm không? | Không hoàn toàn. Xe máy phía xa camera được tìm thấy 79%, phía gần 92%. Ô tô dài dưới 10 px chỉ được tìm thấy 31%. Xe tải và xe buýt bị gộp vào ô tô. Khung thưa đếm dư xe máy 29%, khung đông đếm thiếu 18%, nên chênh lệch giờ cao điểm bị thu hẹp. |
| Có chịu được khi điều kiện ảnh đổi không? | Ánh sáng và sương mù ảnh hưởng vừa phải. Mờ 5 px hoặc nhiễu nhẹ làm mất 40–50% xe máy. Đánh giá này đã phát hiện bộ giám sát drift ban đầu không báo được mờ và nhiễu; đã sửa, và giờ mọi điều kiện làm sai hơn 10% đều bật `ImageDrift`. |
| Model nhìn vào đâu? | EigenCAM lớp P3: xe riêng lẻ sáng rõ, còn cụm xe máy dày đặc chờ đèn gần như tối, khớp với chỗ model đếm thiếu. |
| Quyền riêng tư? | Không lưu ảnh, không gán ID, không theo dõi phương tiện; biển số và mặt người không đọc được ở độ phân giải này. Có test chặn việc service ghi ảnh ra đĩa. |

## 13. Pipeline ML và quản lý model bằng MLflow

Mọi lần train hoặc nhập model đi qua cùng một pipeline, được ghi vào MLflow, và chỉ được dùng thật khi qua cổng kiểm định. Chi tiết và lịch sử đầy đủ ở [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

```bash
docker compose -f docker-compose.mlflow.yml up -d     # MLflow UI: http://localhost:5000
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m pipeline.data_checks                        # chỉ kiểm tra dữ liệu (CI cũng chạy bước này)
python -m pipeline.run --register --promote           # train theo params.yaml, đánh giá, đăng ký, thăng cấp nếu qua cổng
python -m pipeline.run --set train.seed=2 --register  # đổi tham số không cần sửa file
python -m pipeline.report                             # cập nhật bảng trong docs/EXPERIMENTS.md
```

| Bước | Nội dung |
|---|---|
| Kiểm tra dữ liệu | Ảnh và nhãn khớp nhau, định dạng YOLO, lớp hợp lệ, box nằm trong ảnh, không trùng ảnh giữa train/val, đếm tay hợp lệ; cảnh báo lớp quá ít mẫu. Dấu vân tay dữ liệu được ghi vào run. |
| Train | Ultralytics với tham số trong `params.yaml`; `--weights` để nhập một checkpoint có sẵn thay vì train. |
| Đánh giá | Sai lệch đếm, MAE và r so với 9 khung đếm tay; recall theo lớp và theo phía đường; độ bền khi tối, mờ, nhiễu. |
| INT8 | Export OpenVINO INT8 và đo lại trên cùng 9 khung. |
| Đóng gói | Model pyfunc `VehicleCounter` (ảnh JPEG vào, số xe theo lớp ra) kèm code inference và ngưỡng. |
| Cổng kiểm định | Ngưỡng trong `params.yaml`: sai lệch ≤ 15 %, r xe máy ≥ 0,85, recall xe máy phía xa ≥ 75 %, INT8 lệch ≤ 5 điểm, MAE không tệ hơn champion quá 1 xe/khung. |
| Registry | Mỗi run thành một version của `caurong-vehicle-counter`; version qua cổng nhận alias `@champion`. |

Kết quả hiện tại: 6 version, chỉ v4 (`retrain-60ep`, model đang dùng) qua cổng. Train lại cùng cấu hình với seed 1 và seed 2 đều bị chặn (r xe máy 0,78 và 0,84; MAE 15,6 và 13,1 so với 10,7): với 24 ảnh train, dao động do ngẫu nhiên lớn, nên cổng kiểm định giữ cho model đang chạy không bị thay bằng một bản tệ hơn. Bước cải thiện có giá trị nhất là thêm dữ liệu gán nhãn.

![Registry MLflow](docs/images/mlflow_registry.png)

## 14. Live demo trên GitHub Codespaces

Cả hệ thống chạy được trên cloud, miễn phí với tài khoản GitHub cá nhân: trên trang repo chọn **Code → Codespaces → Create codespace on main**. Codespace tự chạy `demo/start.sh`:

- 8 camera phát lại **5 phút video thật** của camera Tây Cầu Rồng theo tốc độ thực qua RTSP, mỗi camera lệch nhau 37 giây;
- ingestion, inference OpenVINO INT8, Prometheus, Grafana như mục 9 và 11;
- MLflow với toàn bộ lịch sử thí nghiệm và registry (6 version, v4 `@champion`), khôi phục từ `demo/mlflow-demo-data.tgz` (không kèm file trọng số; hệ thống chạy model trong `models/accelerated/`).

| Cổng | Nội dung |
|---|---|
| 8080 | Trang xem trực tiếp: luồng camera đang phát, khung vừa phân tích với box và vùng đếm, số xe, drift của từng camera |
| 3000 | Grafana |
| 5000 | MLflow |
| 9090 | Prometheus |

Giả lập sự cố camera trong lúc demo: `bash demo/incident.sh` (camera 8 tối dần sau 20 giây; trang xem trực tiếp báo ở lần phân tích kế tiếp, cảnh báo `ImageDrift` của Grafana bật sau khoảng 2–3 phút); trở lại bình thường: `bash demo/reset.sh`. Trên máy riêng có Docker: `bash demo/start.sh`. Kịch bản đầy đủ: [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

Trang xem trực tiếp chỉ giữ khung hình trong bộ nhớ (mỗi camera một khung, thay ở mỗi lần phân tích), không ghi ra đĩa.

![Trang xem trực tiếp](docs/images/live_viewer.png)
