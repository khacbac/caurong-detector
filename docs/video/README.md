# Demo video

`Lab1_Lab2_demo_HoKhacBac.mp4`: demo Lab 1 + Lab 2, 3 phút 20 giây, 1080p, chú thích tiếng Anh, không có tiếng.

Quay ngày 20/12/2026 trên máy Intel Xeon 2,1 GHz, 2 vCPU, 7,8 GB RAM, không GPU. Mọi cảnh là lệnh chạy thật; các đoạn chờ lâu được tua nhanh 2–4 lần và có ghi trên màn hình.

| Phần | Nội dung |
|---|---|
| Lab 1 | `docker compose up`, log ingestion, gRPC HealthCheck và Detect, ảnh kết quả, input lỗi trả `INVALID_ARGUMENT`, CSV số đếm, 16 test gRPC |
| Lab 2 | Dung lượng các bản xuất, 8 camera, server chọn `openvino_int8`, lô `DetectBatch` 8 khung, trang theo dõi 8 camera, benchmark, 13 test |

Benchmark trong video (lô 1: PyTorch 731 ms/khung, OpenVINO INT8 140 ms/khung) đo lại hôm quay nên hơi khác số trong slide (937 và 170 ms), cùng một loại máy.
