# Kịch bản live demo và chuẩn bị hỏi đáp

Dùng cho buổi thuyết trình Final (buổi 10). Demo khoảng 6 phút, kể một câu chuyện: **một camera gặp sự cố hình ảnh, và hệ thống phát hiện được**. Slide tương ứng: slide 24 trong bộ slide Final.

## 1. Chuẩn bị (trước buổi thuyết trình)

Máy demo cần **Docker Desktop** (Windows hoặc macOS) và bản clone của repo. Repo đã có sẵn model OpenVINO INT8 và video giả lập, không cần GPU.

**Lịch sử MLflow** (6 version model, v4 `@champion`) không nằm trong Git. Bản sao được chia thành `mlflow-data.tgz.part0` đến `part7`, kèm `mlflow-data.sha256` và `restore-mlflow.ps1`. Khôi phục một lần trên máy demo:

```powershell
# PowerShell, trong thư mục chứa các file trên
powershell -ExecutionPolicy Bypass -File .\restore-mlflow.ps1
```

Sau đó, trong thư mục repo:

```powershell
# Build sẵn mọi image (lần đầu mất vài phút, cần mạng; không làm trong lúc demo)
docker compose -f docker-compose.accelerated.yml build

# MLflow: chạy trước, giữ chạy suốt buổi
docker compose -f docker-compose.mlflow.yml up -d     # http://localhost:5000
```

Lệnh trong tài liệu này viết cho PowerShell; trên macOS hoặc Linux, đặt biến môi trường theo kiểu `DARK_CAMERAS=8 docker compose ...`.

- Mở sẵn các tab trình duyệt: Grafana `http://localhost:3000` (dashboard "Cầu Rồng – Giám sát hệ thống đếm xe", xem không cần đăng nhập), MLflow `http://localhost:5000` (trang Models → `caurong-vehicle-counter`), trang Actions của repo GitHub.
- Chạy thử toàn bộ kịch bản một lần, đo thời gian cảnh báo bật trên máy demo.
- Dọn stack cũ trước khi vào phòng: `docker compose -f docker-compose.accelerated.yml down`.
- Nếu máy demo yếu (2 nhân CPU): giữ chu kỳ lấy mẫu mặc định 15 s. Chu kỳ 5 s với 8 camera làm máy quá tải và bật `FramesDropped`.
- Bước 2:15 chạy `python -m pipeline.data_checks` cần Python và `pip install -r requirements.txt`. Nếu máy demo không cài Python, bỏ bước này.

## 2. Diễn biến

| Thời điểm | Làm gì | Nói gì |
|---|---|---|
| 0:00 | Chạy lệnh khởi động (dưới bảng) | "Nhóm khởi động toàn bộ hệ thống: 8 camera giả lập phát lại khung hình thật, ingestion, inference INT8, Prometheus, Grafana. Camera 8 được cài để tối dần sau 60 giây, giống ống kính bị bẩn hoặc trời chuyển tối." |
| 0:30 | Grafana, hàng "Tổng quan" và "Mật độ giao thông" | "8 camera đang gửi khung. Số xe trong vùng đếm theo từng camera và theo loại xe. Engine đang chạy là OpenVINO INT8. Độ trễ một batch 8 khung khoảng 1,5 giây, dưới chu kỳ 15 giây." |
| 1:30 | MLflow: registry, so sánh v4 và v6, tag `gate` | "Đây là toàn bộ lịch sử model. v4 mang alias champion, là model inference đang dùng. v6 train lại cùng cấu hình chỉ khác seed: tổng đúng nhưng sai theo từng khung, nên bị cổng chặn; lý do ghi ngay trong tag." |
| 2:15 | Terminal: `python -m pipeline.data_checks` | "Bước đầu của pipeline: kiểm tra dữ liệu. CI cũng chạy bước này, dữ liệu hỏng làm CI đỏ như code hỏng." |
| 3:00 | Grafana, hàng "Drift dữ liệu và model" và bảng "Cảnh báo" | "Drift hình ảnh của cam8 đã vượt ngưỡng 3, các camera khác vẫn dưới 1. Cảnh báo ImageDrift bật cho cam8, theo độ sáng và độ tương phản. Người vận hành biết số đếm của camera này không còn tin được, trong khi không cần đếm tay." |
| 4:30 | GitHub Actions: lần chạy xanh gần nhất | "Mỗi lần push chạy lint, kiểm tra dữ liệu, 79 test với coverage 90,7%, và build 4 image Docker." |
| 5:30 | Quay lại slide 25 | |

Lệnh khởi động lúc 0:00:

```powershell
$env:DARK_CAMERAS="8"; $env:DARK_AFTER_S="60"; docker compose -f docker-compose.accelerated.yml up -d
```

Cảnh báo `ImageDrift` cần drift trung bình 2 phút vượt 3 và giữ trong 1 phút, nên thường bật sau khoảng 3 phút kể từ khi khởi động. Nếu đến 3:00 chưa bật, nói tiếp phần GitHub Actions rồi quay lại Grafana; biểu đồ drift của cam8 đã tăng rõ từ trước khi cảnh báo bật.

Sau demo: `docker compose -f docker-compose.accelerated.yml down`.

## 3. Phương án dự phòng

| Sự cố | Làm gì |
|---|---|
| Docker không lên, máy chậm | Dùng ảnh chụp dashboard (slide 16) và registry (slide 13), kể đúng câu chuyện trên. |
| Không có mạng | Mọi thứ chạy cục bộ, chỉ phần GitHub Actions cần mạng: bỏ qua, dùng slide 17. |
| Cảnh báo không bật | Chỉ vào biểu đồ drift của cam8; giải thích điều kiện `for: 1m` của cảnh báo. |
| MLflow không mở | Mở `docs/EXPERIMENTS.md` trên GitHub: bảng giống hệt, sinh từ MLflow. |

## 4. Câu hỏi có thể gặp

**Vì sao không dùng YOLO26-Nano như đề Lab 1?** Xe máy chỉ rộng 6–10 px. Bản Small với OpenVINO INT8 vẫn chỉ mất 0,17 s mỗi khung, dư nhiều so với chu kỳ 15 s, nên tốc độ không phải lý do để dùng Nano. Nhóm chưa train Nano trên dữ liệu này để so độ chính xác; pipeline cho phép làm ngay bằng `--set train.base_model=...`.

**Chỉ 24 ảnh train và 9 khung đánh giá, kết quả có tin được không?** Đây là giới hạn lớn nhất, và nhóm đã đo nó: hai lần train lại với seed khác cho kết quả rất khác. Vì vậy hệ thống có cổng kiểm định và registry để không thay model đang chạy bằng một bản tệ hơn, và bước tiếp theo nhóm đề xuất là gán thêm nhãn.

**Vì sao chọn sai lệch số đếm thay vì mAP?** Người dùng cần số xe, không cần từng box. mAP vẫn được ghi trong MLflow, nhưng một model mAP cao hơn vẫn có thể đếm sai hơn vì ngưỡng tin cậy và vùng đếm.

**Khi chạy thật không có nhãn, làm sao biết model còn đúng?** Giám sát gián tiếp: drift của bốn đặc trưng ảnh so với 44 khung tham chiếu, và độ tin cậy trung bình của model. Đánh giá độ bền cho thấy mọi điều kiện làm sai số đếm hơn 10% đều đẩy drift vượt ngưỡng. Giới hạn: không bắt được trường hợp ảnh bình thường mà phân bố xe thay đổi; cần đếm tay định kỳ một ít khung.

**Vì sao model gộp xe buýt, xe tải vào ô tô?** Dữ liệu chỉ có 2 xe buýt và 10 xe tải. Model VisDrone gốc nhận được 89% xe tải, nhưng fine-tune làm mất lớp này. Model card ghi rõ không dùng số xe buýt, xe tải.

**Vì sao không tracking để đếm lưu lượng?** Tracking cần xử lý khoảng 25 khung/giây mỗi camera, gấp hơn 300 lần lấy mẫu 15 giây, không khả thi trên CPU 2 nhân. Bài toán của người dùng là mật độ theo thời gian, và không tracking cũng tốt hơn cho quyền riêng tư.

**Batch không làm nhanh hơn trên CPU thì gom batch để làm gì?** Giảm 8 lần số lời gọi gRPC, và trên GPU batch sẽ tăng thông lượng rõ. Trên CPU này mỗi khung đã là batch 4 ô, dùng hết 2 nhân.

**Model đếm thiếu khi đông thì biểu đồ giờ cao điểm có sai không?** Hình dạng đường mật độ vẫn đúng (đỉnh 17:00–17:15), nhưng độ cao của đỉnh bị thấp hơn thực tế khoảng 18% với xe máy. Nhóm công bố số này là ước lượng xu hướng.

**Camera thật thì sao?** Kiến trúc giữ nguyên giao thức RTSP; thay camera giả lập bằng địa chỉ camera thật là đủ. Luồng 0511.vn không truy cập được trong thời gian làm dự án nên nhóm dùng khung hình thật phát lại.

**Mỗi thành viên làm phần nào?** Chuẩn bị câu trả lời riêng cho từng người trước buổi thuyết trình.
