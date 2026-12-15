# Kịch bản live demo và chuẩn bị hỏi đáp

Dùng cho buổi thuyết trình Final (buổi 10). Demo khoảng 6 phút, kể một câu chuyện: **8 camera đang được đếm xe trực tiếp, một camera gặp sự cố hình ảnh, và hệ thống phát hiện được**. Toàn bộ hệ thống chạy trên **GitHub Codespaces** (miễn phí cho tài khoản cá nhân), máy trong phòng chỉ cần trình duyệt.

## 1. Chuẩn bị

### Trước buổi thuyết trình (một lần)

1. Trên trang repo GitHub: **Code → Codespaces → Create codespace on main**. Codespace tự chạy `demo/start.sh`: khôi phục lịch sử MLflow, build và khởi động 8 camera, ingestion kèm trang xem trực tiếp, inference OpenVINO INT8, Prometheus, Grafana, MLflow. Lần đầu build mất khoảng 10–15 phút; xem tiến độ bằng `tail -f /tmp/demo-start.log` trong terminal của codespace.
2. Khi script in "Demo is running", mở tab **PORTS** trong codespace: cổng 8080 (trang xem trực tiếp), 3000 (Grafana), 5000 (MLflow). Muốn mở trên máy chưa đăng nhập GitHub (máy của phòng, máy thầy): chuột phải vào cổng → **Port Visibility → Public**.
3. Lần đầu mở terminal trong codespace, VS Code hỏi "Do you trust the authors of the files in this folder?": chọn **Trust Folder & Continue** (repo của chính nhóm), nếu không terminal sẽ không chạy được `demo/incident.sh`.
4. Chạy thử toàn bộ kịch bản một lần, rồi **Stop codespace** để tiết kiệm giờ miễn phí (Codespaces → `...` → Stop). Codespace dừng vẫn giữ image đã build.

### Ngày thuyết trình

- 10 phút trước giờ: mở lại codespace (repo → Code → Codespaces → chọn codespace cũ). Lần này không phải build, hệ thống lên trong khoảng 2 phút.
- Chuyển qua lại giữa hai trang: trên Grafana bấm nút **Xem camera trực tiếp** (góc trên, cạnh chọn thời gian); trên trang xem trực tiếp bấm **Mở Grafana ↗**.
- Mở sẵn 4 tab trình duyệt: trang xem trực tiếp, Grafana, MLflow (Models → `caurong-vehicle-counter`), trang Actions của repo.
- Trên codespace 2 nhân, một lô 8 khung mất khoảng 4–8 giây (máy riêng của nhóm khoảng 1,5 giây) vì giải mã 8 luồng video và chạy model dùng chung 2 nhân; vẫn dưới chu kỳ 15 giây, không bỏ khung. Nếu cần nhanh hơn, chọn máy 4 nhân khi tạo codespace (tốn giờ miễn phí gấp đôi).
- Codespace tự dừng sau 30 phút không có thao tác trong cửa sổ codespace; giữ cửa sổ đó mở và thao tác nhẹ trước khi demo.

### Chạy trên máy riêng (không dùng Codespaces)

Cần Docker Desktop. Trong thư mục repo: `bash demo/start.sh` (Git Bash hoặc WSL trên Windows). Các bước còn lại giống hệt.

## 2. Diễn biến

| Thời điểm | Làm gì | Nói gì |
|---|---|---|
| 0:00 | Trang xem trực tiếp (cổng 8080), chọn cam1 | "Đây là 8 camera của nút giao Tây Cầu Rồng đang phát. Bên trái là luồng camera đang chạy; bên phải là khung hình hệ thống vừa phân tích: khung xanh là ô tô, đỏ là xe máy, viền vàng là vùng đếm. Cứ 15 giây hệ thống lấy một khung từ mỗi camera, gom 8 khung thành một lô gửi cho model OpenVINO INT8 trên CPU." |
| 1:00 | Terminal codespace: `bash demo/incident.sh` | "Giờ nhóm giả lập một sự cố: camera 8 tối dần, như ống kính bẩn hay trời chuyển tối." |
| 1:15 | Grafana (cổng 3000), hàng "Tổng quan" và "Mật độ giao thông" | "Số xe theo từng camera và loại xe, độ trễ mỗi lô, bản model đang chạy. Đây là phần giám sát cho người vận hành." |
| 2:00 | MLflow (cổng 5000): registry, v4 và v6, tag `gate` | "Toàn bộ lịch sử model. v4 mang nhãn champion, là model đang chạy. v6 train lại cùng cấu hình chỉ khác seed: tổng đúng nhưng sai theo từng khung, nên bị cổng kiểm định chặn; lý do ghi ngay trong tag." |
| 3:00 | Quay lại trang xem trực tiếp, chọn cam8 | "Camera 8 đã tối. Hệ thống đo độ sáng, tương phản, độ nét, độ nhiễu của mỗi khung và so với dữ liệu model đã được kiểm định: lệch gần 15 độ lệch chuẩn, ngưỡng là 3. Trang báo ngay số đếm của camera này không còn tin được, trong khi 7 camera khác vẫn bình thường." |
| 3:45 | Grafana, hàng "Drift dữ liệu và model" và bảng "Cảnh báo" | "Cảnh báo ImageDrift trong Prometheus đã bật cho cam8, theo độ sáng và độ tương phản. Không cần ai đếm tay vẫn biết camera có vấn đề." |
| 4:30 | GitHub Actions: lần chạy xanh gần nhất | "Mỗi lần push chạy lint, kiểm tra dữ liệu, toàn bộ test với coverage trên 90%, và build 4 image Docker." |
| 5:30 | Terminal: `bash demo/reset.sh`; quay lại slide | |

Cảnh báo `ImageDrift` của Prometheus cần drift trung bình 2 phút vượt 3 và giữ trong 1 phút, nên bật khoảng 2–3 phút sau `incident.sh`. Trang xem trực tiếp báo ngay ở lần phân tích kế tiếp (tối đa 15 giây sau khi camera tối). Nếu đến 3:45 Grafana chưa bật cảnh báo, nói tiếp phần GitHub Actions rồi quay lại.

## 3. Phương án dự phòng

| Sự cố | Làm gì |
|---|---|
| Codespace không mở được hoặc hết giờ miễn phí | Chạy `bash demo/start.sh` trên một máy có Docker; nếu không có, dùng ảnh chụp trong slide và kể đúng câu chuyện trên. |
| Mạng trong phòng chậm, video live giật | Video live chỉ để minh hoạ; khung vừa phân tích và số đếm vẫn cập nhật mỗi 15 giây. |
| Cảnh báo Grafana chưa bật | Chỉ vào biểu đồ drift của cam8 và cảnh báo trên trang xem trực tiếp; giải thích điều kiện `for: 1m`. |
| MLflow không mở | Mở `docs/EXPERIMENTS.md` trên GitHub: bảng giống hệt, sinh từ MLflow. |

**Về luồng camera:** đây là video thật của camera Tây Cầu Rồng (5 phút lúc khoảng 17:13 ngày 26/08/2026) được phát lại theo đúng tốc độ thực qua RTSP, như một camera IP. Camera công khai 0511.vn hiện không cung cấp luồng; đổi sang camera thật chỉ cần thay địa chỉ RTSP. Nói rõ điều này khi demo.

## 4. Câu hỏi có thể gặp

**Vì sao không dùng YOLO26-Nano như đề Lab 1?** Xe máy chỉ rộng 6–10 px. Bản Small với OpenVINO INT8 vẫn chỉ mất 0,17 s mỗi khung, dư nhiều so với chu kỳ 15 s, nên tốc độ không phải lý do để dùng Nano. Nhóm chưa train Nano trên dữ liệu này để so độ chính xác; pipeline cho phép làm ngay bằng `--set train.base_model=...`.

**Chỉ 24 ảnh train và 9 khung đánh giá, kết quả có tin được không?** Đây là giới hạn lớn nhất, và nhóm đã đo nó: hai lần train lại với seed khác cho kết quả rất khác. Vì vậy hệ thống có cổng kiểm định và registry để không thay model đang chạy bằng một bản tệ hơn, và bước tiếp theo nhóm đề xuất là gán thêm nhãn.

**Vì sao chọn sai lệch số đếm thay vì mAP?** Người dùng cần số xe, không cần từng box. mAP vẫn được ghi trong MLflow, nhưng một model mAP cao hơn vẫn có thể đếm sai hơn vì ngưỡng tin cậy và vùng đếm.

**Khi chạy thật không có nhãn, làm sao biết model còn đúng?** Giám sát gián tiếp: drift của bốn đặc trưng ảnh so với 44 khung tham chiếu, và độ tin cậy trung bình của model. Đánh giá độ bền cho thấy mọi điều kiện làm sai số đếm hơn 10% đều đẩy drift vượt ngưỡng. Giới hạn: không bắt được trường hợp ảnh bình thường mà phân bố xe thay đổi; cần đếm tay định kỳ một ít khung.

**Vì sao model gộp xe buýt, xe tải vào ô tô?** Dữ liệu chỉ có 2 xe buýt và 10 xe tải. Model VisDrone gốc nhận được 89% xe tải, nhưng fine-tune làm mất lớp này. Model card ghi rõ không dùng số xe buýt, xe tải.

**Vì sao không tracking để đếm lưu lượng?** Tracking cần xử lý khoảng 25 khung/giây mỗi camera, gấp hơn 300 lần lấy mẫu 15 giây, không khả thi trên CPU 2 nhân. Bài toán của người dùng là mật độ theo thời gian, và không tracking cũng tốt hơn cho quyền riêng tư.

**Batch không làm nhanh hơn trên CPU thì gom batch để làm gì?** Giảm 8 lần số lời gọi gRPC, và trên GPU batch sẽ tăng thông lượng rõ. Trên CPU này mỗi khung đã là batch 4 ô, dùng hết 2 nhân.

**Model đếm thiếu khi đông thì biểu đồ giờ cao điểm có sai không?** Hình dạng đường mật độ vẫn đúng (đỉnh 17:00–17:15), nhưng độ cao của đỉnh bị thấp hơn thực tế khoảng 18% với xe máy. Nhóm công bố số này là ước lượng xu hướng.

**Camera thật thì sao?** Kiến trúc giữ nguyên giao thức RTSP; thay camera phát lại bằng địa chỉ camera thật là đủ (`CAMERA_URLS`). Camera công khai 0511.vn hiện không cung cấp luồng, nên nhóm phát lại video thật của chính camera này. Một camera khác góc quay thì phải cấu hình lại vùng đếm và gán nhãn thêm, vì model được tinh chỉnh cho góc nhìn này.

**Mỗi thành viên làm phần nào?** Chuẩn bị câu trả lời riêng cho từng người trước buổi thuyết trình.
