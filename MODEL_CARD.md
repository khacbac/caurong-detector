# Model card: YOLO26s đếm xe, camera Tây Cầu Rồng

Theo khung Model Cards (Mitchell và cộng sự, 2019). Phân tích chi tiết ở [docs/RESPONSIBLE_AI.md](docs/RESPONSIBLE_AI.md).

## Thông tin model

| Mục | Nội dung |
|---|---|
| Nhóm phát triển | Nhóm ABNQ, môn DDM501.22 (Hồ Khắc Bắc, Đặng Thành Nhân, Lê Trọng Quang, Nguyễn Việt Anh) |
| Phiên bản | `models/best.pt`, train lại ngày 14/12/2026; bản chạy thật là OpenVINO INT8 (`models/accelerated/openvino_int8/`, 9,9 MB) |
| Kiến trúc | YOLO26s (9,5 triệu tham số), khởi tạo từ model train trên VisDrone, giữ đầu ra 10 lớp VisDrone; detector ánh xạ về 4 lớp: ô tô (gồm xe van), xe máy, xe buýt, xe tải |
| Train | 60 epoch, ảnh 640, batch 8, đóng băng 10 lớp đầu, AdamW lr 0,002; mất 20,7 phút trên CPU 2 nhân (`train_yolo26.py`) |
| Cách chạy | Khung → resize 1290×725 → 4 ô 240×250 quanh vùng đếm, phóng to 2× → model → gộp trùng giữa các ô (NMS 0,5) → đếm xe có tâm trong vùng đếm |
| Ngưỡng tin cậy | ô tô 0,45; xe máy, xe buýt, xe tải 0,25 |
| Giấy phép, mục đích | Dự án nghiên cứu trong môn học, phi thương mại |

## Mục đích sử dụng

- **Dùng cho:** đo xu hướng mật độ giao thông theo thời gian tại nút giao Tây Cầu Rồng (Đà Nẵng), góc quay từ trên cao, ban ngày.
- **Không dùng cho:** xử phạt, nhận dạng hoặc theo dõi phương tiện, số đếm tuyệt đối cho quyết định pháp lý hay tài chính, số liệu xe buýt và xe tải, camera khác, ban đêm, trời mưa khi chưa kiểm định lại.

## Dữ liệu

| Mục | Nội dung |
|---|---|
| Train / val | 30 ô ảnh 480×500 cắt từ 15 khung camera chiều 26/08/2026 (24 train, 6 val), nhãn do AI gán trước và người sửa trên CVAT: 317 ô tô, 474 xe máy, 2 xe buýt, 10 xe tải |
| Đánh giá số đếm | 9 khung đếm tay (15:47–17:56 cùng ngày): 223 ô tô, 427 xe máy trong vùng đếm |
| Tham chiếu drift | 44 khung (9 khung đếm tay và 35 khung của video giả lập) |

## Kết quả

**Số đếm trên 9 khung đếm tay (OpenVINO INT8):**

| Lớp | Sai lệch tổng | Sai lệch trung bình mỗi khung | Tương quan r |
|---|---|---|---|
| Ô tô | +8% | 2,4 xe | 0,98 |
| Xe máy | −6% | 11,4 xe | 0,89 |

**Box trên 30 ô ảnh, chỉ tính trong vùng đếm, IoU ≥ 0,5:**

| Lớp | Tỉ lệ tìm thấy (val) | Độ chính xác |
|---|---|---|
| Ô tô | 85% (84%) | 92% |
| Xe máy | 85% (80%) | 74% (một phần do nhãn bỏ sót) |
| Xe tải, xe buýt | 0% | — |

**Hiệu năng:** 0,17 giây mỗi khung trên CPU 2 nhân (OpenVINO INT8), đủ cho 8 camera với nhịp 15 giây.

## Phân tích theo nhóm (docs/RESPONSIBLE_AI.md, mục 2)

- **Xe máy phía xa camera:** tìm thấy 79%, so với 92% ở phía gần.
- **Ô tô dài dưới 10 px:** tìm thấy 31%.
- **Theo mật độ:** khung thưa đếm dư xe máy 29%, khung đông đếm thiếu 18%. Chênh lệch giữa giờ vắng và giờ cao điểm vì vậy bị thu hẹp.
- **Theo điều kiện ảnh:** mờ hoặc nhiễu nhẹ làm mất 40–50% xe máy. Mọi điều kiện làm sai hơn 10% đều bật cảnh báo ImageDrift (|z| > 3).

## Cân nhắc đạo đức

- Ở độ phân giải này không đọc được biển số và không thấy mặt người.
- Hệ thống không lưu ảnh, không gán ID và không theo dõi phương tiện. Có test bảo đảm service không ghi ảnh ra đĩa.
- Sai số dồn vào người đi xe máy trong hàng chờ đông ở phía xa. Đây là nhóm chịu ùn tắc nhiều nhất, nên không dùng số đếm này một mình để chia thời gian đèn.

## Hạn chế và khuyến nghị

- Dữ liệu đánh giá chỉ có một buổi chiều nắng. Ngưỡng 0,45 cho ô tô được chọn trên chính 9 khung dùng để đánh giá.
- Model mất lớp xe buýt và xe tải sau khi fine-tune.
- Khuyến nghị: gán nhãn thêm xe lớn và cụm xe máy đông ở phía xa; lập tập đếm tay độc lập ở nhiều giờ, thời tiết và ban đêm. Danh sách đầy đủ ở docs/RESPONSIBLE_AI.md, mục 7.
