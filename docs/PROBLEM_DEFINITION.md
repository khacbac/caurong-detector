# Định nghĩa bài toán và yêu cầu

Dự án đếm xe tại nút giao Tây Cầu Rồng (Đà Nẵng) từ camera giao thông công khai. Tài liệu này trả lời: giải quyết vấn đề gì, cho ai, đo thành công bằng gì, trong ràng buộc nào, và vì sao cần đến machine learning. Thiết kế hệ thống ở [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md).

## 1. Vấn đề

Đà Nẵng có nhiều camera giao thông phát hình công khai (cổng 0511.vn), nhưng hình ảnh chỉ để xem trực tiếp: không ai biết lúc nào nút giao đông nhất, mật độ tăng bao nhiêu vào giờ tan tầm, hay xe máy chiếm bao nhiêu phần. Muốn có những con số đó hiện nay phải cử người đứng đếm hoặc ngồi xem lại video, việc tốn công nên chỉ làm được vài buổi khảo sát, không liên tục.

**Phát biểu bài toán:** từ luồng video của camera Tây Cầu Rồng, tự động ước lượng số ô tô và xe máy đang có trong vùng nút giao theo từng thời điểm (mỗi 15 giây), đủ chính xác để thấy xu hướng mật độ trong ngày, chạy liên tục trên máy CPU thông thường, và báo động khi số liệu không còn tin được.

Bài toán là **đếm mật độ tức thời** (bao nhiêu xe đang có trong vùng ở một thời điểm), không phải đếm lưu lượng (bao nhiêu xe đi qua) và không theo dõi từng xe.

## 2. Người dùng và mục đích sử dụng

| Người dùng | Cần gì | Dùng kết quả để |
|---|---|---|
| Người phân tích giao thông, nghiên cứu đô thị | Chuỗi số đếm theo thời gian, theo loại xe | Xác định giờ cao điểm, so sánh các ngày, đánh giá thay đổi tổ chức giao thông |
| Người vận hành trung tâm điều khiển | Bảng theo dõi trực tiếp nhiều camera, cảnh báo | Theo dõi tình hình, phát hiện camera hỏng hoặc hình xấu |
| Nhóm phát triển (nhóm ABNQ) | Pipeline train, đánh giá, đăng ký model | Cải tiến model mà không làm hỏng hệ thống đang chạy |

**Không dùng cho:** xử phạt, nhận dạng biển số hay khuôn mặt, theo dõi từng phương tiện, số đếm tuyệt đối cho quyết định pháp lý hoặc tài chính (xem [MODEL_CARD.md](../MODEL_CARD.md)).

Dự án mang tính nghiên cứu trong môn học, không thương mại.

## 3. Mục tiêu theo ba tầng

Theo khung "model metrics ≠ business success": mục tiêu tổ chức đặt ra yêu cầu cho hệ thống, và mục tiêu hệ thống mới đặt ra yêu cầu cho model.

| Tầng | Mục tiêu | Thước đo | Mục tiêu đặt ra | Hiện tại |
|---|---|---|---|---|
| Tổ chức | Có số liệu mật độ liên tục thay cho đếm tay theo đợt | Số giờ video được đếm tự động; chi phí phần cứng | Đếm được cả buổi chiều không cần người; chạy trên CPU, không cần GPU | Video 2 giờ (481 khung) đếm xong trong 84 s trên CPU 2 nhân |
| Tổ chức | Nhận ra được giờ cao điểm | Đường mật độ theo giờ khớp với đếm tay về hình dạng | Xác định đúng khung giờ đông nhất | Đỉnh 17:08–17:13; mật độ cuối buổi gấp khoảng 1,5 lần đầu buổi (mục 10 README) |
| Hệ thống | Cập nhật số đếm gần thời gian thực cho nhiều camera | Độ trễ từ khung hình đến số đếm; số camera một máy chịu được | ≤ 15 s mỗi lần cập nhật; 8 camera trên một máy 2 nhân | Batch 8 khung 1,7–1,9 s; 8 camera ở chu kỳ 15 s chạy ổn |
| Hệ thống | Không đưa ra số sai mà không ai biết | Cảnh báo khi hình hỏng, camera mất, model chậm | Mọi điều kiện ảnh làm sai số đếm > 10% đều bật cảnh báo | Đạt trên 12 điều kiện thử (mục 11 README) |
| Hệ thống | Không làm hỏng bản đang chạy khi cập nhật model | Model mới phải qua cổng kiểm định | 100% model lên `@champion` đều qua cổng | 6 version, chỉ 1 qua cổng (docs/EXPERIMENTS.md) |
| Model | Đếm đúng tổng | Sai lệch tổng so với đếm tay (9 khung) | ≤ 15% cho ô tô và xe máy | Ô tô +8%, xe máy −7% |
| Model | Đếm đúng theo từng khung, để thấy được biến động | Tương quan r, MAE mỗi khung | r xe máy ≥ 0,85 | r 0,92, MAE 10,7 xe (khung trung bình 47 xe máy) |
| Model | Không bỏ sót một phần đường | Recall xe máy phía xa camera | ≥ 75% | 79% (phía gần 92%) |
| Model | Chạy nhanh trên CPU mà không mất chính xác | Thời gian mỗi khung; độ lệch INT8 so với gốc | ≤ 0,5 s mỗi khung; lệch ≤ 5 điểm % | 0,17 s (OpenVINO INT8); ô tô lệch 1,4 điểm %, xe máy 0,7 điểm % |

Các ngưỡng tầng model được viết thành luật của cổng kiểm định trong `params.yaml`.

**Vì sao chọn sai lệch đếm làm thước đo chính, không phải mAP:** người dùng cần con số "có bao nhiêu xe", không cần từng box đúng. mAP trên 6 ô val (0,81) vẫn được theo dõi, nhưng một model mAP cao hơn vẫn có thể đếm sai hơn vì ngưỡng tin cậy và vùng đếm. Bài học từ lần train lại với seed 2: tổng số chỉ lệch −7% nhưng r chỉ 0,84, vì đếm thừa ở khung vắng bù cho đếm thiếu ở khung đông. Vì vậy cần đo cả theo từng khung.

## 4. Baseline và vì sao cần machine learning

| Phương án | Đánh giá |
|---|---|
| Đếm tay | Chính xác nhất, là chuẩn để đánh giá (9 khung, 650 xe). Không làm liên tục được: chỉ là khảo sát theo đợt. |
| Xử lý ảnh cổ điển (trừ nền, đếm vùng chuyển động) | Không tách được xe đang dừng chờ đèn (nút giao có đèn, xe đứng yên lâu là chuyện thường), không phân biệt ô tô với xe máy, các xe máy chen sát nhau dính thành một khối. Nhóm không chọn hướng này. |
| Detector có sẵn, không fine-tune (YOLO26s train trên VisDrone) | Baseline ML đã đo: ô tô −15%, xe máy **−76%**, recall xe máy phía xa 49%. Ảnh drone khác góc nhìn và kích thước xe của camera này. |
| Detector fine-tune trên dữ liệu Đà Nẵng (giải pháp) | Xe máy −7%, ô tô +8%, r 0,92. |

Kết luận: cần ML vì phải nhận dạng loại xe và đếm cả xe đứng yên; và cần fine-tune vì model có sẵn đếm thiếu ba phần tư số xe máy.

## 5. Yêu cầu chức năng

| Mã | Yêu cầu | Hiện thực |
|---|---|---|
| FR1 | Nhận luồng RTSP của camera, lấy mẫu một khung mỗi N giây (mặc định 15 s) | `stream_ingestion/ingest.py`, `ingest_batched.py` |
| FR2 | Phát hiện ô tô, xe máy, xe buýt, xe tải; trả box, lớp, độ tin cậy | gRPC `Detect`, `DetectBatch`, `StreamDetect` |
| FR3 | Đếm xe có tâm nằm trong vùng nút giao (đa giác ROI) | `roi_counts` trong `DetectResponse` |
| FR4 | Ghi số đếm theo thời gian, theo camera | CSV và metric Prometheus `caurong_vehicles_in_zone` |
| FR5 | Phục vụ nhiều camera trên một server inference | 8 camera, gom batch phía client |
| FR6 | Dashboard và cảnh báo | Grafana, 8 luật cảnh báo Prometheus |
| FR7 | Train lại, đánh giá và đăng ký model có kiểm soát | `pipeline/` + MLflow, cổng kiểm định, alias `@champion` |
| FR8 | Đếm lại video ghi sẵn (phân tích cả buổi) | `scripts/count_video_frames.py` |

## 6. Yêu cầu phi chức năng

| Mã | Yêu cầu | Mức chấp nhận | Kiểm chứng |
|---|---|---|---|
| NFR1 Độ trễ | Một khung (4 ô) | ≤ 0,5 s trên CPU 2 nhân | 0,17 s OpenVINO INT8 (benchmark Lab 2) |
| NFR2 Thông lượng | 8 camera, chu kỳ 15 s | Không bỏ khung | Chạy Docker Compose 8 camera; metric `caurong_frames_dropped_total` |
| NFR3 Tài nguyên | Không cần GPU; model nhỏ | CPU 2 nhân; model ≤ 20 MB | INT8 9,9 MB |
| NFR4 Độ tin cậy | Tự kết nối lại khi mất luồng; một khung hỏng không làm hỏng cả batch | Backoff 1-2-4-8 s; lỗi riêng từng khung | Test `test_units.py`, `test_benchmark.py` |
| NFR5 Quan sát được | Biết khi model, camera hoặc ảnh có vấn đề | Cảnh báo drift ảnh, độ tin cậy giảm, camera ngừng, batch chậm, service ngừng | Test `test_monitoring.py`, thử làm tối camera 8 |
| NFR6 Tái lập | Mọi model truy được tham số, dữ liệu, commit | Run MLflow ghi `params.yaml`, dấu vân tay dữ liệu, git commit | `docs/EXPERIMENTS.md` |
| NFR7 Chất lượng code | Lint, test, coverage | ruff sạch; coverage ≥ 80% | CI: 79 test, coverage khoảng 90% |
| NFR8 Quyền riêng tư | Không lưu ảnh, không định danh | Service không ghi ảnh ra đĩa; chỉ lưu số đếm | Test chặn ghi ảnh (`test_responsible_ai.py`) |
| NFR9 Công bằng giữa các vùng | Không bỏ sót một phía đường | Recall xe máy phía xa ≥ 75% | Cổng kiểm định |

## 7. Ràng buộc và giả định

- **Phần cứng:** một máy CPU 2 nhân, không GPU. Train cũng trên CPU (20,7 phút cho 60 epoch).
- **Dữ liệu gán nhãn rất ít:** 30 ô ảnh từ 15 khung của một buổi chiều (803 box), chỉ 2 xe buýt và 10 xe tải. Hệ quả: model gộp xe buýt, xe tải vào ô tô; kết quả dao động mạnh giữa các lần train (docs/EXPERIMENTS.md).
- **Nguồn camera không ổn định:** luồng 0511.vn không truy cập được trong thời gian làm dự án, nên hệ thống dùng camera giả lập (ffmpeg + MediaMTX) phát lại khung hình thật. Kiến trúc giữ nguyên RTSP để thay bằng camera thật mà không sửa code.
- **Phạm vi điều kiện:** ban ngày, trời khô, góc camera cố định. Ban đêm và mưa chưa được kiểm định; giám sát drift sẽ báo khi ảnh lệch xa dữ liệu tham chiếu.
- **Góc camera cố định:** vùng đếm và vị trí 4 ô được cấu hình tay; nếu camera bị xoay phải cấu hình lại.

## 8. Lường trước sai sót

Model sẽ đếm sai; thiết kế giới hạn tác hại của sai sót:

| Sai sót | Cách hệ thống xử lý |
|---|---|
| Đếm thiếu ở khung rất đông (−18% khi đông, +29% khi vắng) | Công bố là ước lượng xu hướng, không phải số tuyệt đối; model card ghi rõ |
| Ảnh xấu đi (mờ, nhiễu, tối, camera bị che) | Drift ảnh theo 4 đặc trưng, cảnh báo `ImageDrift`; mọi điều kiện làm sai > 10% đều bị phát hiện |
| Model mới tệ hơn model cũ | Cổng kiểm định chặn; `@champion` không đổi |
| Camera mất kết nối, server chậm | Tự kết nối lại; cảnh báo `CameraStale`, `InferenceDown`, `SlowBatches`, `FramesDropped` |
| Nhầm loại xe (xe tải thành ô tô) | Không công bố số xe buýt, xe tải; ghi trong model card |
