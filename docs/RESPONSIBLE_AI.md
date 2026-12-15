# Responsible AI: hệ thống đếm xe Tây Cầu Rồng

Tài liệu này đánh giá model đếm xe (YOLO26s fine-tune, chạy OpenVINO INT8) theo bốn câu hỏi:

1. Model có đếm đều tay với mọi nhóm người tham gia giao thông không?
2. Model có chịu được khi điều kiện hình ảnh thay đổi không, và hệ thống giám sát có báo kịp không?
3. Model dựa vào đâu để ra quyết định?
4. Hệ thống có xâm phạm quyền riêng tư không?

Mọi con số và hình trong tài liệu được tạo lại bằng một lệnh:

```bash
python scripts/responsible_ai_report.py     # ghi docs/rai/*.json và docs/rai/*.png
```

Mã nguồn nằm ở `responsible_ai/`: `fairness.py`, `robustness.py`, `explain.py`. Có 12 test trong `tests/test_responsible_ai.py`.

## 1. Tóm tắt

| # | Phát hiện | Bằng chứng | Ai bị ảnh hưởng | Xử lý |
|---|---|---|---|---|
| 1 | Xe tải và xe buýt không được tách lớp | 0/9 xe tải trong vùng đếm được nhận đúng lớp, 3 xe bị nhận là ô tô | Mọi số liệu về xe lớn | Ghi rõ trên dashboard, README, slide; khuyến nghị gán thêm nhãn (mục 7) |
| 2 | Xe máy ở phía xa camera bị sót nhiều hơn | Tìm thấy 79% ở phía xa so với 92% ở phía gần (tập val: 75% so với 85%) | Người đi xe máy trên các nhánh phía xa | Khuyến nghị (mục 7) |
| 3 | Ô tô rất nhỏ thường bị sót hoặc nhận nhầm | Ô tô dài dưới 10 px: tìm thấy 5/16 (31%), 6 xe bị nhận là xe máy | Ô tô ở rìa xa của nút giao | Khuyến nghị (mục 7) |
| 4 | Model làm phẳng chênh lệch mật độ | Khung thưa: đếm dư xe máy 29%; khung đông: đếm thiếu 18% | Phân tích giờ cao điểm bị đánh giá thấp | Ghi chú khi diễn giải kết quả (mục 2.4) |
| 5 | Ảnh mờ và nhiễu làm số xe máy giảm mạnh | Mờ 5 px: −41%; nhiễu sd 10: −46% | Mọi camera khi ống kính bẩn, rung, hoặc trời tối | Bộ giám sát drift đã được sửa để báo các trường hợp này (mục 3) |
| 6 | Không lưu ảnh, không nhận dạng cá nhân | Service chỉ giữ ảnh trong bộ nhớ, CSV chỉ có số đếm; có test chặn | — | Đã đạt; có test giữ nguyên (mục 5) |

## 2. Công bằng giữa các nhóm người tham gia giao thông

Với một hệ thống đếm xe, "công bằng" nghĩa là sai số không dồn vào một nhóm người tham gia giao thông. Nếu số đếm được dùng để chia thời gian đèn hoặc phân bổ làn, nhóm bị đếm thiếu cũng sẽ bị phục vụ thiếu. Bốn nhóm được xét:

- **loại xe:** xe máy, ô tô, xe buýt, xe tải;
- **kích thước trên ảnh:** xe ở xa chỉ dài 6–10 px;
- **phía của nút giao:** hai ô phía trên ứng với phía xa camera;
- **mật độ:** khung thưa so với khung có cụm xe máy dày đặc chờ đèn.

**Cách đo:** ba nhóm đầu được đo trên 30 ô ảnh đã sửa nhãn bằng tay. Chỉ tính các xe có tâm nằm trong vùng đếm, vì xe ngoài vùng không vào số đếm. Một xe được coi là tìm thấy khi có box cùng lớp với IoU ≥ 0,5. Nhóm thứ tư được đo trên 9 khung đếm tay.

**Lưu ý:** 24 trong 30 ô ảnh đã dùng để train, nên số trên toàn bộ 30 ô hơi lạc quan. Số riêng trên 6 ô val đi cùng chiều và được ghi kèm.

### 2.1. Theo loại xe

| Loại xe | Xe trong vùng đếm | Tìm thấy đúng lớp | Nhận nhầm lớp | Độ chính xác của phát hiện |
|---|---|---|---|---|
| Ô tô | 266 | 227 (85%; val 84%) | 9, thành xe máy | 92% (227/246) |
| Xe máy | 429 | 365 (85%; val 80%) | 1, thành ô tô | 74% (365/496) |
| Xe tải | 9 | 0 | 3, thành ô tô | — |
| Xe buýt | 0 trong vùng đếm (2 trong toàn bộ dữ liệu) | — | — | — |

**Xe tải và xe buýt:** dữ liệu train chỉ có 2 xe buýt và 10 xe tải. Khi fine-tune đủ 60 epoch, model "quên" hai lớp này và gộp chúng vào ô tô. Model gốc VisDrone vẫn nhận ra khoảng 1,5 xe buýt hoặc xe tải mỗi khung trên cùng video. Hiện mọi số liệu xe buýt và xe tải đều bằng 0, và số ô tô bao gồm cả xe lớn.

**Độ chính xác 74% của xe máy:** có 131 box xe máy không khớp nhãn nào. Xem trực tiếp 40 trường hợp thì thấy:
- khoảng một nửa là box trùng hoặc lệch trong các cụm xe máy dày đặc;
- khoảng 1/5 là xe máy thật mà người gán nhãn bỏ sót;
- phần còn lại là vật khác: vạch sơn, đèn hậu ô tô, vật trên mặt sông.

Vì vậy con số 74% hơi thấp hơn thực tế. Box trùng trong cụm đông vẫn là lỗi thật, và góp phần làm khung thưa bị đếm dư (mục 2.4).

### 2.2. Theo kích thước và phía nút giao

![Recall theo kích thước xe và phía nút giao](rai/fairness.png)

*Hình 1. Tỉ lệ xe được tìm thấy, kèm khoảng tin cậy 95% (Wilson), trên 30 ô ảnh, chỉ tính trong vùng đếm.*
- *(a) Theo chiều dài xe trên khung 1290×725. Số xe từ nhóm nhỏ đến lớn: ô tô 16, 19, 65, 166; xe máy 50, 203, 148, 28.*
- *(b) Theo phía nút giao: ô tô 180 xe phía xa, 86 phía gần; xe máy 233 phía xa, 196 phía gần.*

- **Ô tô nhỏ hơn 10 px** chỉ được tìm thấy 31% (5/16), và 6 trong 16 xe bị nhận thành xe máy. Từ 14 px trở lên, tỉ lệ tìm thấy là 90–94%. Đây là ô tô ở rìa xa, bị che một phần, hoặc nằm sát mép ô ảnh.
- **Xe máy** giữ được 82–90% ở mọi kích thước. Điều này cho thấy phóng to ô ảnh 2 lần đã có hiệu quả với xe nhỏ.
- **Phía nút giao** tạo ra khác biệt lớn nhất với xe máy: tìm thấy 79% ở phía xa so với 92% ở phía gần. Phía xa là nơi xe máy dồn thành cụm khi chờ đèn. Ô tô không có khác biệt này (85% so với 86%).

### 2.3. Ai bị đếm thiếu?

Gộp lại, nhóm bị phục vụ kém nhất là **người đi xe máy trong các hàng chờ dày đặc ở phía xa camera**. Đây cũng chính là nhóm chịu ùn tắc nhiều nhất. Nếu dùng số đếm để điều chỉnh thời gian đèn, các nhánh này sẽ bị đánh giá thấp mức ùn tắc.

### 2.4. Theo mật độ giao thông

| Nhóm khung (theo đếm tay) | Số khung | Xe máy, đếm tay | Xe máy, model | Sai lệch tổng | Sai lệch trung bình mỗi khung |
|---|---|---|---|---|---|
| Thưa (dưới 40 xe máy) | 4 | 103 | 133 | +29% | 7,5 xe (25%) |
| Đông (từ 40 xe máy) | 5 | 324 | 267 | −18% | 14,6 xe (24%) |
| Cả 9 khung | 9 | 427 | 400 | −6% | — |

Tổng 9 khung chỉ lệch −6% vì hai sai số trái chiều bù trừ nhau. Khi đường vắng, model đếm dư (có box trùng, vật khác bị nhận là xe máy). Khi đường đông, model đếm thiếu (cụm xe máy không được tách ra từng chiếc).

**Hệ quả:** chênh lệch giữa giờ vắng và giờ cao điểm bị thu hẹp. Trên video 2 giờ, mức tăng xe máy từ đầu đến cuối buổi đo được là 1,6 lần. Con số thật nhiều khả năng lớn hơn. Kết quả theo thời gian nên được đọc như xu hướng, không phải biên độ chính xác.

Mẫu chỉ có 9 khung, và ngưỡng 0,45 cho ô tô được chọn trên chính 9 khung này. Các con số ở mục này cần được kiểm tra lại trên một tập đếm tay độc lập.

## 3. Độ bền và giám sát drift

9 khung đếm tay được làm biến dạng theo 12 điều kiện thường gặp ngoài thực tế: tối dần, chói, sương mù, mờ (ống kính bẩn hoặc rung), nhiễu cảm biến, và chạng vạng (tối kèm nhiễu). Mỗi điều kiện được đếm lại và tính z-score drift giống hệt cách bộ giám sát làm.

| Điều kiện | Sai số ô tô | Sai số xe máy | Drift \|z\| | Cảnh báo ImageDrift |
|---|---|---|---|---|
| Khung gốc | +8% | −6% | 1,8 | không |
| Tối hơn −30 / −60 / −90 | +8% / +7% / −6% | −5% / −10% / −27% | 4,8 / 9,1 / 11,8 | có |
| Sáng hơn +30 / +60 | +6% / +4% | −9% / −19% | 4,8 / 9,1 | có |
| Sương mù 30% / 50% | +4% / 0% | −15% / −22% | 6,1 / 10,1 | có |
| Mờ 5 px / 9 px | +5% / −22% | −41% / −77% | 4,3 / 7,8 | có |
| Nhiễu sd 10 / 25 | 0% / −33% | −46% / −92% | 4,6 / 7,2 | có |
| Chạng vạng (−60 kèm nhiễu sd 15) | −20% | −62% | 9,0 | có |

Sai số tính so với đếm tay. Drift |z| là |z| lớn nhất trong bốn đặc trưng, trung bình trên 9 khung.

![Sai số đếm xe máy theo mức drift](rai/robustness.png)

*Hình 2. Mỗi điểm là một điều kiện biến dạng trên 9 khung đếm tay (427 xe máy). Đường đứt là ngưỡng cảnh báo ImageDrift, vùng xám là sai số ±10%.*

**Xe máy luôn là lớp chịu thiệt nhiều nhất.** Mờ nhẹ hoặc nhiễu nhẹ đã làm mất 40–50% xe máy, trong khi ô tô gần như không đổi. Lý do là xe máy nhỏ và gần nhau, nên chi tiết nhỏ bị mất trước tiên.

**Đánh giá này đã phát hiện một điểm mù của chính bộ giám sát.** Phiên bản đầu đo độ nét trên ảnh thu nhỏ 320×180. Ảnh thu nhỏ làm mịn mất độ mờ và nhiễu, nên:
- mờ 5 px (xe máy −41%) chỉ cho |z| = 2,4;
- nhiễu sd 10 (xe máy −46%) chỉ cho |z| = 1,0;

và cảnh báo không bật.

Bản sửa đo độ nét và mức nhiễu trên vùng đếm ở đúng độ phân giải model nhìn thấy (`stream_ingestion/drift.py`):
- nhiễu được ước lượng theo phương pháp Immerkær;
- hai đặc trưng này được so trên thang log, vì mờ và nhiễu thay đổi chúng theo tỉ lệ.

Sau khi sửa:
- **mọi điều kiện làm số xe máy sai hơn 10% đều vượt ngưỡng |z| = 3;**
- 44 khung bình thường không có khung nào vượt (cao nhất 2,97).

Biên an toàn của ngưỡng hẹp (2,97 so với 3). Cảnh báo chỉ bật khi trung bình 2 phút vượt 3, nên một khung lẻ không gây báo động giả. Ngưỡng nên được hiệu chỉnh lại khi có dữ liệu thật ở các giờ khác.

## 4. Giải thích model: model nhìn vào đâu?

Hệ thống dùng **EigenCAM** (Muhammad và Yeasin, 2020). Phương pháp này không cần gradient, nên hợp với detector một giai đoạn. Cách tính:
1. Lấy bản đồ đặc trưng của một lớp.
2. Tìm thành phần chính thứ nhất trên mọi vị trí.
3. Chiếu từng vị trí lên thành phần đó: vị trí càng sáng, lớp càng phản ứng mạnh.

Lớp được giải thích là P3 (lớp 16 của YOLO26s, bước 8 px). Đây là lớp duy nhất đủ mịn để thấy xe máy 6–10 px. Lớp P4 (lớp 19) thô hơn và phản ứng chủ yếu với nền.

![EigenCAM trên hai ô ảnh val](rai/eigencam.png)

*Hình 3. Hai ô ảnh của tập val. Cột trái: phát hiện so với nhãn, chỉ tính trong vùng đếm, ghép ở IoU ≥ 0,3. Cột phải: EigenCAM lớp P3.*

- **Ô tô và xe máy đứng riêng lẻ sáng rõ**, đúng vị trí từng xe. Model dựa vào chính chiếc xe, không dựa vào nền hay vạch kẻ đường. Test `test_eigencam_map_matches_the_tile_and_lights_up_vehicles` kiểm tra rằng bản đồ trên các box nhãn sáng hơn xung quanh ít nhất 1,5 lần.
- **Cụm xe máy dày đặc chờ đèn ở phía xa (giữa ô trên) gần như tối.** Lớp P3 không tách được từng xe trong cụm. Điều này giải thích hai phát hiện ở mục 2: xe máy phía xa bị sót nhiều hơn, và khung đông bị đếm thiếu. Muốn cải thiện thì phải cho model thấy cụm xe rõ hơn (phóng to hơn, thêm nhãn cụm đông); hạ ngưỡng tin cậy không giải quyết được.

## 5. Quyền riêng tư và an toàn dữ liệu

- **Nguồn dữ liệu:** luồng camera giao thông công cộng (0511.vn) quay từ trên cao. Ở độ phân giải này, một xe máy chỉ dài 6–30 px, nên không đọc được biển số và không thấy được mặt người. Dữ liệu trong repo (30 ô ảnh, 9 khung, video giả lập 140 giây) đều ở mức này.
- **Tối thiểu hóa dữ liệu:**
  - hai service chỉ giữ khung hình trong bộ nhớ khi xử lý, không ghi ảnh ra đĩa;
  - file CSV đầu ra chỉ có thời điểm, camera, số đếm theo loại và thời gian xử lý;
  - Prometheus chỉ lưu số liệu tổng hợp.

  Hai test `test_services_never_write_images` và `test_ingestion_output_holds_counts_not_pictures_or_boxes` giữ nguyên các cam kết này khi có người sửa code sau này.
- **Không theo dõi cá nhân:** hệ thống đếm từng khung độc lập, không gán ID, không theo dấu một xe qua các khung và không nhận dạng lại.
- **Mạng:**
  - camera, ingestion và inference chỉ nói chuyện với nhau trong mạng Docker nội bộ, không ra Internet;
  - Prometheus và Grafana chỉ mở trên `localhost`, Grafana cho xem ẩn danh ở quyền chỉ xem;
  - kết nối gRPC chưa mã hóa. Điều này chấp nhận được khi mọi service chạy trên một máy; nếu tách ra nhiều máy thì phải bật TLS.
- **Thời gian lưu:** Prometheus giữ số liệu 7 ngày. File CSV hiện tăng dần không giới hạn; khi chạy thật cần đặt chính sách lưu trữ (ví dụ chỉ giữ số tổng hợp theo giờ sau 30 ngày).

## 6. Mục đích sử dụng và giới hạn

**Phù hợp với:**
- đo **xu hướng tương đối** của mật độ giao thông theo thời gian tại nút giao Tây Cầu Rồng, phục vụ nghiên cứu và tham khảo cho quy hoạch;
- so sánh các khung giờ với nhau, kèm lưu ý về hiện tượng làm phẳng ở mục 2.4.

**Không dùng cho:**
- **xử phạt hoặc cưỡng chế:** model không nhận dạng phương tiện cụ thể, và sai số từng khung lên tới 25%;
- **số đếm tuyệt đối** làm căn cứ cho quyết định pháp lý hay tài chính;
- **số liệu xe buýt và xe tải:** model hiện không tách được hai lớp này;
- **camera hoặc góc quay khác, ban đêm, trời mưa** khi chưa kiểm định lại: dữ liệu kiểm định chỉ gồm một buổi chiều nắng. Cảnh báo ImageDrift được thiết kế để báo các trường hợp này.

## 7. Khuyến nghị

1. **Lấy lại lớp xe buýt và xe tải:** gán nhãn thêm khoảng 50 xe mỗi lớp, hoặc chạy song song model gốc VisDrone chỉ cho hai lớp này. Việc này cần làm trước khi báo cáo bất kỳ số liệu nào về xe lớn.
2. **Giảm thiệt thòi cho xe máy phía xa:** gán nhãn thêm các cụm xe máy đông ở hai ô phía trên. Có thể phóng to hai ô phía xa 3 lần thay vì 2. Sau đó đo lại hình 1.
3. **Hiệu chỉnh theo mật độ:** khi có tập đếm tay độc lập lớn hơn, ước lượng hệ số hiệu chỉnh riêng cho khung thưa và khung đông, hoặc báo cáo kết quả kèm khoảng sai số.
4. **Mở rộng điều kiện:** thu thêm khung ban đêm và trời mưa. Chỉ đưa các điều kiện này vào tham chiếu drift (`scripts/build_drift_reference.py`) sau khi đã kiểm định lại model trên chúng.
5. **Tập kiểm tra độc lập:** đếm tay thêm khung ở các giờ khác, không dùng để chọn ngưỡng, để kiểm tra lại toàn bộ con số trong tài liệu này.
