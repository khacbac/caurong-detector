# Thí nghiệm và quản lý model (MLflow)

Tài liệu này ghi lại mọi model đã thử cho bài toán đếm xe ở camera Tây Cầu Rồng: mỗi model là một run trong
MLflow, được đánh giá theo cùng một bộ đo và đi qua cùng một cổng kiểm định trước khi được dùng thật.

## 1. Pipeline

```
params.yaml ──► data checks ──► train (hoặc nhập checkpoint) ──► evaluate ──► export INT8 + kiểm tra
                                                                                      │
                     MLflow tracking (params, metrics, artifacts, pyfunc model) ◄────┘
                                                                                      │
                     cổng kiểm định (gate) ── so với @champion ──► registry: version mới
                                                                    └─ qua cổng + --promote ⇒ @champion
```

| Bước | Module | Ghi vào MLflow |
|---|---|---|
| Kiểm tra dữ liệu | `pipeline/data_checks.py` | `data_report.json`, dấu vân tay dữ liệu (`data.fingerprint`) |
| Train | Ultralytics, cấu hình từ `params.yaml` | mọi tham số `train.*`, `results.csv`, `best.pt` |
| Đánh giá | `pipeline/evaluate.py` | sai lệch đếm, MAE, r so với 9 khung đếm tay; recall theo lớp, theo phía đường; độ bền (tối, mờ, nhiễu) |
| Export INT8 | OpenVINO + NNCF | `int8_*`: sai lệch đếm của bản INT8 trên cùng 9 khung |
| Đóng gói | `pipeline/mlflow_model.py` | model pyfunc `VehicleCounter` (vào: ảnh JPEG, ra: số xe theo lớp) |
| Cổng kiểm định | `pipeline/gate.py` | `gate_passed`, lý do không qua (tag `gate`) |

Ngưỡng của cổng nằm trong `params.yaml` (mục `gate`), nên đổi luật là một thay đổi có review trong Git:

- |sai lệch tổng số xe| ≤ 15 % với cả ô tô và xe máy;
- tương quan xe máy theo khung r ≥ 0,85;
- recall xe máy phía xa ≥ 75 % (nhóm yếu nhất trong đánh giá Responsible AI);
- bản INT8 lệch không quá 5 điểm phần trăm so với bản gốc;
- MAE xe máy không tệ hơn `@champion` quá 1 xe/khung.

Chạy:

```bash
docker compose -f docker-compose.mlflow.yml up -d          # MLflow UI ở http://localhost:5000
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m pipeline.run --register --promote                # train theo params.yaml
python -m pipeline.run --set train.seed=2 --run-name thu-seed-2 --register
python -m pipeline.run --weights models/best.pt --run-name nhap-model --register   # nhập checkpoint có sẵn
python -m pipeline.report                                  # cập nhật bảng bên dưới
```

Lấy model đang dùng thật: `mlflow.pyfunc.load_model("models:/caurong-vehicle-counter@champion")`.

## 2. Lịch sử model

Bảng sinh tự động bởi `python -m pipeline.report` (sai lệch = tổng đếm của model so với đếm tay trên 9 khung, âm là đếm thiếu).

<!-- runs:start -->
| Run | Nguồn | Epoch, seed | Ô tô: sai lệch | Xe máy: sai lệch | Xe máy: MAE/khung | Xe máy: r | Xe máy phía xa: recall | Xe tải: recall | INT8 xe máy: sai lệch | Cổng kiểm định | Registry |
|---|---|---|---|---|---|---|---|---|---|---|---|
| danang-finetune | nhập model có sẵn | 15, 0 | -94% | -98% | 46,4 | -0,04 | 0% | 0% | -98% | không qua | v1 |
| visdrone-base | nhập model có sẵn | 25, 0 | -15% | -76% | 36,0 | 0,74 | 49% | 89% | -78% | không qua | v2 |
| colab-finetune-ep21 | nhập model có sẵn | 60, 0 | -16% | -78% | 36,8 | 0,76 | 46% | 89% | -79% | không qua | v3 |
| retrain-60ep | nhập model có sẵn | 60, 0 | +8% | -7% | 10,7 | 0,92 | 79% | 0% | -7% | qua | v4 **@champion** |
| retrain-60ep-seed1 | train trong pipeline | 60, 1 | +2% | -25% | 15,6 | 0,78 | 75% | 0% | -23% | không qua | v5 |
| retrain-60ep-seed2 | train trong pipeline | 60, 2 | -1% | -7% | 13,1 | 0,84 | 80% | 0% | -2% | không qua | v6 |
<!-- runs:end -->

![Các run trong MLflow](images/mlflow_runs.png)

![Registry: version, tag cổng kiểm định, alias @champion](images/mlflow_registry.png)

## 3. Nhận xét

**Lệch miền là vấn đề chính.** Model chỉ train trên VisDrone (`visdrone-base`) đếm thiếu khoảng ba phần tư số xe máy, và
recall xe máy phía xa chỉ khoảng một nửa: góc nhìn và kích thước xe của camera Đà Nẵng khác ảnh drone. Bản fine-tune
đầu tiên trên Colab (dừng sớm ở epoch 21) gần như không cải thiện, còn bản `danang-finetune` ban đầu hỏng hẳn (gần
như không phát hiện gì). Cả ba bị cổng chặn.

**Champion hiện tại (`retrain-60ep`)** là model duy nhất qua mọi ngưỡng: sai lệch ô tô +8 %, xe máy −7 %, r = 0,92,
recall xe máy phía xa 79 %, bản INT8 vẫn trong giới hạn.

**Cùng cấu hình, khác seed, kết quả khác hẳn.** Train lại đúng cấu hình champion với seed 1 và seed 2:

- seed 1 đếm thiếu xe máy 25 %, r = 0,78;
- seed 2 có tổng số gần đúng (ô tô −1 %, xe máy −7 %) nhưng sai theo từng khung nhiều hơn: r = 0,84, MAE 13,1 so với
  10,7 của champion. Tổng đúng vì đếm thừa ở khung vắng bù cho đếm thiếu ở khung đông, nên chỉ nhìn tổng là không đủ;
  cổng kiểm tra cả r và MAE theo khung nên vẫn chặn được.

Với 24 ảnh train (tile 480×500), độ dao động giữa các seed lớn hơn chênh lệch giữa các cấu hình, nghĩa là kết quả tốt
của champion có một phần nhờ may mắn. Hai hệ quả:

1. Cổng kiểm định cùng alias `@champion` là cần thiết: một lần train lại "giống hệt" vẫn có thể cho model tệ hơn, và
   pipeline không tự thay model đang chạy trừ khi model mới qua cổng.
2. Cải thiện tiếp theo có giá trị nhất là thêm dữ liệu gán nhãn (đặc biệt giờ cao điểm, xe máy phía xa, xe tải và xe
   buýt), sau đó đánh giá trên tập đếm tay lớn hơn 9 khung để các con số ổn định hơn.

**Xe tải: fine-tune làm mất lớp này.** Model VisDrone gốc nhận đúng 8/9 xe tải trong vùng đếm (89 %), nhưng mọi
model đã fine-tune đều về 0 %: dữ liệu Đà Nẵng chỉ có 10 hộp xe tải, nên model học gộp xe tải vào ô tô. Cổng hiện
chưa có ngưỡng cho xe tải vì bài toán ưu tiên ô tô và xe máy; nếu cần đếm xe tải, nên thêm ngưỡng recall xe tải vào
`params.yaml` cùng với việc gán thêm nhãn. Xem [RESPONSIBLE_AI.md](RESPONSIBLE_AI.md).
