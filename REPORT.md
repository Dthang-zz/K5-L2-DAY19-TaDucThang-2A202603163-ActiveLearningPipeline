# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (cố định từ baseline đến round2).
- **Số ảnh test và số box theo từng lớp**: `30` ảnh test gồm `car`: `84`, `truck`: `6`, `pedestrian`: `8` (tổng `98` box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng `python tools/al.py init --seed 42` để chọn ngẫu nhiên 20 ảnh trong `pool` trải đều các đoạn ghi (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`, `R10`) và cách nhau ít nhất 3 giây nếu cùng đoạn ghi, giúp tập train đầu đa dạng góc nhìn và bối cảnh giao thông.
- **Quy ước tôi tự thêm khi gán nhãn**: Áp dụng thống nhất [docs/GUIDELINE.md](docs/GUIDELINE.md) cho cả test và mọi vòng train; loại bỏ các xe ở xa cao dưới `16 px` (ví dụ `d19_068.jpg`, `d19_267.jpg`) và giữ nhất quán xe pickup thùng chuẩn thuộc lớp `car` (ví dụ `d19_184.jpg`).

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.606 | 0.745 | 0.745 | 0.745 | 0.798 | 0.315 | 0.706 |
| round0 | 20 | 0.660 | 0.800 | 0.816 | 0.808 | 0.910 | 0.500 | 0.569 |
| round1 | 35 | 0.681 | 0.766 | 0.837 | 0.800 | 0.880 | 0.457 | 0.707 |
| round2 | 50 | 0.716 | 0.766 | 0.837 | 0.800 | 0.898 | 0.474 | 0.776 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 3 / 1 / 7 / 5 | `d19_124.jpg` (`uncertainty = 0.9406`): ngược sáng hoàng hôn, có xe pickup gắn giá nóc dễ phân vân giữa `car` và `truck`, cùng xe bị cắt ở mép trái ảnh. |
| round2 | 15 / 15 | 45 / 1 / 0 / 7 / 3 | `d19_207.jpg` (`uncertainty = 0.8499`): ánh sáng xiên tạo bóng đổ dài, xe cắt sát mép trái ảnh và nhiều xe đỗ khuất sau cây/cột bên lề phải. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: `mAP50` tăng đều qua các vòng từ `0.606` (baseline) lên `0.660` (round0), `0.681` (round1) và `0.716` (round2) (`+0.110`). Recall tổng thể tăng từ `0.745` lên `0.837`, AP50 của cả 3 lớp ở `round2` đều vượt baseline (`car`: `0.798 -> 0.898`, `truck`: `0.315 -> 0.474`, `pedestrian`: `0.706 -> 0.776`).
- **Lớp cải thiện nhiều nhất và lớp kém nhất**: `truck` có mức tăng AP50 so với baseline lớn nhất (`+0.159`) nhờ được tinh chỉnh lại đúng định nghĩa của lab, nhưng vẫn là lớp đạt kết quả thấp nhất (`AP50 = 0.474`, `Precision = 0.308`) vì số lượng mẫu rất ít (`6` box test; `9 / 9 / 6` box ở các vòng train) và dễ nhầm ranh giới với `car` (pickup). Lớp `car` ổn định cao nhất (`0.898`), còn `pedestrian` phục hồi và tăng rõ ở `round1`–`round2` (`0.569 -> 0.707 -> 0.776`).
- **Lỗi theo ID ảnh (`round2`)**:
  - **Bỏ sót (FN)**: `d19_042.jpg` — bỏ sót `pedestrian` tại `(367, 132, 381, 165)` đứng trên vỉa hè bên phải dưới bóng râm tối cạnh thân cây nên độ tương phản với nền rất thấp.
  - **Nhận nhầm (FP)**: `d19_184.jpg` — xe pickup `(252, 129, 365, 204)` là `car` theo guideline nhưng model dự đoán nhầm thành `truck` (`conf = 0.93`) vì nhìn từ phía sau pickup có dáng cao và thùng chở hàng giống xe tải.
- **Khác biệt giữa ảnh model chọn và vòng 0**: Vòng 0 lấy ngẫu nhiên rải đều theo đoạn ghi nên đa số là khung hình thông thường; vòng 1 và 2 chọn các ảnh có độ bất định cao (ngược sáng, bóng râm đậm, vật bị che/cắt mép hoặc dáng xe trung gian giữa `car` và `truck`), nhờ đó các vòng sau bổ sung đúng vùng biên yếu của model.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ 3 đoạn ghi**: Toàn bộ test chỉ nằm trong 3 đoạn (`R04`, `R05`, `R06`), đặc biệt số box `truck` (`6`) và `pedestrian` (`8`) rất nhỏ nên AP50 của hai lớp này biến động mạnh khi thay đổi chỉ 1–2 dự đoán; đồng thời chưa đại diện cho các điều kiện ánh sáng/thời tiết khác như mưa hoặc ban đêm.
- **Điểm dừng và hướng làm thêm nếu có thêm 2 giờ**: Dừng ở `round2` (hoàn thành đủ 2 vòng active learning với 50 ảnh train). Nếu có thêm 2 giờ, sẽ chạy tiếp `round3` theo danh sách `selections/round3.txt`, bổ sung thêm mẫu `truck` và các trường hợp pickup/van để giảm nhầm lớp `car`/`truck`, đồng thời kiểm tra lại các trường hợp xe ở xa gần ngưỡng `16 px`.
