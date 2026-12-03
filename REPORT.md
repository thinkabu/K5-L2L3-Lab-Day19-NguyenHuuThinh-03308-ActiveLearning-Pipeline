# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` pretrained trên COCO. Mỗi vòng khởi tạo lại từ cùng weight và train trên nhãn tích lũy. Chạy bằng Ultralytics 8.4.215 trên CPU, 50 epoch, ảnh 640, batch 8, `freeze=23` và `workers=0`.
- **Tập test** có 30 ảnh và 93 box gồm 78 `car`, 7 `truck`, 8 `pedestrian`. Nhãn test và mã SHA-256 được commit trước baseline.
- **Vòng 0** dùng `al.py init --seed 42`. Danh sách tái lập được, có 20 ảnh từ 7 đoạn ghi để bao quát nhiều cảnh và giữ khoảng cách tối thiểu 3 giây trong cùng đoạn.
- **Cách gán nhãn** dùng YOLO11 để tạo box ban đầu cho test và vòng 0, sau đó rà ảnh và sửa. Ví dụ, bỏ hai xe buýt ở `d19_084.jpg` và bỏ rơ-moóc riêng ở `d19_220.jpg`, đồng thời gán pickup kéo rơ-moóc là `car`. Quy trình có AI hỗ trợ cho test và vòng 0 khác yêu cầu tự gán từ đầu của bài cá nhân.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.724 | 0.796 | 0.839 | 0.817 | 0.902 | 0.361 | 0.910 |
| round0 | 20 | 0.754 | 0.879 | 0.860 | 0.870 | 0.937 | 0.586 | 0.740 |
| round1 | 35 | 0.842 | 0.849 | 0.849 | 0.849 | 0.953 | 0.714 | 0.859 |
| round2 | 50 | 0.839 | 0.808 | 0.903 | 0.853 | 0.944 | 0.714 | 0.859 |

AP50 dùng ngưỡng IoU 0,50. Precision, recall và F1 trong bảng dùng ngưỡng confidence 0,25.

## 3. Từng vòng active learning

| Vòng | Ảnh duyệt / ảnh được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | Ảnh bất định tiêu biểu |
|---|---:|---:|---|
| round1 | 15/15 | 68 / 1 / 0 / 7 / 3 | `d19_276.jpg`, điểm 0.8713. Giả thuyết: pickup che một phần dãy xe ở giao lộ, cảnh ngược sáng và các xe chồng hình. |
| round2 | 15/15 | 44 / 1 / 0 / 6 / 0 | `d19_263.jpg`, điểm 0.7957. Giả thuyết: ba xe sát nhau ở mép phải, trong bóng cây, có độ tương phản thấp. |

## 4. Phân tích

mAP50 theo thứ tự baseline, round0, round1, round2 là **0.724 → 0.754 → 0.842 → 0.839**. So với baseline, vòng 2 thay đổi theo lớp như sau.

- `car`: AP50 0.902 → 0.944 (+0.043).
- `truck`: AP50 0.361 → 0.714 (+0.353).
- `pedestrian`: AP50 0.910 → 0.859 (-0.052).

Truck cải thiện nhiều nhất, có thể nhờ đầu phát hiện học lại ranh giới giữa xe con và xe chở hàng từ nhãn mới. Đây cũng là lớp có AP50 thấp nhất ở vòng cuối. Pedestrian giảm so với baseline dù phục hồi sau vòng 0. Tập train có ít ví dụ người và tập test có chỉ 8 box lớp này. Từ vòng 1 đến vòng 2, recall tăng từ 0,849 lên 0,903 trong khi precision giảm từ 0,849 xuống 0,808 ở ngưỡng 0,25. mAP50 giảm nhẹ, chủ yếu do AP50 car giảm.

- **Bỏ sót ở vòng 2** — `d19_170.jpg` có một xe con bị cắt sát mép phải, box nhãn cao khoảng 21 px. Không có dự đoán cùng lớp đạt IoU 0,50 ở ngưỡng confidence 0,25 cho box này. Phần xe nhìn thấy hẹp có thể làm giảm độ tin cậy.
- **Nhận nhầm ở vòng 2** — `d19_267.jpg` có dự đoán `car` confidence 0,540 trên cụm thùng rác bên phải. Cụm thùng tối, nằm sát đường và có biên dạng chữ nhật, có thể khiến model nhầm với xe đỗ.

Ảnh vòng 0 được lấy theo seed và độ phủ đoạn ghi. Ảnh vòng 1 và 2 được xếp theo độ bất định của model, có lọc ảnh gần nhau về thời gian hoặc gần trùng về hình. Các loạt sau có nhiều cảnh xe bị che, đứng sát nhau hoặc nằm trong bóng râm. Chưa có nhánh chọn ngẫu nhiên với cùng ngân sách để đo riêng lợi ích của active learning.

## 5. Giới hạn

Test chỉ có 30 ảnh từ ba đoạn ghi và lệch về lớp car. Truck có 7 box và pedestrian có 8 box nên vài lỗi có thể làm AP50 thay đổi rõ. Nhãn test có hỗ trợ YOLO11 và chưa có người thứ hai rà độc lập, vì vậy các vật nhỏ hoặc bị che có thể bị sót và ảnh hưởng phép đo.

Dừng sau vòng 2 theo phạm vi bắt buộc. Nếu có thêm hai giờ, ưu tiên rà độc lập bộ nhãn trên một tập đánh giá mới, bổ sung cảnh có truck và pedestrian, rồi so sánh với nhánh chọn ngẫu nhiên dùng cùng ngân sách gán nhãn.
