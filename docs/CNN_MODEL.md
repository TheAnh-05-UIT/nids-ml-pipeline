# CNN đọc lưu lượng mạng như thế nào?

Profile `flow-cnn-n20-t10` nhận tensor float32 `20 × 11 × 1`. Một hàng biểu diễn một gói tin trong luồng, một cột biểu diễn một đặc trưng và chiều cuối là kênh đầu vào. Các hàng thiếu được điền số 0 sau khi chuẩn hóa. Mô hình dự đoán Normal (0) hoặc DDoS (1).

```mermaid
flowchart LR
 X["20 × 11 × 1"] --> C["Conv2D 64 · 3 × 11"]
 C --> R["ReLU · 18 × 1 × 64"]
 R --> P["Global Max Pooling · 64"]
 P --> F["Flatten · 64"]
 F --> Y["Dense · sigmoid · 1"]
```

| Lớp | Tác dụng |
|---|---|
| Conv2D | Mỗi kernel `3 × 11` đọc ba hàng gói liên tiếp và toàn bộ 11 đặc trưng. Bước trượt là 1, kiểu `valid` nên có 18 vị trí và 64 kênh đầu ra |
| ReLU | Đưa đáp ứng âm về 0, thêm tính phi tuyến |
| Global Max Pooling | Giữ đáp ứng mạnh nhất của mỗi bộ lọc qua các vị trí, tạo 64 giá trị |
| Flatten | Đưa kết quả về dạng vector cho Dense. Với lớp pooling này vector đã có 64 giá trị nên số phần tử giữ nguyên |
| Dense và sigmoid | Kết hợp 64 giá trị thành một điểm trong khoảng 0–1. Ngưỡng 0,5 của nghiên cứu gán điểm từ 0,5 trở lên vào lớp DDoS |

Conv2D có 2.176 tham số gồm kernel và bias. Dense có 65, tổng là **2.241 tham số**, tương đương 8.964 byte trọng số float32 thô. [Mã xây dựng mô hình](../src/nids_ml/models/flow_cnn.py)

Trong huấn luyện, Binary Cross-Entropy tính mức phạt từ nhãn 0/1 và điểm sigmoid, phạt mạnh hơn khi mô hình tự tin vào lớp sai. Lan truyền ngược (backpropagation) tính gradient của loss theo từng tham số. Adam dùng gradient và các thống kê tích lũy để điều chỉnh bước cập nhật. Xem [cách dùng optimizer trong từng chế độ](TRAINING.md).

## 11 đặc trưng đầu vào

Thứ tự cột và mẫu số dưới đây lấy từ [mã trích xuất và chuẩn hóa](../src/nids_ml/flows/features.py). Pipeline kiểm tra miền giá trị rồi chia cho mẫu số cố định. Với trường vận chuyển không áp dụng cho giao thức hiện tại, giá trị tương ứng là 0.

| Cột | Ý nghĩa | Biểu diễn trước chuẩn hóa và mẫu số |
|---|---|---|
| Time | Thời gian kể từ gói đầu của luồng trong cửa sổ | Đổi chênh lệch nanô giây sang giây, chia 10 |
| Packet Length | Độ dài gói IPv4 | Byte từ độ dài IP, chia 65.536 |
| Higher Protocol | Tên lớp giao thức cao nhất do decoder báo | SHA-256 của chuỗi UTF-8 phân biệt hoa thường, lấy phần dư theo 100.000.000, chia 4.294.967.296 |
| IP Flags | Các cờ trong header IPv4 | Giá trị bit nguyên, chia 65.536 |
| Protocols | Các giao thức được nhận diện trong chuỗi lớp | Mỗi token đã biết ánh xạ một bit, chia 4.096. Token lạ được ghi riêng |
| TCP Length | Độ dài phần dữ liệu TCP | Byte, chia 65.536 |
| TCP Ack | Số xác nhận của TCP | Số nguyên, chia 4.294.967.296 |
| TCP Flags | Tổ hợp cờ TCP | Giá trị bit nguyên, chia 65.536 |
| TCP Window Size | Kích thước cửa sổ nhận do TCP báo | Giá trị từ header, chia 65.536 |
| UDP Length | Độ dài datagram theo trường UDP | Byte, chia 65.536 |
| ICMP Type | Loại thông điệp ICMP | Mã số, chia 256 |

Checkpoint độc lập lưu mô tả mô hình và trọng số. Trao đổi qua Swarm giữ đúng thứ tự kernel và bias của Conv2D rồi đến kernel và bias của Dense. IUTFW còn kèm danh tính truyền nhận. [Định dạng trao đổi](../src/nids_ml/adapters/swarm/contract.py) · [Nạp checkpoint và suy luận](INFERENCE.md)
