# Điều kiện tái lập nghiên cứu

Để làm quen với source, bắt đầu bằng [demo CNN độc lập](QUICKSTART.md) hoặc [CNN hai vòng qua Docker](OPENSWARM_INTEGRATION.md). Các bài thử dùng dữ liệu tổng hợp. Thực nghiệm dưới đây cần tài nguyên riêng với đúng phiên bản và quyền truy cập.

| Thành phần | Cấu hình đã dùng |
|---|---|
| Dữ liệu | 11 bản ghi lưu lượng, từ Edge-IIoTset và phần MQTT của CICIoMT2024 |
| Sau kiểm soát chất lượng | 3.065.226 tensor, trong đó tập huấn luyện trước cân bằng có 2.243.593 mẫu |
| Training sau cân bằng | 731.800 mẫu, gồm 365.900 Normal và 365.900 DDoS |
| Validation | 439.491 mẫu |
| Final Test | 382.142 mẫu, giữ riêng nhóm kết nối trong cùng bản ghi |
| Mô hình | N20, 2.241 tham số, cùng checkpoint khởi tạo đã cố định giữa các phương pháp |
| Huấn luyện | Seed 42, batch 64, Adam learning rate 0,001, hai lớp có trọng số loss 1/1, mỗi mẫu được dùng một lần |
| Swarm | 108 vòng mỗi chế độ, lịch phân bổ mẫu theo nguồn và loại lưu lượng, khởi tạo lại Adam theo vòng, Weighted FedAvg theo số mẫu |
| Ngưỡng phân loại | 0,5 |
| Môi trường đo | Hai EC2 Linux ARM64, TensorFlow 2.15.1, Keras 2.15.0, NumPy 1.26.4, h5py 3.16.0 |

1. Nhận phiên bản dữ liệu, manifest nguồn, danh sách mẫu đã chọn, catalog, lịch, các gói dữ liệu từng client và checkpoint khởi tạo qua kênh được cấp quyền.
2. Đối chiếu checksum của các đầu vào, digest theo kiến trúc của OCI images và phiên bản mã tích hợp native. Dùng cùng checkpoint gốc cho các phương pháp.
3. Cố định cả năm checkpoint trước khi đánh giá trên cùng tập dữ liệu. Giữ ngưỡng đã công bố, để Final Test dành cho đánh giá cuối. Kiểm tra checksum và tính lại phép tổng hợp theo từng vòng Swarm.
4. Ghi rõ môi trường và phạm vi đo khi so sánh. Windows AMD64 và Linux ARM64 cần được kiểm tra riêng.

Đọc [kết quả nghiên cứu](RESEARCH_RESULTS.md) để biết giới hạn của phép so sánh.
