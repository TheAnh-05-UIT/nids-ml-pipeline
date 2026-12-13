# Tái lập nghiên cứu

## Chạy thử có giới hạn

Làm theo [Quickstart](QUICKSTART.md) để tạo dữ liệu tổng hợp, huấn luyện và nạp lại checkpoint CNN. Khi có OCI images phù hợp, dùng [bài thử CNN qua Docker](OPENSWARM_INTEGRATION.md). Phương án TCP loopback cần SDK tương ứng.

## Cấu hình nghiên cứu

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | 11 capture, Edge-IIoTset và MQTT của CICIoMT2024 |
| Sau QC | 3.065.226 tensor, Training pool 2.243.593 |
| Selected Train | 731.800, Normal 365.900 và DDoS 365.900 |
| Validation | 439.491 |
| Final Test | 382.142, connection holdout trong capture |
| Model | N20, 2.241 tham số, checkpoint khởi tạo chung đã khóa (P3) |
| Huấn luyện | seed 42, batch 64, Adam LR 0,001, weights 1/1, một exposure/mẫu |
| Swarm | 108 vòng mỗi mode, lịch family-aware, Adam reset theo vòng, weighted FedAvg theo số mẫu |
| Ngưỡng | 0,5 |
| Nền tảng đã đo | Hai EC2 Linux ARM64, TensorFlow 2.15.1, Keras 2.15.0, NumPy 1.26.4 và h5py 3.16.0 |

Cần xác minh source overlay, image platform digest, acquisition/mapping manifest, catalog, selection, schedule và pack của từng owner. Dùng cùng bootstrap ở mỗi mode. Freeze 5 checkpoint trước khi chạy evaluator trên cùng panel. Không sử dụng Final Test để chỉnh threshold hoặc model. Kiểm hash và replay độc lập của từng vòng.

Để tái lập toàn bộ thực nghiệm, cần nhận đúng phiên bản dữ liệu, checkpoint khởi tạo, mã tích hợp native, evaluator và OCI images qua kênh được cấp quyền. Các tài nguyên này được quản lý riêng. Dùng Quickstart để chạy bài thử tổng hợp từ checkout. Khác biệt giữa Windows AMD64 và Linux ARM64 cần được kiểm tra trên môi trường đích. [Kết quả](RESEARCH_RESULTS.md)
