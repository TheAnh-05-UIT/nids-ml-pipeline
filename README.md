# NIDS ML Pipeline

NIDS là hệ thống phát hiện xâm nhập mạng. Dự án dùng CNN nhỏ để nhận diện lưu lượng tấn công từ chối dịch vụ phân tán (DDoS) trong mạng IoT. Model có 2.241 tham số và trả về một trong hai nhãn **Normal** hoặc **DDoS** cho mỗi tensor đã tiền xử lý.

```mermaid
flowchart LR
  P["PCAP"] --> D["Giải mã và gắn nhãn"]
  D --> F["Nhóm gói tin theo luồng"]
  F --> V["Trích xuất đặc trưng"]
  V --> N["Chuẩn hóa và bổ sung hàng 0"]
  N --> T["Tensor 20 × 11 × 1"]
  T --> C["CNN · huấn luyện hoặc suy luận"]
  C --> Y["Normal / DDoS"]
```

## PCAP trở thành đầu vào CNN như thế nào?

PCAP ghi lại các packet đã thu. Pipeline dùng **5-tuple** gồm hai địa chỉ IP, hai port và protocol để nhóm hai chiều của cùng kết nối thành flow. Với mỗi cửa sổ 10 giây, pipeline giữ tối đa 20 packet đầu của flow, chuẩn hóa 11 feature và thêm hàng 0 nếu thiếu packet. Kết quả là tensor `20 × 11 × 1`. [Quy tắc chia cửa sổ và ví dụ](docs/DATA_PREPROCESSING.md)

CNN dùng 64 kernel `3 × 11` để tìm dấu hiệu trong các nhóm ba packet liên tiếp. Model trả về điểm sigmoid, với điểm từ 0,5 trở lên được gán nhãn DDoS. [Các lớp của CNN và danh sách feature](docs/CNN_MODEL.md)

## Dữ liệu và các cách huấn luyện

Đề tài dùng Edge-IIoTset và phần MQTT của CICIoMT2024. Dữ liệu gốc và các tensor nghiên cứu được lưu riêng. Training dùng để cập nhật mô hình. Validation dùng để đánh giá trong quá trình phát triển. Final Test dùng để báo cáo kết quả của cấu hình đã cố định. [Nguồn và cách gán nhãn](docs/DATASETS.md)

| Cách học | Dữ liệu và mô hình |
|---|---|
| Huấn luyện tập trung | Một mô hình học từ tập huấn luyện tổng thể |
| Huấn luyện cục bộ A và B | Mỗi client học một mô hình riêng từ phần dữ liệu của mình |
| Swarm IID | Hai client giữ dữ liệu riêng với phân bố loại lưu lượng gần nhau |
| Swarm Non-IID | Hai client giữ dữ liệu riêng với phân bố khác nhau. Ví dụ minh họa, một client có tỷ lệ MQTT cao hơn còn client kia có tỷ lệ TCP SYN cao hơn |

Ở hai chế độ Swarm, NIDS xử lý dữ liệu, xây dựng CNN, huấn luyện cục bộ và cung cấp adapter trao đổi trọng số. [OpenSwarm](https://github.com/TheAnh-05-UIT/openswarm) điều phối các vòng. SL leader tổng hợp trọng số theo số mẫu thực tế và phân phối lại mô hình chung. [Hướng dẫn tích hợp](docs/OPENSWARM_INTEGRATION.md)

## Chạy thử và đọc source

| Bạn muốn | Bắt đầu ở đây |
|---|---|
| Chạy CNN với 48 tensor tổng hợp | [Chạy nhanh](docs/QUICKSTART.md) · Python 3.11 và nhóm phụ thuộc `cnn` |
| Tiền xử lý bộ dữ liệu có nguồn gốc rõ ràng | [Tiền xử lý](docs/DATA_PREPROCESSING.md) · [Giải mã PCAP](src/nids_ml/pcap/) · [Gán nhãn](src/nids_ml/labeling/) |
| Hiểu cách tạo flow và đặc trưng | [Mapped flows](src/nids_ml/flows/mapped.py) · [Trích xuất đặc trưng](src/nids_ml/flows/features.py) |
| Đọc hoặc chạy CNN | [Model](src/nids_ml/models/flow_cnn.py) · [Huấn luyện](docs/TRAINING.md) · [Suy luận](docs/INFERENCE.md) |
| Đọc điểm dự đoán và đánh giá | [Đánh giá](src/nids_ml/evaluation/) · [Kết quả nghiên cứu](docs/RESEARCH_RESULTS.md) |
| Chạy hai client CNN | [Tích hợp OpenSwarm](docs/OPENSWARM_INTEGRATION.md) · [Adapter](src/nids_ml/adapters/swarm/) |

Mã thư viện nằm trong `src/nids_ml/`. Các lệnh gọi pipeline nằm trong [scripts/](scripts/), ví dụ trong [examples/](examples/) và kiểm thử trong [tests/](tests/). Xem [kiến trúc tổng thể](docs/ARCHITECTURE.md) và [xử lý lỗi](docs/TROUBLESHOOTING.md).

```text
nids-ml-pipeline/
├── src/nids_ml/
│   ├── pcap/ · alignment/ · labeling/    # Đọc gói tin và gán nhãn
│   ├── flows/ · storage/ · data/         # Tạo tensor, lưu và chia dữ liệu
│   ├── models/ · training/ · evaluation/ # CNN, huấn luyện và đo lường
│   └── adapters/swarm/                   # Trao đổi trọng số với OpenSwarm
├── configs/                             # Cấu hình xử lý dữ liệu
├── scripts/ · examples/                 # Lệnh thực thi và bài thử
└── docs/                                # Hướng dẫn và kết quả nghiên cứu
```

## Kết quả tóm tắt

F1 kết hợp Precision và Recall. FPR là tỷ lệ mẫu Normal bị dự đoán nhầm thành DDoS. Bảng dùng ngưỡng 0,5.

| Phương pháp | F1 Validation | FPR Validation | F1 Final Test | FPR Final Test |
|---|---:|---:|---:|---:|
| Tập trung | 98.6880% | 3.1787% | 99.5220% | 0.0456% |
| Cục bộ A | 96.4763% | 20.0364% | 99.5141% | 0.0352% |
| Cục bộ B | 97.6633% | 3.5277% | 98.2545% | 0.0352% |
| Swarm IID | 98.0130% | 4.4124% | 99.2067% | 0.0352% |
| Swarm Non-IID | 97.8440% | 4.3530% | 98.8247% | 0.0352% |

Final Test giữ riêng nhóm kết nối trong cùng bản ghi lưu lượng và chỉ gồm Normal, HTTP Flood và TCP SYN Flood. MQTT và ICMP chỉ có kết quả Validation. Các số đo đến từ thực nghiệm ngoại tuyến trên hai EC2 ARM64. Chưa có đo đạc phát hiện thời gian thực trên board IoT vật lý. [Kết quả và giới hạn](docs/RESEARCH_RESULTS.md)

Kiến trúc tham khảo [LUCID](https://arxiv.org/abs/2002.04902). Xem thêm [nguồn dữ liệu](docs/DATASETS.md) và [điều kiện tái lập](docs/REPRODUCIBILITY.md). Chưa có quyết định license cấp repository.
