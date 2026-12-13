# NIDS ML Pipeline

Hệ thống phát hiện xâm nhập mạng (NIDS) phân tích lưu lượng để nhận diện dấu hiệu bất thường. Đề tài tập trung vào tấn công từ chối dịch vụ phân tán (DDoS), trong đó nhiều nguồn đồng thời gửi lưu lượng làm quá tải dịch vụ. Mô hình CNN học các mẫu xuất hiện trong những nhóm gói tin liên tiếp. Kiến trúc dùng 2.241 tham số để khảo sát một phương án nhỏ gọn cho thiết bị biên. Mô hình trả về hai lớp **Normal** và **DDoS**.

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

## Từ gói tin đến đầu vào CNN

PCAP là tệp ghi lại các gói tin đã thu. Luồng mạng (flow) gom các gói theo bộ 5 gồm IP nguồn, cổng nguồn, IP đích, cổng đích và giao thức. Pipeline sắp hai cặp IP/cổng theo thứ tự chuẩn để gộp hai chiều của cùng một kết nối.

Với đường tiền xử lý dữ liệu nghiên cứu, gói tin được xét theo thời điểm và thứ tự gốc. Cửa sổ lấy mốc từ gói đầu, giữ cả gói ở đúng mốc cộng 10 giây và mở cửa sổ mới khi thời điểm vượt mốc đó. Mỗi luồng trong cửa sổ lấy tối đa 20 gói đầu. Pipeline chuẩn hóa 11 đặc trưng rồi thêm hàng số 0 nếu thiếu gói. Kết quả là tensor `20 × 11 × 1`. [Quy trình và ví dụ](docs/DATA_PREPROCESSING.md)

CNN dùng 64 bộ lọc `3 × 11` để đọc ba hàng gói liên tiếp, qua ReLU, Global Max Pooling và Flatten rồi đến Dense với một đầu ra sigmoid. Điểm từ 0,5 trở lên được phân loại DDoS. [Kiến trúc từng lớp và 11 đặc trưng](docs/CNN_MODEL.md)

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

F1 tóm tắt độ chính xác của cảnh báo và khả năng phát hiện tấn công. FPR là tỷ lệ lưu lượng bình thường bị gắn nhãn DDoS. Bảng dùng ngưỡng 0,5.

| Phương pháp | F1 Validation | FPR Validation | F1 Final Test | FPR Final Test |
|---|---:|---:|---:|---:|
| Tập trung | 98.6880% | 3.1787% | 99.5220% | 0.0456% |
| Cục bộ A | 96.4763% | 20.0364% | 99.5141% | 0.0352% |
| Cục bộ B | 97.6633% | 3.5277% | 98.2545% | 0.0352% |
| Swarm IID | 98.0130% | 4.4124% | 99.2067% | 0.0352% |
| Swarm Non-IID | 97.8440% | 4.3530% | 98.8247% | 0.0352% |

Final Test giữ riêng nhóm kết nối trong cùng bản ghi lưu lượng và chỉ gồm Normal, HTTP Flood và TCP SYN Flood. MQTT và ICMP chỉ có kết quả Validation. Các số đo đến từ thực nghiệm ngoại tuyến trên hai EC2 ARM64. Chưa có đo đạc phát hiện thời gian thực trên board IoT vật lý. [Kết quả và giới hạn](docs/RESEARCH_RESULTS.md)

Kiến trúc tham khảo [LUCID](https://arxiv.org/abs/2002.04902). Xem thêm [nguồn dữ liệu](docs/DATASETS.md) và [điều kiện tái lập](docs/REPRODUCIBILITY.md). Chưa có quyết định license cấp repository.
