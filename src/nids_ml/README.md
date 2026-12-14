# Tìm source code NIDS

Thư mục `nids_ml` chứa pipeline Python. Bắt đầu từ phần phù hợp với bước bạn muốn đọc hoặc thay thế.

| Module | Vai trò |
|---|---|
| [`pcap/`](pcap/), [`alignment/`](alignment/) và [`labeling/`](labeling/) | Giải mã PCAP bằng TShark, đối chiếu CSV hoặc gán nhãn theo kịch bản |
| [`ordering/`](ordering/) và [`flows/`](flows/) | Giữ tham chiếu về packet gốc, tạo flow hai chiều, trích xuất và chuẩn hóa feature |
| [`storage/`](storage/), [`data/`](data/), [`eda/`](eda/) và [`validation/`](validation/) | Ghi HDF5, kiểm tra dữ liệu, tạo catalog và chia tập theo nhóm kết nối |
| [`models/`](models/), [`training/`](training/) và [`evaluation/`](evaluation/) | Xây dựng CNN, training, lưu và nạp checkpoint, inference và đánh giá |
| [`adapters/swarm/`](adapters/swarm/) | Kết nối CNN với OpenSwarm, trao đổi trọng số và kiểm tra completion receipt |
| [`cli/`](cli/) | Đọc tham số dòng lệnh và gọi các bước của pipeline |

Để theo dõi một flow, bắt đầu ở [bộ giải mã](pcap/decoder.py). Với Edge-IIoTset, đọc [đối chiếu CSV](alignment/candidates.py). Với MQTT, đọc [quy tắc gán nhãn theo kịch bản](labeling/scenario.py). Tiếp tục ở [bộ tạo flow](flows/extractor.py), [feature](flows/features.py), [HDF5](storage/shards.py) và [catalog](data/catalog.py). Sau đó xem [CNN](models/flow_cnn.py) và [loader checkpoint](models/flow_checkpoint.py).

Metadata về packet, nguồn nhãn và checksum được lưu riêng với tensor đầu vào. Đọc [Quickstart](../../docs/QUICKSTART.md) để chạy thử và [kiến trúc](../../docs/ARCHITECTURE.md) để xem toàn bộ luồng.
