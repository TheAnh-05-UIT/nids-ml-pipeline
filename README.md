# NIDS phát hiện DDoS bằng CNN theo luồng

NIDS đọc PCAP IoT đã thu, giải mã packet, gắn nhãn từ nguồn dữ liệu và nhóm packet theo flow hai chiều. Mỗi cửa sổ 10 giây giữ tối đa 20 packet với 11 đặc trưng. Pipeline chuẩn hóa thành tensor `20 × 11 × 1`, lưu HDF5 và dùng CNN 2.241 tham số để phân loại Normal hoặc DDoS.

Nguồn nghiên cứu là Edge-IIoTset và phần MQTT của CICIoMT2024. Repo chạy độc lập cho tiền xử lý, huấn luyện và suy luận offline. Adapter [OpenSwarm](https://github.com/TheAnh-05-UIT/openswarm) kết nối hai client với bộ điều phối và SL leader. Quickstart tạo dữ liệu tổng hợp ngay trong checkout. CNN độc lập cần Python 3.11 và extra `cnn`. Bài thử qua Docker cần thêm checkout OpenSwarm và OCI images phù hợp.

- [Chạy nhanh](docs/QUICKSTART.md) · [Kiến trúc](docs/ARCHITECTURE.md)
- [Nguồn dữ liệu](docs/DATASETS.md) · [Tiền xử lý](docs/DATA_PREPROCESSING.md) · [CNN và đặc trưng](docs/CNN_MODEL.md)
- [Huấn luyện](docs/TRAINING.md) · [Suy luận](docs/INFERENCE.md) · [Tích hợp OpenSwarm qua Docker](docs/OPENSWARM_INTEGRATION.md)
- [Tái lập](docs/REPRODUCIBILITY.md) · [Kết quả](docs/RESEARCH_RESULTS.md) · [Xử lý lỗi](docs/TROUBLESHOOTING.md)

`src/nids_ml/` chứa lõi PCAP, gán nhãn, flow, lưu trữ, catalog, models, training, adapters và CLI. `scripts/` là launcher. `examples/` và `tests/` phục vụ mẫu thử.

Hai Swarm modes chạy đủ 108 vòng mỗi mode trên hai EC2 ARM64. F1 Final Test của IID đạt 99,21%, Non-IID đạt 98,82%. Final Test giữ riêng connection trong cùng nguồn capture và chỉ gồm Normal, HTTP Flood, TCP SYN Flood. Đây là kết quả offline, chưa có số đo đầu-cuối trên board IoT vật lý.

Xem [bài báo LUCID](https://arxiv.org/abs/2002.04902) và phần trích dẫn trong [nguồn dữ liệu](docs/DATASETS.md). Chưa có quyết định license cấp repository.
