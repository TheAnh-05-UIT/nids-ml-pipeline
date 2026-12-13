# Các phần của pipeline NIDS

Pipeline tách việc chuẩn bị dữ liệu, huấn luyện và đánh giá để mỗi kết quả truy được về đầu vào của nó.

```mermaid
flowchart LR
 P["PCAP và nhãn nguồn"] --> D["Giải mã và gán nhãn"]
 D --> F["Luồng hai chiều và tensor"]
 F --> H["HDF5 và catalog"]
 H --> T["Training"]
 H --> E["Validation / Final Test"]
 T --> W["Checkpoint cố định"]
 W --> E
```

| Bạn muốn theo dõi | Mã nguồn |
|---|---|
| Đọc gói và đối chiếu nhãn | [pcap](../src/nids_ml/pcap/) · [alignment](../src/nids_ml/alignment/) · [labeling](../src/nids_ml/labeling/) |
| Tạo luồng, đặc trưng và HDF5 | [flows](../src/nids_ml/flows/) · [storage](../src/nids_ml/storage/) |
| Chia dữ liệu và gắn nhóm cho client | [Catalog](../src/nids_ml/data/catalog.py) |
| Đọc kiến trúc CNN, optimizer và phép đo | [models](../src/nids_ml/models/) · [training](../src/nids_ml/training/) · [evaluation](../src/nids_ml/evaluation/) |
| Theo dõi một vòng với OpenSwarm | [Adapter Swarm](../src/nids_ml/adapters/swarm/) |

Edge-IIoTset và MQTT dùng hai quy trình gán nhãn theo nguồn. Catalog xác minh nguồn và giữ nhóm kết nối nhất quán khi chia tập. Lịch huấn luyện theo vòng được tạo từ Training. Đánh giá dùng checkpoint đã cố định cùng chiều đầu vào, cách chuẩn hóa và ngưỡng phân loại đã công bố. Xem [tiền xử lý](DATA_PREPROCESSING.md), [huấn luyện](TRAINING.md) và [tích hợp OpenSwarm](OPENSWARM_INTEGRATION.md).
