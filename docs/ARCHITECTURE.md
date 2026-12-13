# Kiến trúc pipeline

```mermaid
flowchart LR
 P["PCAP"] --> D["Giải mã TShark"]
 D --> F["Flow hai chiều · 10 giây"]
 L["CSV mapped hoặc nhãn scenario"] --> F
 F --> X["11 features · chuẩn hóa · padding"]
 X --> H["HDF5 và provenance"]
 H --> C["QC, catalog, split theo connection"]
 C --> T["Training theo phương pháp"]
 C --> V["Validation và Final Test"]
 T --> W["Checkpoint đã freeze"]
 W --> V
```

| Package | Chức năng |
|---|---|
| `pcap`, `alignment`, `labeling` | Giải mã, chứng cứ gán nhãn và metadata |
| `flows`, `storage` | Nhóm hai chiều, N20, features, HDF5 |
| `data` | Catalog, loại trùng và phân nhóm |
| `models`, `training`, `evaluation` | CNN, optimizer, checkpoint và metric |
| `adapters/swarm`, `cli` | Tích hợp OpenSwarm và các lệnh gọi pipeline |

Edge và MQTT có đường admission riêng. Catalog xác minh nguồn, loại giá trị không hợp lệ và giữ connection group trong một split hoặc một owner. Lịch vòng chỉ dùng train union. Checkpoint và evaluator gắn với cùng descriptor, feature schema và threshold. [Tiền xử lý](DATA_PREPROCESSING.md) · [Huấn luyện](TRAINING.md)
