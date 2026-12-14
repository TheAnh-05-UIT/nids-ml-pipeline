# Dữ liệu local

Giữ một bản dữ liệu gốc và ghi nguồn tải, version, kích thước cùng SHA-256. Git bỏ qua dữ liệu thô. Xem [dataset và nhãn](../docs/DATASETS.md) trước khi tải hoặc chia sẻ dữ liệu.

| Thư mục trong `data/` | Nội dung |
|---|---|
| `raw/` | Dữ liệu gốc. Giữ nguyên các file khi làm việc |
| `interim/` | Kết quả trung gian có thể tạo lại |
| `processed/` | Feature và tensor theo phiên bản tiền xử lý |
| `splits/` | Metadata và chỉ mục Train, Validation và Test |

[`configs/workspace.json`](../configs/workspace.json) định nghĩa đường dẫn lưu trữ. `dataset.manifest_path` mặc định là `null`. Khi cần dùng dữ liệu thật, trỏ đến manifest local dưới `artifacts/manifests/` và kiểm tra từng file theo manifest của nó. Checksum chỉ kiểm tính toàn vẹn của đúng file đã ghi. Nhãn cần bằng chứng theo [quy trình tiền xử lý](../docs/DATA_PREPROCESSING.md).

Bản CSV tham chiếu của khảo sát Edge-IIoTset nằm ở `raw/edge-iiotset/kaggle-v5/ML-EdgeIIoT-dataset.csv`, kích thước 82,184,390 byte, SHA-256 `53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a`. Cấu hình dữ liệu khác có thể yêu cầu tên và đường dẫn khác, chẳng hạn thư mục `raw/Edge-IIoTset dataset/`.
