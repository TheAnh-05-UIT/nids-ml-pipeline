# Huấn luyện và kiểm thử

```mermaid
flowchart LR
 T["Cùng union Train"] --> C["Centralized · một optimizer"]
 T --> A["Owner A"] --> L["Local A · một optimizer"]
 T --> B["Owner B"] --> M["Local B · một optimizer"]
 A --> S["Swarm · local updates"]
 B --> S
 S --> F["SL leader · Weighted FedAvg"]
 F --> R["Global checkpoint và barrier"]
```

Từ root NIDS, tạo `DEMO_DATASET` như [Quickstart](QUICKSTART.md). Mẫu demo dùng HDF5 có split và owner metadata. Mỗi output phải mới.

```bash
python -B scripts/run_demo.py inspect --dataset "$DEMO_DATASET"
python -B scripts/run_demo.py train --dataset "$DEMO_DATASET" --output artifacts/runs/demo-central --epochs 1 --batch-size 64
python -B scripts/run_demo.py train --dataset "$DEMO_DATASET" --output artifacts/runs/demo-local-a --epochs 1 --batch-size 64 --client 0
python -B scripts/run_demo.py train --dataset "$DEMO_DATASET" --output artifacts/runs/demo-local-b --epochs 1 --batch-size 64 --client 1
```

Đọc metrics và checkpoint trong từng output. Demo có scope split riêng. Nghiên cứu dùng evaluator và model freeze riêng. Centralized và Local dùng Adam liên tục. Swarm reset theo lịch. Cùng seed 42, batch 64, LR 0,001, BCE và frozen initialization. [Cấu hình cuối](REPRODUCIBILITY.md)

## Kiểm thử theo module

```bash
python -B tests/run_isolated.py --jobs 2
```

Mỗi module chạy trong một tiến trình mới vì TensorFlow có thể giữ RAM và làm kiểm tra giới hạn bộ nhớ của mapping báo lỗi. Các test cần SDK yêu cầu package SN, SL, SWOP và User-TF đã được cấp quyền trên `PYTHONPATH`. Những test nhận đường dẫn riêng dùng `NIDS_SL_SOURCE` và `NIDS_SWOP_SOURCE`.

Fixture TCP 12 vòng trong `test_full_swarm.py` tìm bốn thư mục cùng cấp với checkout NIDS: `independent-sn`, `independent-sl`, `independent-swop` và `independent-user-tf`. Mỗi thư mục phải chứa package SDK tương ứng. Đặt `NIDS_SERVICE_PYTHON` thành đường dẫn tuyệt đối tới Python có FastAPI, Uvicorn và HTTPX. Chạy riêng fixture từ root NIDS bằng `python -B tests/run_isolated.py --pattern test_full_swarm.py`. Xem [hướng dẫn kiểm thử](../tests/README.md).
