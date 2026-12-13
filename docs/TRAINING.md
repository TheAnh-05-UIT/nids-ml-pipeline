# Huấn luyện CNN

| Cách huấn luyện | Cách dữ liệu và mô hình được sử dụng |
|---|---|
| Tập trung | Một mô hình học từ toàn bộ phần Training của tập dữ liệu |
| Cục bộ | Một mô hình học từ phần Training được giao cho client A hoặc B |
| Swarm | Hai client học từ phần dữ liệu cục bộ rồi nhận mô hình chung do SL leader tổng hợp theo số mẫu |

Một **batch** là nhóm mẫu dùng cho một bước cập nhật. Một **epoch** là một lượt duyệt tập được giao. **Learning rate** điều chỉnh độ lớn bước cập nhật. **Seed** điều khiển các bước ngẫu nhiên như khởi tạo và xáo trộn. **Loss** đo sai lệch dự đoán, còn **optimizer** dùng gradient của loss để sửa trọng số. Một **round** của Swarm gồm huấn luyện tại chỗ, tổng hợp và đồng bộ mô hình. **Checkpoint** lưu trọng số và thông tin để nạp đúng mô hình.

Cấu hình nghiên cứu dùng seed 42, batch 64, learning rate 0,001, Binary Cross-Entropy và Adam. Baseline tập trung và cục bộ giữ trạng thái Adam trong một lượt huấn luyện. Trong cấu hình Swarm cuối, sau khi nhận trọng số chung, client khởi tạo lại Adam để dùng ở vòng tiếp theo. Xem [cấu hình nghiên cứu](REPRODUCIBILITY.md) và [CNN](CNN_MODEL.md).

## Chạy tập trung và cục bộ với dữ liệu mẫu

Tạo bộ dữ liệu tổng hợp bằng [Chạy nhanh](QUICKSTART.md). Cấu hình mẫu HDF5 có Training, Validation, Test và chỉ số client. Ví dụ từ root NIDS trong Bash:

```bash
python="$PWD/.venv/bin/python"
read -r -p 'Đường dẫn đến thư mục dataset từ Quickstart: ' DEMO_DATASET
run="artifacts/runs/learn-$("$python" -c 'import uuid; print(uuid.uuid4().hex)')"
"$python" -B scripts/run_demo.py inspect --dataset "$DEMO_DATASET"
"$python" -B scripts/run_demo.py train --dataset "$DEMO_DATASET" --output "$run-central" --epochs 1 --batch-size 64
"$python" -B scripts/run_demo.py train --dataset "$DEMO_DATASET" --output "$run-local-a" --epochs 1 --batch-size 64 --client 0
"$python" -B scripts/run_demo.py train --dataset "$DEMO_DATASET" --output "$run-local-b" --epochs 1 --batch-size 64 --client 1
```

Lệnh `inspect` đọc thông tin bộ dữ liệu. Mỗi lệnh `train` tạo một thư mục riêng gồm `metrics.json`, `checkpoint.json`, `weights.bin` và dự đoán trên phần Test của **bộ dữ liệu tổng hợp**. Demo sử dụng Validation trong huấn luyện. Số liệu của demo dùng để làm quen với đầu ra. Đọc [kết quả nghiên cứu](RESEARCH_RESULTS.md) để so sánh năm phương pháp trên dữ liệu đã công bố.

Để học cách huấn luyện theo vòng, chạy [CNN với OpenSwarm](OPENSWARM_INTEGRATION.md). Đọc [huấn luyện theo batch](../src/nids_ml/training/batched.py) và [adapter](../src/nids_ml/adapters/swarm/).

## Kiểm thử

Từ root NIDS chạy `python -B tests/run_isolated.py --jobs 2`. Runner tách mỗi module sang tiến trình riêng vì TensorFlow có thể giữ RAM, ảnh hưởng đến kiểm tra giới hạn bộ nhớ của các test mapping.

Các test cần SDK yêu cầu package SN, SL, SWOP và User-TF đã được cấp quyền trên `PYTHONPATH`. Những test nhận đường dẫn riêng dùng `NIDS_SL_SOURCE` và `NIDS_SWOP_SOURCE`. Fixture TCP 12 vòng tìm bốn thư mục cùng cấp với checkout NIDS gồm `independent-sn`, `independent-sl`, `independent-swop` và `independent-user-tf`. Đặt `NIDS_SERVICE_PYTHON` thành đường dẫn tuyệt đối tới Python có FastAPI, Uvicorn và HTTPX. Chạy fixture riêng bằng `python -B tests/run_isolated.py --pattern test_full_swarm.py`. [Hướng dẫn test](../tests/README.md)
