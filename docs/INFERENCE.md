# Suy luận từ checkpoint

Huấn luyện cập nhật trọng số bằng dữ liệu có nhãn. Suy luận dùng trọng số đã lưu để tính điểm cho đầu vào mới. CNN nhận tensor float32 `(batch, 20, 11, 1)` có thứ tự cột và cách chuẩn hóa khớp với cấu hình lúc huấn luyện.

Ví dụ dưới đây dùng checkpoint từ lệnh `sanity` trong [Chạy nhanh](QUICKSTART.md). Chọn thư mục có `manifest.json` và `weights.bin`, hậu tố `-cnn`. Từ root NIDS với Bash:

```bash
python="$PWD/.venv/bin/python"
read -r -p 'Thư mục checkpoint -cnn: ' CHECKPOINT
"$python" -B - "$CHECKPOINT" <<'PY'
import sys
from nids_ml.models.flow_checkpoint import load_checkpoint
from nids_ml.models.flow_cnn import configuration, predict_flow, synthetic_batch

config = configuration("flow-cnn-n20-t10")
model, _ = load_checkpoint(sys.argv[1], expected_config=config)
tensors, _ = synthetic_batch(config)
scores = predict_flow(model, tensors, config).reshape(-1)
for score in scores:
    label = "DDoS" if score >= 0.5 else "Normal"
    print(f"{score:.4f}  {label}")
PY
```

Mỗi dòng là điểm sigmoid và nhãn ứng với một tensor. Với PowerShell, dùng `.\.venv\Scripts\python.exe` và có thể lưu đoạn Python trong một tệp bên ngoài repo rồi truyền thư mục checkpoint làm đối số duy nhất. Checkpoint đầu ra của `run_demo.py train` dùng `checkpoint.json` và loader trong [training/demo.py](../src/nids_ml/training/demo.py). Checkpoint IUTFW dùng định dạng [trao đổi trọng số](../src/nids_ml/adapters/swarm/contract.py).

Muốn dự đoán trên PCAP, tạo tensor trước theo [tiền xử lý](DATA_PREPROCESSING.md). Ví dụ này đoán nhãn trên tensor đã chuẩn bị, trong phạm vi xử lý ngoại tuyến.
