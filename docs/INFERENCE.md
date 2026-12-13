# Suy luận từ checkpoint

Đầu vào là float32 `(batch,20,11,1)` cùng normalization contract. Dùng checkpoint ở thư mục chứa `manifest.json` và `weights.bin` từ [sanity](QUICKSTART.md). IUTFW của Swarm dùng loader và descriptor tương ứng.

Từ root NIDS với Bash:

```bash
PYTHONPATH=src python -B - <<'PY'
from nids_ml.models.flow_checkpoint import load_checkpoint
from nids_ml.models.flow_cnn import configuration, predict_flow, synthetic_batch

config = configuration("flow-cnn-n20-t10")
model, _ = load_checkpoint("artifacts/runs/quickstart-cnn", expected_config=config)
tensors, _ = synthetic_batch(config)
scores = predict_flow(model, tensors, config).reshape(-1)
print(scores.shape)
print(["DDoS" if s >= 0.5 else "Normal" for s in scores])
PY
```

Mỗi tensor cho một sigmoid score. Score từ 0,5 trở lên là DDoS. PCAP thật cần qua [tiền xử lý](DATA_PREPROCESSING.md). Inference theo tensor không cung cấp đo đạc phát hiện online hay packet throughput.
