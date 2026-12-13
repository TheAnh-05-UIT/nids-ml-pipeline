# Tiền xử lý dữ liệu nghiên cứu

## Edge-IIoTset

Gán nhãn dựa trên CSV đối chiếu theo nội dung và thời gian. Kiểm PCAP, CSV, TShark và manifest trước khi mapping. Đặt `CASE` theo profile đã duyệt, `TSHARK` theo executable đã pin và `TSHARK_SHA` theo hash đã xác minh. Từ root NIDS:

```bash
bash scripts/node_mapping.sh --case "$CASE" --output artifacts/runs/repro-map
bash scripts/node_mapping.sh --case "$CASE" --output artifacts/runs/repro-map --execute
python -B scripts/run_flows.py decode --mapping artifacts/runs/repro-map --tshark "$TSHARK" --tshark-sha256 "$TSHARK_SHA" --output artifacts/runs/repro-cache
python -B scripts/run_flows.py export --cache artifacts/runs/repro-cache --output artifacts/runs/repro-hdf5
python -B scripts/run_flows.py inspect --dataset artifacts/runs/repro-hdf5 --batch-size 64
```

Lệnh đầu preflight chỉ đọc. Decode giữ source ordinal. Processing dùng `(timestamp_ns, source_ordinal)`, canonical 5-tuple hai chiều. Vòng cửa sổ mới khi timestamp lớn hơn anchor + 10 giây. Lấy 20 packet đầu, zero padding nếu thiếu. Cửa sổ có nhãn không bảo đảm được cách ly, kể cả khi packet lỗi nằm sau giới hạn 20. [Mapped source](../src/nids_ml/flows/mapped.py) · [Đặc trưng](CNN_MODEL.md)

## MQTT

Dùng policy gắn source ID, SHA của release và nhãn scenario. Stream là binary, chạy bằng Bash với `pipefail`.

```bash
set -o pipefail
python -B scripts/run_flows.py scenario-stream --policy "$POLICY" --policy-sha256 "$POLICY_SHA" --source-id "$SOURCE_ID" --pcap "$PCAP" --tshark "$TSHARK" --tshark-sha256 "$TSHARK_SHA" --output artifacts/runs/mqtt-decode \
  | python -B scripts/run_flows.py scenario-export --policy "$POLICY" --policy-sha256 "$POLICY_SHA" --source-id "$SOURCE_ID" --output artifacts/runs/mqtt-hdf5
python -B scripts/run_flows.py scenario-inspect --policy "$POLICY" --policy-sha256 "$POLICY_SHA" --dataset artifacts/runs/mqtt-hdf5
```

Kiểm exit code và manifest của cả hai stage. Giữ cache chưa hoàn thành ở ngoài catalog.

## QC và split

Đối chiếu manifest, tensors, sample counts và label provenance. Catalog loại tensor trùng và ngăn connection group đi qua các split. Cân bằng chỉ chọn từ Training pool đã xác minh. Client owner khác nhau giữa IID và Non-IID, train union giữ nguyên. Lịch theo nguồn và family được tạo sau partition và đóng băng trước train. Xem lệnh và prerequisites của [tái lập](REPRODUCIBILITY.md). Các lệnh raw ở trên đã đối chiếu source và parser. Lần chuẩn hóa không chạy raw dataset.
