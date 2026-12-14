# Lệnh chạy pipeline

Chạy script từ thư mục gốc của repository. Script chuyển tham số cho các module trong [`nids_ml`](../src/nids_ml/README.md). Dùng `--help` để xem tùy chọn của từng lệnh trước khi cung cấp dữ liệu.

| Lệnh | Mục đích |
|---|---|
| `validate_workspace.py` | Kiểm cấu trúc, schema và import nhẹ |
| `packet_ordering.py` | Tạo/kiểm processing view synthetic |
| `pcap_ordering.py` | Index ordering PCAP gốc, giữ bytes/ordinal/timestamp; chưa nối HDF5 |
| `ordered_pcap.py` | Decode tuần tự, lookup metadata theo index, xuất tensor chẩn đoán; không HDF5/train |
| `ordered_flow_extraction.py` | Trích ordered-flow events synthetic |
| `ordered_flow_hdf5.py` | Xuất/kiểm ordered-HDF5 synthetic |
| `validate_flow_extraction.py` | Kiểm trích flow synthetic theo capture order |
| `flow_hdf5.py` | HDF5 capture-order synthetic |
| `validate_flow_labels.py` | Kiểm rule và quyết định nhãn synthetic |
| `flow_cnn.py` | Xem CNN; sanity có thể cập nhật optimizer synthetic |
| `validate_pcap.py` | Kiểm prefix PCAP với SHA/TShark pins tường minh |
| `dataset_eda.py` | Kiểm kê local và EDA CSV |
| `audit_dataset_quality.py` | Audit chất lượng CSV chi tiết |
| `audit_feature_semantics.py` | Audit semantics hoặc overlap |
| `audit_packet_alignment.py` | Đối chiếu prefix CSV/PCAP |
| `audit_full_pair.py` | Giữ HTTP/TCP cũ; manifest nhiều capture có nhãn Normal/Attack từ unique mapping |
| `node_mapping.sh` | TShark/Python host tạo SQLite annotations; không Docker hoặc training |
| `run_flows.py` | `decode` dùng host/TShark; `export`/`inspect` dùng NumPy/h5py, không train hoặc deploy |
| `run_training.py` | `catalog`/`inspect`/`train`; chia connection, train riêng client 0/1, không gọi Swarm runtime |
| `audit_multicapture.py` | Audit chất lượng/thứ tự nhiều capture |
| `validate_feature_policy.py` | Cần đúng report EDA local; không hoạt động trên clone trống dữ liệu |
| `acquire_approved_ml_csv.py` | Giữ để tái lập/guard tests; không tải lại dataset đã có |

## Chọn lệnh theo mục đích

**Real-data demo:** `python -B scripts/run_demo.py --help`. Subcommands `prepare`,
`inspect`, `train` tạo HDF5 nhãn CSV mapping và train/evaluate CNN nhỏ.
Xem root README để thiết lập mapping paths và runtime; không dùng fixture làm data thật.

**CNN exchange:** `python -B scripts/run_swarm.py --help`. Tạo bootstrap/config,
validate offline, launch role có approval rõ ràng và replay FedAvg. Xem
`src/nids_ml/adapters/swarm/README.md`; không dùng controller job cũ để chạy CNN.

**NIDS batch exchange:** `python -B scripts/run_batch_swarm.py --help`. Dùng catalog,
HDF5 shards và subset xoay vòng tối đa 4.096 samples/client/round. Giữ nguyên image/
SDK, CLI pilot cũ; bootstrap/validate/verify offline, network roles cần approval.

```bash
python -B scripts/validate_workspace.py
python -B scripts/ordered_flow_hdf5.py --help
```

Các lệnh kiểm tra dữ liệu thật có thể cần manifest và dữ liệu local. Xem [quy trình tiền xử lý](../docs/DATA_PREPROCESSING.md) để chuẩn bị các file đó.
