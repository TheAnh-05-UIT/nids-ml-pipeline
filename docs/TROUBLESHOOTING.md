# Xử lý lỗi

| Triệu chứng | Kiểm tra |
|---|---|
| Framework version mismatch | Kiểm Python 3.11, TF 2.15.1, Keras 2.15.0, NumPy 1.26.4, h5py 3.16.0 và wheel theo nền tảng |
| TShark không có hoặc PCAP bị từ chối | Kiểm executable và SHA pin, source identity, decoder profile và disk/RAM |
| Mapping lỗi | Kiểm PCAP/CSV đúng cặp và content/time witness. Giữ quarantine |
| HDF5 hoặc tensor mismatch | Kiểm checksum, schema, dtype, normalization, owner và schedule |
| Checkpoint không load | So descriptor và phân biệt standalone với IUTFW |
| Round timeout | Kiểm private routing, SN epoch, peer roster và journal/receipt |
| RSS khi chạy unittest gộp | Dùng `python -B tests/run_isolated.py`, kiểm SDK paths |
| ARM64 OCI mismatch | Kiểm platform/digest trước khi khởi động |

[Kiểm thử](TRAINING.md) · [Tích hợp](OPENSWARM_INTEGRATION.md)
