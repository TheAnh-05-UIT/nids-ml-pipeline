# Kiểm thử NIDS ML Pipeline

Các test dùng fixture tổng hợp để kiểm tra pipeline, model và cách xử lý dữ liệu không hợp lệ. Dùng Python 3.11 với các gói phù hợp. Bài loopback 12 round cần thêm mã SDK và Python dịch vụ có FastAPI, Uvicorn và HTTPX.

Fixture 12 round nằm trong `test_full_swarm.py`. Đặt `NIDS_SERVICE_PYTHON` thành đường dẫn tuyệt đối đến Python dịch vụ và chuẩn bị các thư mục SDK `independent-sn`, `independent-sl`, `independent-swop` và `independent-user-tf` cùng cấp với checkout. Có thể dùng Python dịch vụ riêng với Python 3.11 của NIDS. Chạy riêng bằng `python -B tests/run_isolated.py --pattern test_full_swarm.py` từ root NIDS.

| Group / Nhóm | Scope / Phạm vi |
|---|---|
| `test_data_eda`, `test_quality_detail`, `test_dataset_audit` | CSV quality, semantics, overlap and policy checks |
| `test_acquisition_guards` | Metadata guards; no actual network acquisition |
| `test_pcap_decode`, `test_packet_alignment`, `test_full_alignment`, `test_multicapture_audit` | Synthetic decoder/index/audit checks |
| `test_packet_ordering`, `test_ordered_flow`, `test_flow_extraction` | Ordering, features, windows, budgets and lineage |
| `test_real_pcap_ordering`, `test_tcp_full_pair_v2` | Raw-PCAP indexing and whole-pair candidate contracts, using synthetic files and mocked TShark |
| `test_whole_pcap_decode`, `test_decoded_ordered_flow` | Whole-capture guards, sequential-state preservation, decoded spools, ordered diagnostics and reject/late-failure safety |
| `test_flow_labels` | Rule approval/evidence validation and UNKNOWN/MIXED handling |
| `test_flow_hdf5`, `test_ordered_hdf5` | HDF5 format, integrity, labels and publication safety |
| `test_flow_cnn` | CNN contracts, forward, checkpoints and tiny synthetic learning |
| `test_temporal_catalog` | Official MQTT membership, causal validation, full-window embargo, exact dedup, client ownership, portable HDF5 time lineage and separate CLI/format guards |

Các module `*_fixtures.py` cung cấp dữ liệu mẫu nhỏ. Mỗi test quản lý file tạm của mình. Số đo từ fixture chỉ dùng để kiểm tra hành vi và phép tính.

## Kiểm tra dữ liệu và HDF5

```bash
python -B -m unittest discover -s tests -p test_data_eda.py -v
python -B -m unittest discover -s tests -p test_packet_ordering.py -v
python -B -m unittest discover -s tests -p test_ordered_flow.py -v
python -B -m unittest discover -s tests -p test_ordered_hdf5.py -v
python -B -m unittest discover -s tests -p test_real_pcap_ordering.py -v
python -B -m unittest discover -s tests -p test_tcp_full_pair_v2.py -v
python -B -m unittest discover -s tests -p test_whole_pcap_decode.py -v
python -B -m unittest discover -s tests -p test_decoded_ordered_flow.py -v
```

Test HDF5 cần nhóm phụ thuộc `hdf5`. `test_flow_extraction` và `test_flow_hdf5` còn kiểm tra forward pass nên cần runtime CNN. `test_flow_cnn` có bước cập nhật optimizer trên dữ liệu tổng hợp.

Chạy `python -B scripts/validate_workspace.py` để kiểm tra cấu trúc source, schema và import. Khi chạy toàn bộ suite, tách mỗi module thành một tiến trình. TensorFlow có thể giữ RAM sau test CNN và làm vượt ngưỡng RSS 256 MiB của test kiểm tra dữ liệu.

Dùng runner `python -B tests/run_isolated.py --jobs 2` hoặc đoạn sau để chạy tuần tự với cùng Python 3.11:

```bash
python -B -c "import pathlib,subprocess,sys; codes=[subprocess.call([sys.executable,'-B','-m','unittest','discover','-s','tests','-p',p.name,'-v']) for p in sorted(pathlib.Path('tests').glob('test_*.py'))]; sys.exit(int(any(codes)))"
```
Ghi riêng kết quả kiểm thử native hoặc Colab trên môi trường tương ứng. Hai suite giải mã dùng fixture Python và tiến trình TShark giả lập để kiểm adapter. Dùng PCAP nhỏ và TShark thật để kiểm tra giải mã. Test RSS giả lập procfs, nên cần đo thêm trên máy đích để xác minh cơ chế lấy mẫu bộ nhớ.

`test_demo_pipeline.py` checks the complete mapped-label demo with synthetic
captures and tiny actual CPU optimization: complete source/mapping identity,
UNKNOWN overflow, uncertain-TCP quarantine, cross-connection tensor dedup,
group-held-out splits, two client partitions, HDF5 tampering, metrics arithmetic,
checkpoint restoration and Windows RSS-probe lifetime. Cần runtime CNN Python
3.11/TF 2.15.1 và NumPy/h5py; đây không phải kết quả training Edge-IIoTset.

`test_cnn_swarm.py` kiểm fixed CNN contract/codec, SDK interoperability, weighted
FedAvg với sample counts không bằng nhau, duplicate/stale/mismatch/timeout,
controller read retry/ambiguous-create fencing, completion receipts và replay.
Các SDK tests cần SL/SWOP installed hoặc `NIDS_SL_SOURCE`/`NIDS_SWOP_SOURCE` trỏ
tới source SDK đã có; không tự tải SDK. Thiếu SDK được ghi SKIP.
`run_cnn_swarm_integration.py` là integration runner riêng, dùng TCP loopback với
SN + 2 SL + 2 CNN clients và controller; xem README adapter về các executable/source
paths bắt buộc. Runner không Docker/deploy và không tự phát hiện/mượn service đang chạy.

`test_batch_swarm.py` kiểm catalog-bound model identity, codec interop với SDK cũ,
subset deterministic/rotation/counts, stream batches, fail-closed config, dry-run,
epoch fencing, unknown-upload không retry và training deadline. Fixture 5.523 IDs
là synthetic SQL, không kết quả dataset thật. `run_batch_swarm_integration.py` dùng
catalog/HDF5 có sẵn và TCP loopback với SN+2SL+2clients+controller, hai rounds thật,
replay FedAvg độc lập; không Docker, raw-PCAP preprocessing hoặc board deployment.
