# Định dạng dữ liệu và checkpoint

Các JSON Schema mô tả cấu trúc mà pipeline chấp nhận. Bộ kiểm tra Python còn đối chiếu checksum, nguồn dữ liệu, kiểu và kích thước tensor, nhãn và trạng thái hoàn thành.

| Schema | Mục đích |
|---|---|
| `common.schema.json` | Ràng buộc dùng chung về ID, version, path và SHA-256. |
| `dataset.schema.json` | Nguồn dataset, các file thành viên và target. |
| `artifact.schema.json` | Định danh và lineage của artifact được tạo. |
| `feature-policy.schema.json` | Policy đề xuất chọn/loại features. |
| `flow-cnn-checkpoint.schema.json` | Metadata checkpoint CNN và registry tensor theo version. |
| `flow-label-rules.schema.json` | Contract rule, evidence và approval synthetic. |
| `flow-packet.schema.json` | Metadata packet synthetic được flow core chấp nhận. |
| `decoded-packet.schema.json` | Contract metadata packet decoded-PCAP. |
| `packet-ordering-source.schema.json` | Source identity và ordering policy synthetic. |
| `packet-processing-view.schema.json` | Metadata processing view synthetic đã hoàn tất. |
| `ordered-flow-configuration.schema.json` | Cấu hình trích ordered-flow theo version. |
| `ordered-flow-metadata.schema.json` | Ordinal gốc, processing indices và lineage full window. |
| `ordered-flow-hdf5.schema.json` | Manifest ordered-HDF5 synthetic; code còn kiểm invariants của file. |

Các định dạng có version riêng. Chọn đúng schema cho metadata ordered-flow hoặc HDF5 theo thứ tự capture. Validator chỉ hỗ trợ tập từ khóa được dùng trong dự án và đọc các tham chiếu local.

Consumer phải kiểm containment/symlinks và checksum thực tế, không chỉ JSON
syntax. SHA thể hiện consistency, không tự chứng minh provenance hoặc nhãn đúng.
UNKNOWN/MIXED không được chuyển thành supervised numeric labels. Breaking changes
cần version mới; không sửa semantics của schema cũ để vượt kiểm thử.

Luồng chẩn đoán decoded-spool và decoded ordered-flow dùng metadata và event v3 trong [ordering/decoded.py](../src/nids_ml/ordering/decoded.py) và [flows/decoded_ordered.py](../src/nids_ml/flows/decoded_ordered.py). Các kiểm tra gồm EOF và số record của capture, tham chiếu về packet gốc, giới hạn SQLite và blob, nhãn UNKNOWN và trạng thái hoàn thành. HDF5 v2 có tập event riêng.

Source và test dùng các file schema trong thư mục này. Manifest runtime, scores và trọng số model nằm trong [thư mục artifact local](../artifacts/README.md).
