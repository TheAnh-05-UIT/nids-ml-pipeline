# Cấu hình pipeline

Các file JSON lưu cấu hình workspace, quy tắc tạo tensor và các profile dùng để kiểm tra. Khi chọn cấu hình, phân biệt file dùng chung với file gắn vào nguồn dữ liệu hoặc máy cụ thể.

| File | Mục đích | Phạm vi |
|---|---|---|
| `workspace.json` | Paths dùng chung; mặc định không bind manifest local. | PORTABLE_DEFAULT |
| `eda.json` | Budget EDA mặc định có giới hạn. | PORTABLE |
| `eda-ml-v5.json` | Budget EDA ML CSV của audit local. | DATA_REFERENCE |
| `eda-dnn-v5-audit.json` | Tham khảo budget EDA DNN CSV. | DATA_REFERENCE |
| `feature-policy-ml-v5-candidates.json` | Feature policy đề xuất chưa áp dụng, bind dataset hash. | PROPOSAL_NOT_ACTIVE |
| `flow-cnn-n20-t10.json` | Contract CNN chính n20/t10. | MODEL_CONTRACT |
| `paper-table3-n10.json` | Profile n10 đối chiếu bảng của bài báo. | MODEL_CONTRACT |
| `flow-cnn-runtime.json` | Pins runtime CNN; không là installer hoặc full lock. | RUNTIME_REFERENCE |
| `flow-hdf5-runtime.json` | Pins runtime HDF5 đã kiểm. | RUNTIME_REFERENCE |
| `flow-cnn-training-reference.json` | Tham số train tham khảo và các giả định công bố rõ. | REFERENCE_NOT_A_RESULT |
| `flow-extraction-n10-t10.json` | Trích flow capture-order n10. | EXTRACTION_CONTRACT |
| `flow-extraction-n20-t10.json` | Trích flow capture-order n20. | EXTRACTION_CONTRACT |
| `ordered-flow-n10-t10.json` | Trích ordered flow synthetic n10. | SYNTHETIC_CONTRACT |
| `ordered-flow-n20-t10.json` | Trích ordered flow synthetic n20. | SYNTHETIC_CONTRACT |
| `pcap-extraction-n10-t10.json` | Contract trích decoded-PCAP n10. | EXTRACTION_CONTRACT |
| `pcap-extraction-n20-t10.json` | Contract trích decoded-PCAP n20. | EXTRACTION_CONTRACT |
| `flow-extraction-synthetic.example.json` | Fixture packet nhỏ để demo capture-order. | SYNTHETIC_EXAMPLE |
| `flow-labels-synthetic.example.json` | Fixture rule/evidence/approval synthetic. | SYNTHETIC_EXAMPLE |
| `packet-ordering-synthetic.example.json` | Fixture nhỏ cố ý có timestamp regression. | SYNTHETIC_EXAMPLE |
| `packet-alignment-heart-rate-v1.json` | Tham khảo audit prefix Heart-Rate với pins local. | HOST_AND_DATA_REFERENCE |
| `packet-alignment-http-v1.json` | Tham khảo audit prefix HTTP với pins local. | HOST_AND_DATA_REFERENCE |
| `full-pair-http-v1.json` | Tham khảo audit cả cặp HTTP đã ghim. | HOST_AND_DATA_REFERENCE |
| `full-pair-heart-rate-arm64-v2.json` | Audit toàn cặp Heart Rate; pin TShark từ report board, chưa cấp nhãn verified. | HOST_AND_DATA_REFERENCE |
| `pcap-ordering-heart-rate-v1.json` | Kế hoạch index thứ tự record PCAP; chưa nối flow/HDF5. | AUDIT_PLAN_NOT_A_RESULT |
| `multicapture-audit-v1.json` | Tham khảo audit nhiều capture local đã ghim. | HOST_AND_DATA_REFERENCE |

N10 và N20 là hai profile riêng, tương ứng tối đa 10 và 20 packet mỗi flow. Cấu hình theo thứ tự capture và cấu hình theo thứ tự xử lý cũng có quy tắc riêng.

`workspace.json` để `dataset.manifest_path` là `null` cho các bước chỉ kiểm tra source. Khi chạy với dữ liệu thật, trỏ đến manifest local dưới `artifacts/manifests/` và kiểm tra nhãn theo quy trình của nguồn.

Các config `HOST_AND_DATA_REFERENCE` chứa TShark path/hash và identities của
dataset local. Chúng được giữ để audit/tái lập; không dùng nguyên pins Windows
trên ARM64 hoặc coi clone source là đã có dataset. Không ghi secrets vào config.
Runtime configs mô tả scope tại thời điểm tạo; trạng thái hiện tại xem README ở root.

Cấu hình kiểm tra Heart-Rate ghi 170,435 packet PCAP và 165,319 hàng CSV. Checksum của PCAP và CSV khớp manifest chuyển dữ liệu. SHA của TShark ARM64 được ghi từ báo cáo trên board. Nếu file lệch checksum hoặc số lượng, kiểm tra nguồn và phiên bản trước khi chạy tiếp.
