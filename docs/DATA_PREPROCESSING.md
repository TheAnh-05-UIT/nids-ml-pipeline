# Từ PCAP đến tensor

Bắt đầu với PCAP và thông tin gán nhãn của nguồn. Pipeline giải mã packet, xây dựng flow, chuẩn hóa feature rồi ghi tensor HDF5. Để chạy các lệnh dưới đây, cần quyền sử dụng dữ liệu, TShark có SHA-256 đã xác minh, Python 3.11 và nhóm phụ thuộc `hdf5` hoặc `cnn`. Dùng [Quickstart](QUICKSTART.md) nếu muốn thử với dữ liệu tổng hợp.

| Giai đoạn | Đầu vào và cách xử lý | Đầu ra và nơi đọc mã |
|---|---|---|
| Giải mã | TShark đọc PCAP, trích xuất thời gian, địa chỉ, giao thức và trường vận chuyển | Metadata gói tin. [Bộ giải mã](../src/nids_ml/pcap/decoder.py) |
| Gán nhãn | Edge-IIoTset đối chiếu cặp PCAP/CSV theo nội dung và thời gian. MQTT dùng nhãn theo bản ghi và kịch bản đã khai trong policy | Nhãn có nguồn gốc và trạng thái đối chiếu. [Alignment](../src/nids_ml/cli/full_alignment.py) · [Policy MQTT](../src/nids_ml/labeling/scenario.py) |
| Tạo luồng và cửa sổ | Chuẩn hóa 5-tuple hai chiều, xét thời gian cùng thứ tự gốc, lấy tối đa 20 gói mỗi luồng trong cửa sổ | Metadata luồng và 11 đặc trưng. [Mapped flows](../src/nids_ml/flows/mapped.py) · [Đặc trưng](../src/nids_ml/flows/features.py) |
| Tạo tensor | Chuẩn hóa cột theo mẫu số cố định, thêm hàng 0 nếu thiếu | Tensor float32 `20 × 11 × 1`, ghi HDF5 và manifest. [Lưu trữ](../src/nids_ml/storage/shards.py) |
| Lập catalog | Kiểm tra checksum, nhãn và trùng lặp. Chia tập và phân bổ nhóm kết nối theo quy tắc nghiên cứu | Catalog chỉ mục và thông tin phân chia. [Catalog](../src/nids_ml/data/catalog.py) |

### Ví dụ minh họa

Trong đường Edge đã gán nhãn, thứ tự xử lý là thời điểm tăng dần rồi thứ tự gốc. Mốc cửa sổ lấy từ gói đầu tiên của cửa sổ trong bản ghi. Nếu nó ở giây 0 thì gói ở đúng giây 10 còn thuộc cửa sổ này, gói sau giây 10 bắt đầu cửa sổ mới. Trong cùng cửa sổ, gói TCP từ A:5000 đến B:1883 và gói trả về từ B:1883 đến A:5000 có cùng khóa luồng. Nếu luồng chỉ có hai gói ở giây 2 và 3, hai hàng đầu chứa các đặc trưng của chúng và 18 hàng sau bằng 0. Cột Time của hai hàng là 0 và 0,1 sau chuẩn hóa, vì thời gian của luồng tính từ gói đầu trong cửa sổ. Quy trình còn kiểm tra dữ liệu và nhãn ở cấp cửa sổ, kể cả lỗi có thể nằm sau giới hạn 20 gói.

## Edge-IIoTset

Đặt PCAP và CSV đúng tên, phiên bản và đường dẫn dưới `data/raw/` theo [manifest ví dụ](../configs/multi-attack-pcap-v1.json). Ví dụ sau chọn mục `ddos-http`. Thay `CASE` nếu đã chuẩn bị một mục khác trong manifest. **Từ root NIDS trên Linux ARM64**, dùng Bash. Launcher mapping yêu cầu đúng TShark ARM64 đã ghim. Bước đầu chỉ kiểm input và tài nguyên.

```bash
set -e
CASE=ddos-http
TSHARK="$(readlink -f "$(command -v tshark)")"
read -r -p 'SHA-256 của TShark từ hồ sơ đã xác minh: ' TSHARK_SHA
RUN="artifacts/runs/edge-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
bash scripts/node_mapping.sh --case "$CASE" --output "$RUN-map"
bash scripts/node_mapping.sh --case "$CASE" --output "$RUN-map" --execute
python3 -B scripts/run_flows.py decode --mapping "$RUN-map" --tshark "$TSHARK" --tshark-sha256 "$TSHARK_SHA" --output "$RUN-cache"
python3 -B scripts/run_flows.py export --cache "$RUN-cache" --output "$RUN-hdf5"
python3 -B scripts/run_flows.py inspect --dataset "$RUN-hdf5" --batch-size 64
```

Dùng Python 3.11 đã cài gói HDF5 làm `python3`. Nếu môi trường khác, tra `python -B scripts/audit_full_pair.py --help` và đối chiếu điều kiện của bản TShark tương ứng.

## MQTT

Chuẩn bị PCAP cùng policy đúng phiên bản và mã nguồn dữ liệu trong policy. Lấy checksum TShark và policy từ hồ sơ đã được xác minh. Từ root NIDS, dùng Bash với môi trường Python đã cài HDF5. Luồng giữa hai lệnh là dữ liệu nhị phân.

```bash
set -eo pipefail
read -r -p 'Đường dẫn policy MQTT: ' POLICY
read -r -p 'SHA-256 của policy: ' POLICY_SHA
read -r -p 'Mã nguồn dữ liệu trong policy: ' SOURCE_ID
read -r -p 'Đường dẫn PCAP: ' PCAP
TSHARK="$(command -v tshark)"
read -r -p 'SHA-256 của TShark: ' TSHARK_SHA
RUN="artifacts/runs/mqtt-$(python -c 'import uuid; print(uuid.uuid4().hex)')"
python -B scripts/run_flows.py scenario-stream --policy "$POLICY" --policy-sha256 "$POLICY_SHA" --source-id "$SOURCE_ID" --pcap "$PCAP" --tshark "$TSHARK" --tshark-sha256 "$TSHARK_SHA" --output "$RUN-decode" \
  | python -B scripts/run_flows.py scenario-export --policy "$POLICY" --policy-sha256 "$POLICY_SHA" --source-id "$SOURCE_ID" --output "$RUN-hdf5"
python -B scripts/run_flows.py scenario-inspect --policy "$POLICY" --policy-sha256 "$POLICY_SHA" --dataset "$RUN-hdf5"
```

## Chia tập và tránh rò rỉ

Kiểm tra manifest và số mẫu sau mỗi bước. Deduplication và kiểm tra nhãn giúp tránh việc đánh giá lặp trên tensor trùng hoặc có nhãn mâu thuẫn. Các mẫu cùng nhóm kết nối nằm trong một tập để tránh data leakage giữa Train, Validation và Final Test.

Trong Swarm, mỗi nhóm Training thuộc một client. IID và Non-IID dùng chung tập Training tổng thể nhưng khác cách phân bổ. Source-aware scheduling xác định mẫu mỗi client dùng theo nguồn dữ liệu và loại lưu lượng trong từng round. Bước cân bằng và lên lịch chỉ áp dụng trên Training. Xem [tái lập nghiên cứu](REPRODUCIBILITY.md) để chuẩn bị catalog và lịch đã cố định.
