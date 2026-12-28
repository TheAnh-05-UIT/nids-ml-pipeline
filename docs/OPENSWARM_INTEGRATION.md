# Tích hợp CNN với OpenSwarm

NIDS chuẩn bị tensor, training CNN và trao đổi trọng số qua OpenSwarm. Mỗi client giữ phần dữ liệu của mình. Có hai đường tích hợp, dùng hai giao thức khác nhau và không trộn được với nhau.

| Đường tích hợp | Dùng khi | Phiên bản OpenSwarm |
|---|---|---|
| [Kiến trúc hiện tại](#kiến-trúc-hiện-tại) | Chạy CNN trên swarm mới. Leader được bầu ở mỗi lần đồng bộ, các board nói chuyện qua mTLS | Nhánh `main` có thư mục `examples/nids-cnn` |
| [Kiến trúc cũ](#kiến-trúc-cũ) | Chạy lại luồng mà [nghiên cứu](RESEARCH_RESULTS.md) đã dùng, hoặc đọc [adapter Swarm](../src/nids_ml/adapters/swarm/). Tái lập đầy đủ cần thêm [các tài nguyên khác](REPRODUCIBILITY.md). SWOP điều phối các round, SL leader dùng Weighted FedAvg theo số mẫu | Commit [`b92efa3`](https://github.com/TheAnh-05-UIT/openswarm/tree/b92efa352745aed89757b8a8fc422f84ebb48366) |

## Kiến trúc hiện tại

Ví dụ [`examples/nids-cnn`](https://github.com/TheAnh-05-UIT/openswarm/tree/main/examples/nids-cnn) trong OpenSwarm dùng CNN 2.241 tham số của repo này (`nids_ml.models.flow_cnn`) và đồng bộ bằng `SwarmCallback`. Image `phamngha/han-user-nids:v0.3.1` có bản `linux/arm64` và `linux/amd64`, kèm TensorFlow 2.15.1, Keras 2.15.0 và NumPy 1.26.4.

Chuẩn bị mạng và khởi động các board theo [hướng dẫn triển khai của OpenSwarm](https://github.com/TheAnh-05-UIT/openswarm/blob/main/docs/DEPLOYMENT.md). Sau đó chạy từ **root OpenSwarm**, cùng một tên job trên mọi board. Thay `<nút>` bằng tên thư mục của board đó:

```bash
export USER_IMAGE=phamngha/han-user-nids:v0.3.1@sha256:d8c75ee1964d505697c29b05b72a798bf4424d7cb72a408ee09341d94fda098a
scripts/train.sh net/<nút> nids-001
```

Kết quả nằm ở `net/<nút>/jobs/nids-001/out/result.json`. Kiểm tra `weights_checksum` bằng nhau trên mọi board, rồi so `local_only_after_first_block` với `final_after_swarm`.

| Cần biết | Chi tiết |
|---|---|
| Dữ liệu | Mặc định là flow tổng hợp, chia lệch nhãn giữa các board. Số đo không nói gì về khả năng phát hiện trên lưu lượng thật. Muốn dùng dữ liệu thật, thay hàm `load_local_data()` và dựng lại image |
| Trọng số tổng hợp | Ví dụ đặt `nodeWeightage=1` trên mọi board, tức trung bình đều. Nếu số mẫu khác nhau, đặt giá trị nguyên từ 1 đến 100 tỉ lệ với số mẫu. Cách này xấp xỉ Weighted FedAvg theo số mẫu |
| Đã kiểm | Một board ở chế độ `SWARM_LOOPBACK=1`, trên amd64. **Chưa chạy qua swarm hai board** |

## Kiến trúc cũ

Các bước dưới đây dùng giao thức `IUTFW` và bộ điều phối SWOP mà nghiên cứu đã dùng. OpenSwarm đang gỡ phần này khỏi `main`, nên cần đúng commit cũ:

```bash
git clone https://github.com/TheAnh-05-UIT/openswarm.git
git -C openswarm checkout b92efa352745aed89757b8a8fc422f84ebb48366
```

| Cách chạy | Mục đích | Cần cung cấp |
|---|---|---|
| Docker một máy | Thử toàn bộ vòng đời với 48 tensor tổng hợp | Hai repo, Python với nhóm `cnn`, Docker Linux và các OCI images ARM64 đã ghim |
| TCP loopback | Đọc log và học giao tiếp giữa tiến trình Python | Môi trường CNN, mã SDK tương ứng, Python dịch vụ với FastAPI, Uvicorn và HTTPX |
| Hai máy Linux ARM64 | Triển khai CNN trên hai máy riêng | Bộ triển khai CNN theo từng máy, dữ liệu, lịch, checkpoint và runtime đã chuẩn bị |

### Một máy qua Docker

Đặt hai repository ở hai thư mục cùng cấp `openswarm/` (đã checkout commit trên) và `nids-ml-pipeline/`. Tạo `.venv` trong NIDS và cài `.[cnn]` theo [Chạy nhanh](QUICKSTART.md). Trên Windows AMD64, Docker Desktop phải chạy Linux containers ARM64 qua giả lập. Chạy từ **root OpenSwarm**. Chọn ổ có ít nhất 1536 MiB trống cho thư mục kết quả. Nếu thiếu OCI image và được quyền tải, dùng `--pull-missing`. Bỏ cờ này khi images đã được nạp.

PowerShell:

```powershell
docker version
docker compose version
$NidsRoot = (Resolve-Path ..\nids-ml-pipeline).Path
$Python = Join-Path $NidsRoot '.venv\Scripts\python.exe'
$RunDir = Join-Path (Resolve-Path ..).Path ("cnn-smoke-" + [guid]::NewGuid().ToString("N"))
& $Python -B scripts/docker_smoke.py --nids-root $NidsRoot --output $RunDir --pull-missing
```

Bash trên Linux:

```bash
docker version
docker compose version
nids_root="$(cd ../nids-ml-pipeline && pwd)"
python="$nids_root/.venv/bin/python"
run_dir="$(cd .. && pwd)/cnn-smoke-$("$python" -c 'import uuid; print(uuid.uuid4().hex)')"
"$python" -B scripts/docker_smoke.py --nids-root "$nids_root" --output "$run_dir" --pull-missing
```

Launcher tạo dữ liệu và checkpoint khởi tạo bằng Python host. Các thành phần của vòng chạy trong container. Launcher đợi SN, hai phiên SL và dấu hiệu controller sẵn sàng trước khi khởi động hai client.

| Tệp trong thư mục kết quả | Kiểm tra |
|---|---|
| `result.json` | Hai vòng hoàn thành, `status: PASS`, không còn container chạy của project |
| `logs/fedavg.stdout` | Kết quả tính lại phép tổng hợp và xác nhận hai client đã áp dụng cùng trọng số |
| `nids/artifacts/runs/controller/run/events.jsonl` | Thứ tự vòng, leader SL-A rồi SL-B và trạng thái hoàn thành |
| `logs/` | Nhật ký dịch vụ và exit code từng lệnh. Giữ lại khi cần xử lý lỗi |

Dùng đường dẫn kết quả mới cho lần tiếp theo. Phạm vi bài thử là dữ liệu tổng hợp và hai vòng trên một máy.

### Một máy qua TCP loopback

Dùng môi trường `.venv` của NIDS. Chuẩn bị riêng Python dịch vụ cùng các thư mục SDK. Mỗi thư mục phải chứa một package tương ứng, chẳng hạn thư mục cha của `sn_mvp/api.py`, `sl_runtime/__init__.py`, `swop/controller.py`, `user_tf/exchange.py`. Các tiến trình trao đổi trên địa chỉ loopback của máy.

Từ **root NIDS** trong Bash:

```bash
python="$PWD/.venv/bin/python"
read -r -p 'Đường dẫn tới Python dịch vụ: ' SERVICE_PYTHON
read -r -p 'Thư mục chứa package sn_mvp: ' SN_SOURCE
read -r -p 'Thư mục chứa package sl_runtime: ' SL_SOURCE
read -r -p 'Thư mục chứa package swop: ' SWOP_SOURCE
read -r -p 'Thư mục chứa package user_tf: ' USER_TF_SOURCE
"$SERVICE_PYTHON" -B -c 'import fastapi, uvicorn, httpx'
name="cnn-loopback-$("$python" -c 'import uuid; print(uuid.uuid4().hex)')"
"$python" -B examples/run_loopback.py --run-name "$name" --service-python "$SERVICE_PYTHON" --sn-source "$SN_SOURCE" --sl-source "$SL_SOURCE" --swop-source "$SWOP_SOURCE" --user-tf-source "$USER_TF_SOURCE"
```

Launcher kiểm tra các package, tạo 48 tensor và chạy hai vòng. Đọc `artifacts/runs/<tên-phiên>/result.json`, `controller/events.jsonl` và log trong thư mục kết quả. Kiểm tra leader luân phiên, đủ biên nhận của hai client và kết quả tính lại khớp. Launcher thu hồi các tiến trình của phiên. Cách này cần SDK được cung cấp riêng, kể cả khi source NIDS đã cài được.

### Hai máy Linux ARM64

Dùng [hướng dẫn ARM64 của OpenSwarm](https://github.com/TheAnh-05-UIT/openswarm/blob/b92efa352745aed89757b8a8fc422f84ebb48366/docs/ARM64_DEPLOYMENT.md) để chuẩn bị hệ điều hành, Docker và mạng riêng. Các lệnh khởi động TinyRegressor trong runbook đó thuộc profile TinyRegressor. Với CNN, cần nhận bộ triển khai native có Compose dành cho từng máy, OCI images, phiên bản adapter, cấu hình job, checkpoint gốc, các pack và lịch phân bổ mẫu.

1. Trên **máy A**, chuẩn bị SN, SL-A, SWOP và client A với pack A gắn chỉ đọc. Trên **máy B**, chuẩn bị SL-B và client B với pack B gắn chỉ đọc.
2. Trên từng máy, vào thư mục bộ triển khai. Đối chiếu các checksum cùng hướng dẫn đi kèm. Chọn đúng Compose của máy và kiểm tra cấu hình trước khi chạy.

```bash
read -r -p 'Đường dẫn tới Compose của máy này: ' HOST_COMPOSE
docker compose --file "$HOST_COMPOSE" config --quiet
```

3. Bắt đầu SN trên A, xác nhận phiên mới và hai SL thuộc cùng job, epoch và mô hình. Khởi động controller và client theo trình tự của bộ triển khai CNN đi kèm.
4. Sau mỗi vòng đối chiếu số mẫu, ACK, biên nhận và chuỗi checkpoint. Thu kết quả từ cả hai máy, tính lại Weighted FedAvg và dừng đúng job bằng công cụ đi kèm bộ triển khai.

Thực nghiệm hai máy dùng EC2 ARM64. Xem [điều kiện tái lập](REPRODUCIBILITY.md) để biết danh sách dữ liệu, checkpoint và bộ runtime cần chuẩn bị.
