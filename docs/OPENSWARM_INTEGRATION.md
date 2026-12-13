# Tích hợp CNN với OpenSwarm

Đặt hai checkout cạnh nhau. Phân biệt profile TinyRegressor của OpenSwarm với profile CNN và checkpoint của nghiên cứu.

## Một máy qua Docker

Dùng hai checkout sạch, Docker Engine Linux cục bộ và venv Python 3.11 có `.[cnn]` theo [Quickstart NIDS](QUICKSTART.md). Docker Desktop trên Windows AMD64 cần hỗ trợ chạy image `linux/arm64`. Launcher chạy fixture và bootstrap bằng Python host. Các service và bước huấn luyện client chạy trong container pin digest.

Ví dụ PowerShell, chạy từ root OpenSwarm. Đặt `$NidsRoot` là đường dẫn đến checkout NIDS và `$RunDir` là đường dẫn output **chưa tồn tại**, trên ổ còn ít nhất 1536 MiB trống. Dùng venv đã cài ở NIDS.

```powershell
$Python = Join-Path $NidsRoot '.venv\Scripts\python.exe'
& $Python -B scripts/docker_smoke.py --nids-root $NidsRoot --output $RunDir --pull-missing
```

Trên Linux dùng interpreter `.venv/bin/python` của NIDS và truyền hai đường dẫn tương ứng. Launcher tạo fixture 48 tensor, đợi health của SN và session của hai SL, rồi đợi controller ghi readiness trước khi chạy hai clients. Hai vòng hoàn tất phải có leader luân phiên, receipts của cả hai client và replay FedAvg khớp. Xem `result.json`, `logs/fedavg.stdout` và journal tại `nids/artifacts/runs/controller/run/events.jsonl` trong output. Launcher thu logs và dừng container theo project, giữ artifacts để đối chiếu.

## Một máy, TCP loopback qua Python

Cài môi trường Python theo [Quickstart](QUICKSTART.md). Cần source SDK đã được duyệt cho SN, SL, SWOP và User-TF, cùng service Python chạy FastAPI/Uvicorn/HTTPX khớp pins trong manifest. Các biến dưới đây là đường dẫn tới vị trí do người vận hành cung cấp. Từ root NIDS:

```bash
python -B examples/run_loopback.py --run-name cnn-loopback --service-python "$SERVICE_PYTHON" --sn-source "$SN_SOURCE" --sl-source "$SL_SOURCE" --swop-source "$SWOP_SOURCE" --user-tf-source "$USER_TF_SOURCE"
```

Launcher tạo 48 tensors synthetic, bootstrap CNN, mở SN, hai SL, controller và hai clients trên loopback. Các process do runner tạo được thu hồi cuối job. Tìm `result.json`, `controller/events.jsonl` và logs trong `artifacts/runs/cnn-loopback/`. Hai vòng phải luân phiên SL-A và SL-B, hai clients áp dụng cùng global, receipt đầy đủ và replay khớp.

## Hai host Linux ARM64

Dùng [runbook OpenSwarm](https://github.com/TheAnh-05-UIT/openswarm/blob/main/docs/ARM64_DEPLOYMENT.md) để chuẩn bị Linux ARM64, Docker và mạng riêng. Các lệnh khởi động trong runbook áp dụng cho profile TinyRegressor. CNN trên hai host cần Compose riêng cho từng host, OCI images, cấu hình job, checkpoint khởi tạo, mã tích hợp tương thích, pack và lịch từng client. A chạy SN, SL-A, SWOP và ML-A. B chạy SL-B và ML-B. Gắn pack của từng client ở chế độ chỉ đọc và dùng job ID mới.

```bash
docker compose --file "$HOST_COMPOSE" config --quiet
```

Sau khi SN healthy, kiểm tra session của hai SL thuộc cùng job, epoch và model. Khởi động controller và client theo trình tự của bộ triển khai CNN. Launcher Docker một máy ở trên đợi controller báo sẵn sàng trước khi mở client. Khi job kết thúc, kiểm tra số mẫu thực dùng, ACK, receipts và chuỗi checkpoint. Đối chiếu checkpoint hai client và chạy replay FedAvg trước khi đánh giá. Dừng đúng job bằng công cụ đi kèm. Xem [điều kiện tái lập](REPRODUCIBILITY.md).
