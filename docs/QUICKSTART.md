# Chạy thử CNN với dữ liệu tổng hợp

Chuẩn bị Git, Python 3.11 và quyền cài các gói `cnn` trong [pyproject.toml](../pyproject.toml). Bài thử dùng TensorFlow CPU, Keras, NumPy và h5py. Cần ít nhất 1536 MiB đĩa trống cho bước tạo dữ liệu mẫu. Launcher tạo 48 tensor tổng hợp, sau đó training một epoch.

## Windows PowerShell

Mở PowerShell tại thư mục muốn tải mã. Các lệnh tạo môi trường `.venv` trong repository và ghi kết quả vào `artifacts/runs/`.

```powershell
git clone https://github.com/TheAnh-05-UIT/nids-ml-pipeline.git
Set-Location nids-ml-pipeline
py -3.11 --version
py -3.11 -m venv .venv
$Python = ".\.venv\Scripts\python.exe"
& $Python -m pip install ".[cnn]"
$Run = "quickstart-" + [guid]::NewGuid().ToString("N")
New-Item -ItemType Directory -Force artifacts/runs | Out-Null
& $Python -B scripts/flow_cnn.py inspect --profile flow-cnn-n20-t10
& $Python -B scripts/flow_cnn.py sanity --profile flow-cnn-n20-t10 --checkpoint "artifacts/runs/$Run-cnn"
& $Python -B examples/create_loopback_fixture.py --run-name "$Run-fixture"
$Dataset = "artifacts/runs/$Run-fixture/artifacts/runs/dataset"
& $Python -B scripts/run_demo.py train --dataset $Dataset --output "artifacts/runs/$Run-central" --epochs 1 --batch-size 64
```

## Bash

Mở Bash tại thư mục muốn tải mã. Dùng Python 3.11 trên nền tảng có gói TensorFlow tương ứng.

```bash
git clone https://github.com/TheAnh-05-UIT/nids-ml-pipeline.git
cd nids-ml-pipeline
python3.11 --version
python3.11 -m venv .venv
python="$PWD/.venv/bin/python"
"$python" -m pip install ".[cnn]"
run="quickstart-$("$python" -c 'import uuid; print(uuid.uuid4().hex)')"
mkdir -p artifacts/runs
"$python" -B scripts/flow_cnn.py inspect --profile flow-cnn-n20-t10
"$python" -B scripts/flow_cnn.py sanity --profile flow-cnn-n20-t10 --checkpoint "artifacts/runs/$run-cnn"
"$python" -B examples/create_loopback_fixture.py --run-name "$run-fixture"
dataset="artifacts/runs/$run-fixture/artifacts/runs/dataset"
"$python" -B scripts/run_demo.py train --dataset "$dataset" --output "artifacts/runs/$run-central" --epochs 1 --batch-size 64
```

Nếu đã clone và cài nhóm phụ thuộc, vào root NIDS, đặt lại biến đường dẫn Python và chạy từ dòng đặt tên phiên mới. Các thư mục kết quả nằm dưới `artifacts/runs/`.

## Kiểm tra kết quả

1. `inspect` phải báo **2.241 tham số** cho mô hình N20.
2. `sanity` báo `PASS_SYNTHETIC_ONLY` và ghi `manifest.json` cùng `weights.bin` trong thư mục có hậu tố `-cnn`.
3. Lệnh tạo dữ liệu báo 48 tensor. Lệnh `train` in kết quả trên dữ liệu mẫu và lưu kết quả trong thư mục `-central`. Đọc [huấn luyện](TRAINING.md) để phân biệt đầu ra của hai bước.
4. Nếu cài đặt hoặc chạy lỗi, đọc thông báo tại bước đó và xem [xử lý lỗi](TROUBLESHOOTING.md). Dùng tên phiên mới khi chạy lại.

Để nạp lại checkpoint vừa tạo, xem [Suy luận](INFERENCE.md). Muốn chạy hai client, xem [Tích hợp OpenSwarm](OPENSWARM_INTEGRATION.md).
