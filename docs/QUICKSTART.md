# Chạy CNN độc lập

Dùng Python 3.11. Bài thử cần TensorFlow CPU, NumPy, Keras và h5py. Các bước sau chạy từ root checkout Linux/macOS với Bash. Trên Windows tạo venv bằng `py -3.11 -m venv .venv`, kích hoạt bằng `.venv\Scripts\Activate.ps1` và tạo thư mục output bằng PowerShell. Runtime đã kiểm là Windows AMD64 và image Linux ARM64 riêng cho nghiên cứu.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install ".[cnn]"
mkdir -p artifacts/runs
python -B scripts/flow_cnn.py inspect --profile flow-cnn-n20-t10
python -B scripts/flow_cnn.py sanity --profile flow-cnn-n20-t10 --checkpoint artifacts/runs/quickstart-cnn
python -B examples/create_loopback_fixture.py --run-name quickstart-fixture
python -B scripts/run_demo.py train --dataset artifacts/runs/quickstart-fixture/artifacts/runs/dataset --output artifacts/runs/quickstart-central --epochs 1 --batch-size 64
```

Kỳ vọng 2.241 tham số, `PASS_SYNTHETIC_ONLY` cho sanity và manifest cùng metrics cho demo 48 tensors. Test fixture dùng packet metadata giả với decoder mô phỏng. Dùng output mới cho lần chạy tiếp theo. Xem [suy luận từ checkpoint](INFERENCE.md), [huấn luyện và kiểm thử](TRAINING.md) hoặc [xử lý lỗi](TROUBLESHOOTING.md).

Trên Windows, có thể dùng trực tiếp interpreter của venv:

```powershell
py -3.11 -m venv .venv
$Python = ".\.venv\Scripts\python.exe"
& $Python -m pip install ".[cnn]"
New-Item -ItemType Directory -Force artifacts/runs | Out-Null
& $Python -B scripts/flow_cnn.py inspect --profile flow-cnn-n20-t10
& $Python -B scripts/flow_cnn.py sanity --checkpoint artifacts/runs/quickstart-cnn
& $Python -B examples/create_loopback_fixture.py --run-name quickstart-fixture
& $Python -B scripts/run_demo.py train --dataset artifacts/runs/quickstart-fixture/artifacts/runs/dataset --output artifacts/runs/quickstart-central --epochs 1 --batch-size 64
```

Đặt checkout trên ổ còn ít nhất 1536 MiB trống cho fixture. Các lệnh ghi vào `artifacts/runs/` của checkout theo guard hiện tại. Extra `cnn` dùng Python 3.11 và các bản TensorFlow, Keras, NumPy, h5py đã pin trong `pyproject.toml`. Dùng [hướng dẫn Docker](OPENSWARM_INTEGRATION.md) để thử hai client.
