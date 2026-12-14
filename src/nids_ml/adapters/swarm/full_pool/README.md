# Job training theo catalog

Tài liệu này ghi lại cấu hình của một pilot với bốn loại tấn công. Dữ liệu gồm Edge-IIoTset TCP và ICMP, CICIoMT2024 MQTT Connect Flood và Publish Flood, cùng Normal. Model phân loại hai lớp. Bộ dữ liệu pilot thiếu HTTP và UDP, nên bootstrap ghi nhận lựa chọn đó qua `--allow-incomplete-families`. Mỗi job mới dùng định danh và trọng số khởi tạo mới.

## Dữ liệu và lịch training

Lệnh `scripts/run_full_swarm.py plan` tạo tham chiếu gọn từ catalog Edge đã gán nhãn và catalog MQTT chia theo thời gian. Plan giữ cách chia tập và phân bổ cho client trong từng catalog. Script loại tấn công ngoài DDoS và tensor trùng giữa hai catalog. Các mẫu giữ riêng để đánh giá vẫn nằm ngoài Training.

Mỗi tham chiếu dùng chín byte và trỏ về SQLite cùng HDF5 hiện có. Mỗi mẫu hợp lệ chỉ xuất hiện một lần trong một lượt qua tập dữ liệu, trên đúng client được giao. Plan chia đủ round để giữ giới hạn 4.096 mẫu trên mỗi client mỗi round và giữ cả phần dư. Mỗi round có cả hai nhãn. Weighted FedAvg dùng số mẫu thực tế của từng client. Shard được sắp theo seed và các hàng được xáo trộn trong round. Một round có thể chỉ chứa một phần các loại tấn công.

Profile này hỗ trợ tối đa 4.096 round và mười lượt qua tập dữ liệu. Các lệnh pilot cũ vẫn giới hạn hai round. Controller dùng lịch đã kiểm tra và số receipt theo cấu hình, đồng thời tái sử dụng logic SWOP. Khi trạng thái upload chưa rõ, kiểm tra log và trạng thái job trước khi xử lý. Runtime lưu lại evidence khi job lỗi. Việc chạy lại cần phiên mới.

Validation chạy sau mỗi lượt hoàn chỉnh. Test là bước riêng với checkpoint đã cố định và cờ `--evaluate-test-approved`. Ngưỡng mặc định là 0.5. Có thể kiểm tra checksum file Test trong preflight để xác minh tính toàn vẹn. Việc chọn ngưỡng và tối ưu model dùng dữ liệu ngoài Test.

Client 0 đánh giá phần giữ riêng dùng chung. Mỗi client đánh giá các hàng Edge do mình quản lý. `aggregate-evaluation` cộng Confusion Matrix của các phần tách biệt và tính Loss theo số mẫu khi checkpoint, ngưỡng, plan và split trùng khớp. Lệnh kiểm tra số mẫu theo client, toàn tập và loại tấn công. Tính F1 từ Confusion Matrix tổng.

Edge dùng nhãn `DATASET_PROVIDED_MAPPED`. MQTT dùng `DATASET_PROVIDED_SCENARIO`, tức nhãn theo kịch bản capture có thể bao gồm lưu lượng nền. Phạm vi đánh giá dựa trên nhãn từ nguồn và không có xác minh độc lập ở từng packet. Edge giữ riêng nhóm kết nối, còn MQTT giữ riêng theo thời gian. Muốn đánh giá khả năng áp dụng sang capture mới cần một thiết kế đánh giá riêng.

## Chuẩn bị plan trên máy có đủ catalog

Đoạn Bash dưới đây là quy trình của pilot. Đặt `NIDS_REPO` thành đường dẫn tuyệt đối tới checkout trên máy có cả hai catalog hoàn chỉnh. Bước `git pull --ff-only` cập nhật checkout theo `origin/main`; chỉ dùng nếu đó là revision mà bạn muốn chuẩn bị. Kiểm tra quyền dùng Docker và điều kiện máy trước khi chạy.

```bash
(
  set -euo pipefail
  cd "$NIDS_REPO"
  git pull --ff-only origin main
  PIN="$(git rev-parse HEAD)"
  test -z "$(git status --porcelain -- src scripts pyproject.toml)"
  python3 -B scripts/run_full_swarm.py --help
  sudo -v
  python3 -u -B scripts/prepare_full_plan.py preflight --expected-commit "$PIN"
  python3 -u -B scripts/prepare_full_plan.py run --expected-commit "$PIN" --passes 1 --execute-approved
)
```

Bước này chỉ tạo plan. Script đối chiếu checksum của hai index, cần 6 GiB RAM khả dụng, dành 1 GiB đĩa và tối đa 64 MiB cho kết quả. Container dùng TensorFlow ARM64 image đã ghim, cách ly mạng, có tmpfs 3 GiB và giới hạn RAM 4 GiB. Script kiểm tra file runtime trước và sau khi tạo plan, chép ba file kết quả kèm SHA và fsync, rồi xóa SQLite tạm của lần chạy khi thành công.

Lệnh in `evidence_directory`. Đọc `plan.log`, xác nhận `exit-code.txt` chứa 0 và `publication.json` ghi `PASS_COMPACT_FULL_PLAN_PERSISTED_SHA`. Kiểm tra số mẫu sau deduplication và các nguồn cần có trong `evidence_directory/plan` trước khi đặt file lên mỗi máy hoặc bootstrap.

Kiểm tra đĩa và RAM trên máy đích trước khi chuyển file. Nếu dung lượng hạn chế, chuyển manifest, file tham chiếu nhỏ và các shard còn thiếu. Có thể dùng tmpfs riêng khi đủ RAM và giữ bản gốc trên đĩa vì tmpfs mất khi khởi động lại. Trên môi trường đích, xác minh `inspect --client 1 --source SHA=PATH` trước khi training.

## Các lệnh sau khi chuẩn bị dữ liệu

```bash
python3 -B scripts/run_full_swarm.py inspect --help
python3 -B scripts/run_full_swarm.py bootstrap --help
python3 -B scripts/run_full_swarm.py client --help
python3 -B scripts/run_full_swarm.py controller --help
python3 -B scripts/run_full_swarm.py verify --help
python3 -B scripts/run_full_swarm.py evaluate --help
python3 -B scripts/run_full_swarm.py aggregate-evaluation --help
```

Các vai trò dùng mạng mặc định chạy dry-run. Cần `--execute-approved` để chạy thực tế. Dùng endpoint, SN epoch và bootstrap của phiên mới. `verify` tính lại Weighted FedAvg ở từng round, kiểm tra đoạn tham chiếu mẫu, điểm đồng bộ và checksum tensor của checkpoint cuối.

Kiểm chứng local của profile này dùng fixture tổng hợp và TCP loopback 12 round qua ba lượt dữ liệu. Xem [kết quả nghiên cứu](../../../../../docs/RESEARCH_RESULTS.md) để biết phạm vi thực nghiệm EC2 ARM64.
