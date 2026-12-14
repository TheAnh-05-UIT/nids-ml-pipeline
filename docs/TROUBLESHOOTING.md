# Xử lý lỗi NIDS

Bắt đầu từ bước lỗi đầu tiên. Khi báo lỗi, ghi lại lệnh đã chạy, exit code, phiên bản Python và đường dẫn đến log. Dùng bảng sau để xác định cần kiểm tra môi trường, dữ liệu hay cấu hình.

| Triệu chứng | Việc cần kiểm tra |
|---|---|
| `ModuleNotFoundError` hoặc không cài được TensorFlow | Kiểm tra Python 3.11 và dùng interpreter của `.venv`. Cài nhóm `cnn` như [Chạy nhanh](QUICKSTART.md) |
| Đường dẫn kết quả đã tồn tại | Tạo tên phiên mới. Các bước liên tiếp phải dùng cùng tên phiên để tìm đúng dữ liệu |
| TShark thiếu hoặc PCAP bị từ chối | Kiểm tra đường dẫn executable, SHA-256 và phiên bản nguồn. Xem [tiền xử lý](DATA_PREPROCESSING.md) |
| Gán nhãn Edge lỗi | Đối chiếu đúng cặp PCAP/CSV. Kiểm trường đối chiếu nội dung, thời gian và các trường hợp bị cách ly trong manifest |
| HDF5 hoặc kích thước tensor không khớp | Kiểm tra checksum, thứ tự đặc trưng, kiểu float32, kích thước `20 × 11 × 1` và cấu hình chuẩn hóa |
| Không nạp được checkpoint | Kiểm đúng định dạng của lệnh đã lưu checkpoint. Xem [Suy luận](INFERENCE.md) |
| Vòng Swarm bị timeout | Kiểm phiên SN, hai SL, controller, nhật ký và biên nhận. Xem [Tích hợp OpenSwarm](OPENSWARM_INTEGRATION.md) |
| Vượt bộ nhớ khi chạy toàn bộ unittest | Tách module bằng `python -B tests/run_isolated.py` như [Huấn luyện và kiểm thử](TRAINING.md) |

Khi báo lỗi, ghi lại lệnh, phiên bản Python, hệ điều hành, exit code và dòng lỗi đầu tiên. Giữ dữ liệu riêng, token và thông tin đăng nhập ngoài log chia sẻ.
