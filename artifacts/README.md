# Kết quả và checkpoint

Dùng thư mục này để lưu manifest và kết quả tạo trong môi trường local. Các artifact nghiên cứu có nguồn và checksum riêng. Xem [tái lập nghiên cứu](../docs/REPRODUCIBILITY.md) để biết đầu vào cần chuẩn bị.

- `manifests/`: metadata thực tế theo dataset/artifact contracts khi đã có dữ liệu.
- `runs/<run_id>/`: model, checkpoint, preprocessing artifacts, metrics và predictions
  của một lần chạy. Run ID mới cho lần chạy mới, không ghi đè thí nghiệm đã có.

`COMPLETE.json` liệt kê checksum của báo cáo trong các lần khảo sát dữ liệu. Đối chiếu thêm nguồn và phạm vi thống kê khi dùng kết quả. Đường dẫn mặc định lấy từ [`configs/workspace.json`](../configs/workspace.json). Git bỏ qua output và manifest runtime.
