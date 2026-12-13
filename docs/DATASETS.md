# Nguồn dữ liệu và cách gán nhãn

| Nguồn | Input | Nhãn |
|---|---|---|
| [Edge-IIoTset](https://doi.org/10.21227/mbc1-1h68) · [Bài báo](https://doi.org/10.1109/ACCESS.2022.3165809) | Cặp PCAP và CSV, traffic sensor Normal và HTTP, TCP SYN, ICMP | Đối chiếu nội dung và thời gian từ CSV, cách ly cửa sổ không đạt witness |
| [CICIoMT2024](https://www.unb.ca/cic/datasets/iomt-dataset-2024.html) | PCAP MQTT Benign, Connect Flood và Publish Flood | Policy theo scenario và capture đã duyệt |

Lấy dữ liệu từ nhà phát hành. Lưu version hoặc nhận dạng bản tải, tên file logic, kích thước, SHA-256 và quyền sử dụng cùng manifest riêng. Nhãn nghiên cứu dựa vào publisher và policy, chưa có kiểm chứng ground truth độc lập ở từng packet.

Chuẩn bị `data/raw/` hoặc raw root do launcher hỗ trợ, lưu output ở run root mới. Đối chiếu [cấu trúc dữ liệu](../data/README.md). Corpus cuối có 11 capture. Các profile lịch sử có thể tham chiếu input ngoài phạm vi này. Xác nhận riêng quyền chia sẻ raw và dữ liệu dẫn xuất. Repo chỉ cung cấp pipeline.
