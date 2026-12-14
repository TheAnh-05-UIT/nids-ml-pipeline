# Dataset và nhãn

Nghiên cứu dùng Edge-IIoTset và phần MQTT của CICIoMT2024. Hai nguồn cần quy trình gán nhãn riêng. Tải dữ liệu từ nguồn phát hành và giữ thông tin phiên bản để có thể đối chiếu sau khi xử lý.

| Nguồn | Dữ liệu đầu vào | Cách gán nhãn |
|---|---|---|
| [Edge-IIoTset](https://doi.org/10.21227/mbc1-1h68) · [Bài báo](https://doi.org/10.1109/ACCESS.2022.3165809) | Cặp PCAP và CSV của lưu lượng bình thường và các tấn công HTTP, TCP SYN, ICMP | So khớp nội dung và thời điểm với bản ghi CSV. Cách ly trường hợp không đủ căn cứ |
| [CICIoMT2024](https://www.unb.ca/cic/datasets/iomt-dataset-2024.html) | PCAP MQTT Benign, Connect Flood và Publish Flood | Áp dụng quy tắc gán nhãn theo kịch bản và bản ghi đã khai báo |

Lấy dữ liệu từ nhà phát hành. Ghi phiên bản, tên tệp, kích thước, SHA-256 và điều kiện sử dụng trong manifest. Nhãn nghiên cứu dựa vào nhà phát hành và quy tắc gán nhãn. Chưa có kiểm chứng độc lập nhãn ở từng gói tin.

Chuẩn bị `data/raw/` hoặc thư mục dữ liệu đầu vào do launcher hỗ trợ và chọn thư mục kết quả mới. Nghiên cứu cuối dùng 11 bản ghi lưu lượng. Một số cấu hình mẫu có thể liệt kê thêm nguồn ngoài phạm vi đó. Xác nhận riêng quyền chia sẻ dữ liệu gốc và các tensor dẫn xuất. Xem [cấu trúc thư mục dữ liệu](../data/README.md) và [quy trình tiền xử lý](DATA_PREPROCESSING.md).
