# Kết quả nghiên cứu

Năm phương pháp dùng chung checkpoint khởi tạo trên hai EC2 ARM64. Kiểm soát chất lượng giữ lại 3.065.226 trong số 5.529.175 tensor ứng viên. Training có 2.243.593 mẫu trước cân bằng và 731.800 mẫu sau cân bằng. Validation có 439.491 mẫu, Final Test có 382.142 mẫu. Ngưỡng phân loại là 0,5.

## Cách đọc chỉ số

Trong ma trận nhầm lẫn, TP là tấn công được phát hiện, FP là lưu lượng bình thường bị cảnh báo, FN là tấn công bị bỏ sót và TN là lưu lượng bình thường được nhận đúng.

| Chỉ số | Cách đọc |
|---|---|
| Accuracy | Tỷ lệ dự đoán đúng trên tất cả mẫu |
| Precision | Trong các cảnh báo DDoS, bao nhiêu là tấn công thật `TP / (TP + FP)` |
| Recall | Trong các tấn công thật, bao nhiêu được phát hiện `TP / (TP + FN)` |
| F1-score | Trung bình điều hòa của Precision và Recall |
| Balanced Accuracy | Trung bình của Recall lớp DDoS và tỷ lệ nhận đúng lớp Normal |
| FPR | Trong lưu lượng bình thường, bao nhiêu bị cảnh báo sai `FP / (FP + TN)` |

Accuracy phụ thuộc tỷ lệ các lớp. F1 tóm tắt phát hiện và độ chính xác của cảnh báo ở mức tổng hợp, nên một loại tấn công ít mẫu vẫn có thể bị bỏ sót nhiều. Đọc thêm ma trận nhầm lẫn, Recall theo loại tấn công và FPR theo nguồn lưu lượng.

## Validation

| Phương pháp | Accuracy | Precision | Recall | F1 | Balanced accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Centralized Learning | 97.8712% | 99.2752% | 98.1077% | 98.6880% | 97.4645% | 3.1787% |
| Local Learning A | 94.1935% | 95.5701% | 97.3999% | 96.4763% | 88.6817% | 20.0364% |
| Local Learning B | 96.2434% | 99.1804% | 96.1918% | 97.6633% | 96.3321% | 3.5277% |
| Swarm IID | 96.7883% | 98.9860% | 97.0589% | 98.0130% | 96.3232% | 4.4124% |
| Swarm Non-IID | 96.5214% | 98.9961% | 96.7185% | 97.8440% | 96.1827% | 4.3530% |

| Phương pháp | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| Centralized Learning | 78249 | 2569 | 6787 | 351886 |
| Local Learning A | 64625 | 16193 | 9326 | 349347 |
| Local Learning B | 77967 | 2851 | 13659 | 345014 |
| Swarm IID | 77252 | 3566 | 10549 | 348124 |
| Swarm Non-IID | 77300 | 3518 | 11770 | 346903 |

## Final Test

| Phương pháp | Accuracy | Precision | Recall | F1 | Balanced accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Centralized Learning | 99.1686% | 99.9933% | 99.0550% | 99.5220% | 99.5047% | 0.0456% |
| Local Learning A | 99.1550% | 99.9949% | 99.0379% | 99.5141% | 99.5014% | 0.0352% |
| Local Learning B | 97.0022% | 99.9947% | 96.5738% | 98.2545% | 98.2693% | 0.0352% |
| Swarm IID | 98.6246% | 99.9948% | 98.4308% | 99.2067% | 99.1978% | 0.0352% |
| Swarm Non-IID | 97.9701% | 99.9948% | 97.6817% | 98.8247% | 98.8233% | 0.0352% |

| Phương pháp | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| Centralized Learning | 48251 | 22 | 3155 | 330714 |
| Local Learning A | 48256 | 17 | 3212 | 330657 |
| Local Learning B | 48256 | 17 | 11439 | 322430 |
| Swarm IID | 48256 | 17 | 5239 | 328630 |
| Swarm Non-IID | 48256 | 17 | 7740 | 326129 |

## Recall theo loại tấn công trên Validation

| Họ tấn công | Số mẫu | Centralized Learning | Local Learning A | Local Learning B | Swarm IID | Swarm Non-IID |
| --- | --- | --- | --- | --- | --- | --- |
| HTTP Flood | 4565 | 94.6769% | 95.3341% | 49.5728% | 80.4600% | 59.9124% |
| ICMP Flood | 239 | 99.5816% | 100.0000% | 99.1632% | 100.0000% | 100.0000% |
| TCP SYN Flood | 148756 | 99.2289% | 99.1926% | 98.0801% | 99.0152% | 98.8767% |
| MQTT Connect Flood | 198823 | 97.3685% | 96.1876% | 95.9150% | 96.0714% | 96.0462% |
| MQTT Publish Flood | 6290 | 97.3927% | 94.7218% | 94.0064% | 93.9428% | 93.5135% |

## Recall theo loại tấn công trên Final Test

| Họ tấn công | Số mẫu | Centralized Learning | Local Learning A | Local Learning B | Swarm IID | Swarm Non-IID |
| --- | --- | --- | --- | --- | --- | --- |
| HTTP Flood | 10148 | 93.9003% | 94.4915% | 47.4478% | 80.2818% | 59.6965% |
| TCP SYN Flood | 323721 | 99.2166% | 99.1805% | 98.1138% | 98.9998% | 98.8725% |

## FPR Validation theo nguồn lưu lượng Normal

| Phương pháp | Edge Normal FPR | MQTT Benign FPR |
| --- | --- | --- |
| Centralized Learning | 0.0448% | 7.5078% |
| Local Learning A | 0.0427% | 47.6545% |
| Local Learning B | 0.0427% | 8.3417% |
| Swarm IID | 0.0427% | 10.4485% |
| Swarm Non-IID | 0.0427% | 10.3070% |

## Hiệu năng quan sát

| Phương pháp | Training wall (s) | Fit CPU (s) | Peak train process RSS (MiB) | Test inference (s) | Throughput (tensors/s) |
| --- | --- | --- | --- | --- | --- |
| Centralized Learning | 339.49 | 339.43 | 1300.37 | 25.55 | 14953.98 |
| Local Learning A | 150.10 | 150.07 | 852.05 | 24.78 | 15422.59 |
| Local Learning B | 150.90 | 150.89 | 852.53 | 25.73 | 14852.24 |
| Swarm IID | 296.91 | 329.74 | 821.23 | 25.55 | 14954.58 |
| Swarm Non-IID | 323.56 | 338.32 | 904.67 | 25.62 | 14917.82 |

Thời gian baseline đo riêng bước fit. Thời gian Swarm tính từ lúc controller bắt đầu đến khi kết quả được ghi bền vững. CPU time của Swarm cộng thời gian CPU của hai client trong bước fit. Peak RSS là mức RAM thường trú lớn nhất trong hai tiến trình client. Throughput tính theo tensor đã tiền xử lý mỗi giây. Bộ đếm HTTP body ghi 3.232.000 byte gửi và 97.996.300 byte nhận cho Swarm IID, 3.232.000 byte gửi và 123.022.290 byte nhận cho Swarm Non-IID. Mỗi mô hình chứa 8.964 byte trọng số float32.

## Kiểm chứng hệ thống phân tán

Mỗi chế độ hoàn thành 108 vòng, 216 lượt đóng góp, 216 ACK và 216 biên nhận hoàn thành. Tính lại Weighted FedAvg trên 216 vòng cho sai số tuyệt đối tối đa 0,0. Checkpoint cuối của hai client có cùng checksum trong từng chế độ. Kiểm chứng native đạt 9/9 tình huống lỗi đã định trước.

## Nhận xét

- Centralized Learning có F1 cao nhất trên cả hai tập. Local Learning A gần mô hình tập trung trên Final Test nhưng cảnh báo sai nhiều trên MQTT Normal ở Validation. Local Learning B có FPR Validation thấp hơn A nhưng bỏ sót nhiều HTTP Flood hơn.
- Swarm IID có F1 cao hơn Swarm Non-IID trên hai tập và phát hiện HTTP Flood tốt hơn trong cấu hình đã thử. Centralized Learning và Local Learning A vẫn có Recall HTTP cao hơn cả hai cấu hình Swarm. Trên MQTT Normal của Validation, cả hai Swarm cảnh báo sai nhiều hơn Centralized Learning và Local Learning B.
- Thời gian thực của bước fit ở các baseline và thời gian từ điều phối tới ghi kết quả bền vững ở Swarm khác phạm vi. So sánh throughput theo tensor đã tiền xử lý. Bộ đếm HTTP body của client đo một phần chi phí trao đổi trên mạng.

## Phạm vi và giới hạn

Final Test giữ riêng nhóm kết nối trong cùng capture và gồm Normal (48.273), HTTP Flood (10.148) và TCP SYN Flood (323.721). MQTT và ICMP chỉ có kết quả Validation. Chưa có baseline Local Learning tương ứng cho Non-IID. Hai chế độ Swarm chưa đạt toàn bộ mục tiêu chất lượng trên Validation. Hiệu năng được đo trên EC2 ARM64. Chưa có phép đo trên board IoT vật lý hoặc trên đường xử lý mạng đầu-cuối.
