# CNN và hợp đồng đặc trưng

Profile `flow-cnn-n20-t10` dùng architecture descriptor `flow-cnn/1.0.0`. Normal = 0, DDoS = 1. [Implementation](../src/nids_ml/models/flow_cnn.py)

```mermaid
flowchart LR
 X["20 × 11 × 1"] --> C["Conv2D 64 · 3 × 11"]
 C --> R["ReLU · 18 × 1 × 64"]
 R --> P["GlobalMaxPooling · 64"]
 P --> F["Flatten · 64"]
 F --> Y["Dense 1 · sigmoid"]
```

Conv2D stride 1, padding valid và bias có 2.176 tham số. Dense có 65. Tổng 2.241 tham số, tương đương 8.964 B raw float32. Tensor order gồm convolution kernel, convolution bias, dense kernel và dense bias. Xem [contract IUTFW](../src/nids_ml/adapters/swarm/contract.py) cho tên tensor và metadata.

Thứ tự đặc trưng gồm Time, Packet Length, Higher Protocol, IP Flags, Protocols, TCP Length, TCP Ack, TCP Flags, TCP Window Size, UDP Length, ICMP Type. Mẫu số tương ứng là `10, 65536, 4294967296, 65536, 4096, 65536, 4294967296, 65536, 65536, 65536, 256`. Time tính từ anchor theo giây. Protocol stack dùng bit cố định theo token. Kiểm nominal bounds trước khi chia, sau đó lưu theo dtype đã khóa. [Feature code](../src/nids_ml/flows/features.py)

Checkpoint standalone có manifest và raw weights. IUTFW thêm danh tính transfer. Ngưỡng nghiên cứu là 0,5. Số tham số nhỏ phù hợp định hướng edge, còn số đo bộ nhớ và độ trễ đến từ EC2 ARM64.
