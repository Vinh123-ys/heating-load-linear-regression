# heating-load-linear-regression
# Dự đoán tải sưởi ấm của công trình mô phỏng bằng hồi quy tuyến tính

*Predicting the Heating Load of Simulated Buildings Using Linear Regression*

Đồ án cơ sở ngành, Khoa Công nghệ thông tin, Trường Đại học Nha Trang.
Mã đề tài: ML10, nhóm Hồi quy. Giảng viên hướng dẫn: Mai Cường Thọ.

## 1. Giới thiệu

Dự đoán tải sưởi ấm (**Y1, Heating Load**) của công trình từ 8 tham số thiết kế (X1 đến X8) bằng **Linear Regression**, đối chứng với **Ridge Regression**.

- Dữ liệu: [Energy Efficiency (UCI)](https://archive.ics.uci.edu/dataset/242/energy+efficiency), gồm 768 trường hợp mô phỏng.
- Phạm vi: chỉ dự đoán Y1, **không dùng Y2 (Cooling Load) làm đặc trưng**, không ước tính mức tiêu thụ đo thực tế.

## 2. Cấu trúc thư mục

```
├── Data/
│   └── ENB2012_data.xlsx      # Dữ liệu gốc
├── SRC/
│   ├── check_data.py          # Kiểm tra đọc dữ liệu
│   ├── explore_data.py        # Khám phá dữ liệu, ma trận tương quan
│   └── train_models.py        # Huấn luyện, đánh giá, demo
├── Report/                    # Kết quả: hình và bảng chỉ số
└── requirements.txt
```

## 3. Cài đặt và chạy

Yêu cầu Python 3.10 trở lên.

```bash
pip install -r requirements.txt
python SRC/explore_data.py     # khám phá dữ liệu
python SRC/train_models.py     # huấn luyện và đánh giá
```

Khi chạy, các cửa sổ hình sẽ hiện ra. Đóng từng cửa sổ để chương trình chạy tiếp.

## 4. Phương pháp

1. Chỉ giữ X1 đến X8 làm đặc trưng, Y1 làm biến đích.
2. Mã hóa One-Hot cho X6 (orientation) và X8 (glazing area distribution).
3. Chia dữ liệu 70/15/15 (train/validation/test), `random_state=42`.
4. Chuẩn hóa bằng `StandardScaler`, chỉ fit trên tập train.
5. Huấn luyện Linear Regression và Ridge. Chọn alpha cho Ridge bằng RMSE trên tập validation (alpha tốt nhất = 1).
6. Đánh giá trên tập test bằng MAE, RMSE, R².

## 5. Kết quả trên tập test (116 mẫu)

| Mô hình | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 1.9361 | 2.6624 | 0.9276 |
| Ridge (alpha=1) | 1.9393 | 2.6689 | 0.9273 |

- Hai mô hình có độ chính xác tương đương. Ridge làm các hệ số của nhóm X1, X2, X4, X5 (tương quan rất mạnh với nhau) ổn định hơn.
- Biểu đồ: `Report/actual_vs_predicted.png`, `Report/residuals.png`, `Report/correlation_matrix.png`.

## 6. Demo

Cấu hình thiết kế: X1 = 0.90, X2 = 563.5, X3 = 318.5, X4 = 122.5, X5 = 7.0, X6 = 3, X7 = 0.25, X8 = 2.

| | Y1 dự đoán |
|---|---|
| Linear Regression | 30.86 |
| Ridge | 30.89 |
| Giá trị mô phỏng trong dữ liệu | 33.27 |

## 7. Ưu điểm

- **Độ chính xác tốt:** R² ≈ 0.93 trên tập test, sai số trung bình (MAE) khoảng 1.9 trên thang Y1 từ 6 đến 43. RMSE chỉ bằng khoảng 26% độ lệch chuẩn của Y1 (10.09).
- **Đơn giản, dễ diễn giải:** mỗi hệ số hồi quy cho biết ảnh hưởng của một đặc trưng đến Y1. Kết quả phù hợp với phân tích dữ liệu: hình dạng nhà (X1 đến X5) ảnh hưởng mạnh, hướng nhà (X6) gần như không ảnh hưởng.
- **Huấn luyện và dự đoán nhanh:** chạy trong vài giây, không cần phần cứng mạnh.
- **Quy trình đúng chuẩn:** không dùng Y2 làm đặc trưng, chia dữ liệu độc lập, chọn alpha bằng validation, chuẩn hóa chỉ fit trên tập train nên tránh rò rỉ thông tin.
- **Ridge xử lý đa cộng tuyến:** độ chính xác tương đương Linear Regression nhưng các hệ số của nhóm X1, X2, X4, X5 ổn định hơn (ví dụ X1 từ -6.91 xuống -5.57).

## 8. Hạn chế

- Dữ liệu hoàn toàn do mô phỏng, chỉ gồm 12 hình dạng nhà cơ bản, nên kết quả không đại diện cho công trình thực.
- Phần dư cho thấy quan hệ giữa đặc trưng và Y1 không hoàn toàn tuyến tính.
- Tập validation và test nhỏ nên chỉ số có thể dao động theo cách chia dữ liệu.