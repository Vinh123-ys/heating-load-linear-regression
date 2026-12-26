# Dự đoán tải sưởi ấm của công trình mô phỏng bằng hồi quy tuyến tính

*Predicting the Heating Load of Simulated Buildings Using Linear Regression*

Đồ án cơ sở ngành, Khoa Công nghệ thông tin, Trường Đại học Nha Trang.
Mã đề tài: ML10, nhóm Hồi quy. Giảng viên hướng dẫn: Mai Cường Thọ.
Sinh viên thực hiện: [Họ và tên – MSSV – Lớp]

## 1. Giới thiệu

Dự đoán tải sưởi ấm (**Y1, Heating Load**) của công trình từ 8 tham số thiết kế (X1 đến X8) bằng **Linear Regression**, đối chứng với **Ridge Regression**.

- Dữ liệu: [Energy Efficiency (UCI)](https://archive.ics.uci.edu/dataset/242/energy+efficiency), gồm 768 trường hợp mô phỏng.
- Phạm vi: chỉ dự đoán Y1, **không dùng Y2 (Cooling Load) làm đặc trưng**, không ước tính mức tiêu thụ đo thực tế.
- Ngoài thư viện scikit-learn, đồ án **tự cài đặt** Normal Equation, Gradient Descent và Ridge bằng numpy, rồi đối chiếu với scikit-learn.

## 2. Cấu trúc thư mục

```
├── Data/
│   └── ENB2012_data.xlsx            # Dữ liệu gốc
├── SRC/
│   ├── check_data.py                # Kiểm tra đọc dữ liệu (768 x 10)
│   ├── explore_data.py              # Khám phá dữ liệu, ma trận tương quan
│   ├── train_models.py              # Huấn luyện bằng scikit-learn, đánh giá, demo
│   ├── algorithms_from_scratch.py   # Kiểm chứng thuật toán tự cài đặt, hạng của X
│   ├── preprocessing.py             # One-Hot, chia train/val/test, chuẩn hóa tự cài đặt
│   ├── models.py                    # LinearModel: Linear/Ridge, Normal Equation/Gradient Descent
│   ├── metrics.py                   # MAE, RMSE, R2 tự cài đặt
│   ├── experiments.py               # Thí nghiệm: tốc độ học, đường đi Ridge, tổng quát hóa
│   ├── test_models.py               # Kiểm thử đối chiếu với scikit-learn
│   └── App.py                       # Ứng dụng demo Streamlit
├── Report/                          # Hình và bảng kết quả
└── requirements.txt
```

## 3. Cài đặt và chạy

### 3.1. Yêu cầu

- Python 3.10 trở lên (đồ án phát triển trên Python 3.14). Tải tại [python.org](https://www.python.org/downloads/); khi cài trên Windows nhớ tick **Add Python to PATH**.
- Git (để tải mã nguồn), tải tại [git-scm.com](https://git-scm.com/).

### 3.2. Tải mã nguồn

```bash
git clone https://github.com/Vinh123-ys/heating-load-linear-regression.git
cd heating-load-linear-regression
```

### 3.3. Tạo môi trường ảo (khuyên dùng)

Windows (PowerShell hoặc CMD):

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS hoặc Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Khi thành công, dòng lệnh có chữ `(.venv)` ở đầu. Nếu dùng PyCharm, môi trường ảo được tạo sẵn khi mở project và Terminal tự kích hoạt.

### 3.4. Cài thư viện

Cách 1: cài tất cả bằng một lệnh.

```bash
pip install -r requirements.txt
```

Cách 2: cài từng thư viện (nếu chưa có `requirements.txt`).

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl streamlit
```

| Thư viện | Dùng để làm gì |
|---|---|
| `pandas` | Đọc dữ liệu Excel, bảng dữ liệu, mã hóa One-Hot |
| `openpyxl` | Cho pandas đọc được file `.xlsx` |
| `numpy` | Tính toán số, cài đặt thuật toán |
| `matplotlib` | Vẽ ma trận tương quan, biểu đồ thực tế–dự đoán, phần dư |
| `scikit-learn` | Chia dữ liệu, chuẩn hóa, mô hình đối chiếu, kiểm thử |
| `streamlit` | Ứng dụng demo `SRC/App.py` (chỉ cần nếu chạy ứng dụng) |

Kiểm tra cài đặt thành công:

```bash
python -c "import pandas, numpy, matplotlib, sklearn, openpyxl; print('OK')"
```

Nếu in ra `OK` là đủ thư viện. Nếu báo `ModuleNotFoundError: No module named '...'`, chạy `pip install` cho đúng thư viện được nhắc (lưu ý `scikit-learn` được import với tên `sklearn`).

### 3.5. Chạy chương trình

Chạy các lệnh từ thư mục gốc của project.

| Mục đích | Lệnh |
|---|---|
| Kiểm tra dữ liệu | `python SRC/check_data.py` |
| Khám phá dữ liệu, ma trận tương quan | `python SRC/explore_data.py` |
| Huấn luyện và đánh giá (kết quả chính) | `python SRC/train_models.py` |
| Kiểm chứng thuật toán tự cài đặt | `python SRC/algorithms_from_scratch.py` |
| Chạy các thí nghiệm (lưu vào `Report/`) | `python SRC/experiments.py` |
| Kiểm thử (phải thấy 15/15 đạt) | `python SRC/test_models.py` |
| Ứng dụng demo | `streamlit run SRC/App.py` |

Lưu ý: `explore_data.py`, `train_models.py` và `algorithms_from_scratch.py` mở cửa sổ hình; đóng từng cửa sổ để chương trình chạy tiếp. Tab "Thí nghiệm" của ứng dụng cần chạy `experiments.py` trước.

## 4. Phương pháp

1. Chỉ giữ X1 đến X8 làm đặc trưng, Y1 làm biến đích (có `assert` không để Y2 và Y1 lọt vào X).
2. Mã hóa One-Hot cho X6 (orientation) và X8 (glazing area distribution), `drop_first=True`, thu được 14 đặc trưng.
3. Chia dữ liệu 70/15/15 (train/validation/test), `random_state=42`: 537/115/116 mẫu.
4. Chuẩn hóa bằng `StandardScaler`, chỉ fit trên tập train.
5. Huấn luyện Linear Regression và Ridge. Chọn alpha cho Ridge bằng RMSE trên tập validation (alpha tốt nhất = 1).
6. Đánh giá trên tập test bằng MAE, RMSE, R². Tập test chỉ dùng để báo cáo, kể cả khi vẽ biểu đồ.

## 5. Kết quả

### 5.1. Trên tập test (116 mẫu)

| Mô hình | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 1.9361 | 2.6624 | 0.9276 |
| Ridge (alpha=1) | 1.9393 | 2.6689 | 0.9273 |

- Y1 trong dữ liệu có độ lệch chuẩn 10.09, nên RMSE 2.66 bằng khoảng 26% mốc này.
- Hai mô hình có độ chính xác tương đương khi chia ngẫu nhiên.
- Biểu đồ (vẽ cả hai mô hình): `Report/actual_vs_predicted.png`, `Report/residuals.png`, `Report/correlation_matrix.png`.

### 5.2. Phát hiện về dữ liệu

- X2 = X3 + 2·X4 đúng trên cả 768 mẫu, nên ma trận đặc trưng (14 cột) chỉ có **hạng 13**. Số điều kiện của XᵀX khoảng 6.9e15, còn của XᵀX + αI (α=1) khoảng 1991.
- Hệ quả: hệ số Linear Regression không duy nhất (nghiệm chuẩn nhỏ nhất), nên không diễn giải riêng từng hệ số X1 đến X4. Ridge cho nghiệm duy nhất, ổn định.

### 5.3. Thuật toán tự cài đặt so với scikit-learn

| So sánh | Sai khác lớn nhất |
|---|---|
| Normal Equation tự cài và `LinearRegression` | 3.1e-14 |
| Gradient Descent và Normal Equation | 4.7e-8 |
| Ridge tự cài và `Ridge` của scikit-learn | 2.9e-12 |

Gradient Descent (dữ liệu đã chuẩn hóa): hội tụ tốt với tốc độ học từ 0.05 đến 0.2, phân kỳ từ 0.5 trở lên, và không hội tụ nổi trong 100 000 vòng nếu không chuẩn hóa.

### 5.4. Khả năng tổng quát hóa

Bộ dữ liệu chỉ có 12 hình dạng nhà. So sánh hai cách đánh giá (chỉ số ngoài mẫu):

| Cách chia | Mô hình | MAE | RMSE | R² |
|---|---|---|---|---|
| 5-fold ngẫu nhiên | Linear Regression | 2.0336 | 2.8201 | 0.9218 |
| 5-fold ngẫu nhiên | Ridge (alpha=1) | 2.0405 | 2.8222 | 0.9217 |
| Bỏ từng hình dạng (12 fold) | Linear Regression | 3.4731 | 4.7229 | 0.7806 |
| Bỏ từng hình dạng (12 fold) | Ridge (alpha=1) | 3.1158 | 4.2008 | 0.8264 |

Khi dự đoán hình dạng nhà chưa từng thấy, chất lượng giảm rõ, và Ridge tốt hơn Linear Regression.

## 6. Demo

Cấu hình thiết kế: X1 = 0.90, X2 = 563.5, X3 = 318.5, X4 = 122.5, X5 = 7.0, X6 = 3, X7 = 0.25, X8 = 2.

| | Y1 |
|---|---|
| Linear Regression dự đoán | 30.86 |
| Ridge dự đoán | 30.89 |
| Giá trị mô phỏng trong dữ liệu | 33.27 |

Lưu ý: dòng dữ liệu này thuộc tập train, nên sai số của demo (khoảng 2.4) chỉ mang tính minh họa; thước đo chính là bảng ở mục 5.1.

Ứng dụng `SRC/App.py` cho phép chọn hình dạng nhà, hướng, diện tích kính và kiểu phân bố kính, rồi hiển thị dự đoán của hai mô hình cùng cách tính từng bước. Ứng dụng cũng cho biết dòng tương ứng trong dữ liệu thuộc tập nào.

## 7. Ưu điểm

- **Độ chính xác tốt trên dữ liệu mô phỏng:** R² ≈ 0.93 trên tập test, sai số trung bình khoảng 1.9 trên thang Y1 từ 6 đến 43.
- **Đơn giản, dễ diễn giải, nhanh:** huấn luyện và dự đoán trong vài giây.
- **Quy trình đúng chuẩn:** không dùng Y2, chia dữ liệu độc lập, chọn alpha bằng validation, chuẩn hóa chỉ fit trên tập train, tập test không dùng để chọn mô hình.
- **Hiểu rõ thuật toán:** dẫn xuất và tự cài đặt Normal Equation, Gradient Descent, Ridge; có kiểm thử đối chiếu scikit-learn.
- **Ridge xử lý đa cộng tuyến:** cho hệ số duy nhất và ổn định khi ma trận đặc trưng thiếu hạng.

## 8. Hạn chế

- Dữ liệu hoàn toàn do mô phỏng, chỉ gồm 12 hình dạng nhà cơ bản; Y1 là tải sưởi do phần mềm mô phỏng tính, **không phải mức tiêu thụ năng lượng đo thực tế**.
- Dự đoán hình dạng nhà mới kém hơn rõ rệt (mục 5.4), nên chỉ số ở mục 5.1 có thể lạc quan.
- Phần dư có phương sai không đều và cấu trúc cong nhẹ: quan hệ không hoàn toàn tuyến tính.
- Tập validation và test nhỏ (115 và 116 mẫu) nên chỉ số có thể dao động theo cách chia dữ liệu.
- Dữ liệu không có biến khí hậu, vật liệu hay thói quen sử dụng; không nên áp dụng kết quả cho điều kiện khác khi chưa kiểm chứng.

## 9. Hướng phát triển

- Chọn alpha bằng cross-validation theo nhóm hình dạng nhà.
- Thêm biến tương tác hoặc đa thức; so sánh với Lasso và các mô hình phi tuyến.
- Mở rộng sang Y2 (Cooling Load) và kiểm chứng với dữ liệu đo thực tế.

## 10. Tài liệu tham khảo

- Tsanas, A., Xifara, A. (2012). Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools. *Energy and Buildings*, 49, 560–567.
- UCI Machine Learning Repository, Energy Efficiency Data Set.