from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_excel(ROOT / "Data" / "ENB2012_data.xlsx")

# 1. Chỉ dự đoán Y1, KHÔNG đưa Y2 vào X
y = df["Y1"]
X = df[["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]]

# 2. One-Hot Encoding cho X6 (orientation) và X8 (glazing distribution)
X = pd.get_dummies(X, columns=["X6", "X8"], drop_first=True, dtype=float)
print("Các cột sau mã hóa:", list(X.columns))

# 3. Chia dữ liệu 70/15/15 (cố định random_state)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42)
print("Train/Val/Test:", len(X_train), len(X_val), len(X_test))

# 4. Chuẩn hóa: fit CHỈ trên tập train
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# 5. Linear Regression
lin = LinearRegression().fit(X_train_s, y_train)

# 6. Ridge: chọn alpha bằng tập validation
alphas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
best_alpha, best_rmse = None, np.inf
for a in alphas:
    m = Ridge(alpha=a).fit(X_train_s, y_train)
    rmse = np.sqrt(mean_squared_error(y_val, m.predict(X_val_s)))
    print(f"alpha={a:<8} RMSE validation = {rmse:.4f}")
    if rmse < best_rmse:
        best_alpha, best_rmse = a, rmse
print("Alpha tốt nhất:", best_alpha)
ridge = Ridge(alpha=best_alpha).fit(X_train_s, y_train)

# 7. Đánh giá trên TEST
def evaluate(model):
    pred = model.predict(X_test_s)
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }

results = pd.DataFrame({
    "Linear Regression": evaluate(lin),
    f"Ridge (alpha={best_alpha})": evaluate(ridge),
}).T.round(4)
print("\nKết quả trên tập test:")
print(results)
results.to_csv(ROOT / "Report" / "metrics_test.csv")

# 8. Biểu đồ 1: thực tế vs dự đoán (mô hình tốt hơn theo RMSE)
best_model = lin if results.iloc[0]["RMSE"] <= results.iloc[1]["RMSE"] else ridge
best_name = results.index[0] if best_model is lin else results.index[1]
pred = best_model.predict(X_test_s)

plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred, alpha=0.7)
lims = [y.min(), y.max()]
plt.plot(lims, lims, "r--", label="Dự đoán lý tưởng (y = x)")
plt.xlabel("Y1 thực tế")
plt.ylabel("Y1 dự đoán")
plt.title(f"Thực tế vs dự đoán - {best_name}")
plt.legend()
plt.tight_layout()
plt.savefig(ROOT / "Report" / "actual_vs_predicted.png", dpi=150)
plt.show()

# 9. Biểu đồ 2: phần dư
residuals = y_test - pred
plt.figure(figsize=(6, 5))
plt.scatter(pred, residuals, alpha=0.7)
plt.axhline(0, color="r", linestyle="--")
plt.xlabel("Y1 dự đoán")
plt.ylabel("Phần dư (thực tế - dự đoán)")
plt.title(f"Phân tích phần dư - {best_name}")
plt.tight_layout()
plt.savefig(ROOT / "Report" / "residuals.png", dpi=150)
plt.show()

# 10. Hệ số hồi quy (để so sánh Linear và Ridge)
coef = pd.DataFrame({
    "Linear": lin.coef_,
    "Ridge": ridge.coef_,
}, index=X.columns).round(3)
print("\nHệ số hồi quy (đã chuẩn hóa):")
print(coef)
# 11. Demo: dự đoán cho một cấu hình thiết kế cụ thể
demo = pd.DataFrame([{
    "X1": 0.90, "X2": 563.5, "X3": 318.5, "X4": 122.5,
    "X5": 7.0, "X6": 3, "X7": 0.25, "X8": 2,
}])
demo = pd.get_dummies(demo, columns=["X6", "X8"], dtype=float)
demo = demo.reindex(columns=X.columns, fill_value=0.0)  # khớp đúng cột lúc huấn luyện
demo_s = scaler.transform(demo)
print("\nDemo cấu hình thiết kế:")
print(f"Linear Regression dự đoán Y1 = {lin.predict(demo_s)[0]:.2f}")
print(f"Ridge dự đoán Y1 = {ridge.predict(demo_s)[0]:.2f}")
# 12. Đối chiếu demo với dữ liệu mô phỏng thực tế
mask = (df["X1"] == 0.90) & (df["X7"] == 0.25) & (df["X8"] == 2) & (df["X6"] == 3)
print("\nY1 thực tế của cấu hình demo trong dữ liệu:")
print(df.loc[mask, ["X1", "X7", "X8", "X6", "Y1"]])