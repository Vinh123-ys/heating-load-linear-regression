from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_excel(ROOT / "Data" / "ENB2012_data.xlsx")

# Tiền xử lý
y = df["Y1"]
X = df[["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]]
X = pd.get_dummies(X, columns=["X6", "X8"], drop_first=True, dtype=float)
print("X2 = X3 + 2*X4 ?", np.allclose(df["X2"], df["X3"] + 2 * df["X4"]))
print("Hạng của X:", np.linalg.matrix_rank(X.to_numpy()), "trên", X.shape[1], "cột")

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

scaler = StandardScaler()
Xtr = scaler.fit_transform(X_train)
Xte = scaler.transform(X_test)
ytr, yte = y_train.to_numpy(), y_test.to_numpy()


# ---------- Thuật toán tự cài đặt ----------
def add_bias(A):
    """Thêm cột toàn số 1 ứng với hệ số chặn w0."""
    return np.hstack([np.ones((A.shape[0], 1)), A])


def fit_normal_equation(A, y):
    """Nghiệm bình phương tối thiểu (chuẩn nhỏ nhất khi XᵀX suy biến)."""
    Ab = add_bias(A)
    return np.linalg.lstsq(Ab, y, rcond=None)[0]


def fit_ridge(A, y, alpha):
    """Giải (XᵀX + αI) w = Xᵀy, không phạt hệ số chặn w0."""
    Ab = add_bias(A)
    P = alpha * np.eye(Ab.shape[1])
    P[0, 0] = 0.0
    return np.linalg.solve(Ab.T @ Ab + P, Ab.T @ y)


def fit_gradient_descent(A, y, lr=0.1, n_iter=20000):
    Ab = add_bias(A)
    n = Ab.shape[0]
    w = np.zeros(Ab.shape[1])
    history = []
    for _ in range(n_iter):
        err = Ab @ w - y
        history.append(np.mean(err ** 2))
        w -= lr * (2.0 / n) * (Ab.T @ err)
    return w, history


def predict(A, w):
    return add_bias(A) @ w


def metrics(y_true, y_pred):
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return mae, rmse, r2


# ---------- Huấn luyện ----------
alpha = 1.0
w_ne = fit_normal_equation(Xtr, ytr)
w_gd, history = fit_gradient_descent(Xtr, ytr)
w_ridge = fit_ridge(Xtr, ytr, alpha)

# ---------- Đối chiếu với scikit-learn ----------
lin = LinearRegression().fit(Xtr, ytr)
rdg = Ridge(alpha=alpha).fit(Xtr, ytr)
w_lin_sk = np.r_[lin.intercept_, lin.coef_]
w_rdg_sk = np.r_[rdg.intercept_, rdg.coef_]

print("Sai khác lớn nhất giữa các bộ hệ số:")
print("Normal Equation vs sklearn LinearRegression:", np.max(np.abs(w_ne - w_lin_sk)))
print("Gradient Descent vs Normal Equation        :", np.max(np.abs(w_gd - w_ne)))
print("Ridge tự cài vs sklearn Ridge              :", np.max(np.abs(w_ridge - w_rdg_sk)))
print("Hệ số chặn w0 =", round(w_ne[0], 4), "| trung bình y_train =", round(ytr.mean(), 4))

# ---------- Chỉ số trên tập test ----------
rows = {}
for name, w in [("Normal Equation", w_ne),
                ("Gradient Descent", w_gd),
                (f"Ridge tự cài (alpha={alpha})", w_ridge)]:
    rows[name] = metrics(yte, predict(Xte, w))
print("\nKết quả trên tập test:")
print(pd.DataFrame(rows, index=["MAE", "RMSE", "R2"]).T.round(4))

# ---------- Vì sao Ridge ổn định hơn: số điều kiện ----------
Ab = add_bias(Xtr)
P = np.eye(Ab.shape[1]); P[0, 0] = 0.0
print("\nSố điều kiện của XᵀX            :", np.linalg.cond(Ab.T @ Ab))
print("Số điều kiện của XᵀX + alpha*I  :", np.linalg.cond(Ab.T @ Ab + alpha * P))

# ---------- Đường cong hội tụ của Gradient Descent ----------
plt.figure(figsize=(6, 4))
plt.semilogy(history)
plt.xlabel("Vòng lặp")
plt.ylabel("MSE trên tập train")
plt.title("Hội tụ của Gradient Descent")
plt.tight_layout()
plt.savefig(ROOT / "Report" / "gd_loss_curve.png", dpi=150)
plt.show()