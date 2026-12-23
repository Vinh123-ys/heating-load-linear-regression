"""Kiểm thử: các lớp tự cài đặt phải khớp scikit-learn. Chạy: python SRC/test_models.py"""
import sys

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import metrics
from models import LinearModel
from preprocessing import (FEATURES, StandardScalerScratch, build_xy, load_data,
                           split_train_val_test)

results = []


def check(name, condition):
    results.append(bool(condition))
    print(("PASS  " if condition else "FAIL  ") + name)


df = load_data()
X, y = build_xy(df)
X_tr, X_va, X_te, y_tr, y_va, y_te = split_train_val_test(X, y)

check("Dữ liệu có 768 dòng, 10 cột", df.shape == (768, 10))
check("Y2 và Y1 không nằm trong đặc trưng", "Y2" not in FEATURES and "Y1" not in X.columns)
check("Chia 70/15/15 độc lập, không trùng chỉ số",
      len(set(X_tr.index) & set(X_te.index)) == 0 and len(set(X_tr.index) & set(X_va.index)) == 0
      and len(X_tr) + len(X_va) + len(X_te) == 768)

# Chuẩn hóa
mine = StandardScalerScratch().fit(X_tr)
ref = StandardScaler().fit(X_tr)
check("StandardScaler tự cài khớp scikit-learn", np.allclose(mine.transform(X_te), ref.transform(X_te)))

Xtr, Xte = mine.transform(X_tr), mine.transform(X_te)
ytr, yte = y_tr.to_numpy(float), y_te.to_numpy(float)

# Linear Regression (Normal Equation, có thể suy biến nên dùng lstsq)
lin = LinearModel(alpha=0).fit(Xtr, ytr)
sk_lin = LinearRegression().fit(Xtr, ytr)
check("Normal Equation: hệ số khớp LinearRegression", np.allclose(lin.coef_, sk_lin.coef_, atol=1e-8))
check("Normal Equation: dự đoán khớp LinearRegression", np.allclose(lin.predict(Xte), sk_lin.predict(Xte), atol=1e-8))
check("Hệ số chặn bằng trung bình y_train (dữ liệu đã chuẩn hóa)", np.isclose(lin.intercept_, ytr.mean()))

# Ridge
rdg = LinearModel(alpha=1.0).fit(Xtr, ytr)
sk_rdg = Ridge(alpha=1.0).fit(Xtr, ytr)
check("Ridge tự cài: hệ số khớp Ridge của scikit-learn", np.allclose(rdg.coef_, sk_rdg.coef_, atol=1e-8))
check("Ridge tự cài: hệ số chặn khớp", np.isclose(rdg.intercept_, sk_rdg.intercept_))

# Gradient Descent
gd = LinearModel(solver="gd", lr=0.1, n_iter=20000).fit(Xtr, ytr)
check("Gradient Descent: dự đoán khớp Normal Equation", np.allclose(gd.predict(Xte), lin.predict(Xte), atol=1e-4))
check("Gradient Descent: MSE train giảm dần", gd.history_[-1] < gd.history_[0])
gd_bad = LinearModel(solver="gd", lr=5.0, n_iter=200).fit(Xtr, ytr)
check("Tốc độ học quá lớn bị phát hiện là phân kỳ", gd_bad.diverged_)

# Độ đo
p = lin.predict(Xte)
check("MAE khớp scikit-learn", np.isclose(metrics.mae(yte, p), mean_absolute_error(yte, p)))
check("RMSE khớp scikit-learn", np.isclose(metrics.rmse(yte, p), mean_squared_error(yte, p) ** 0.5))
check("R2 khớp scikit-learn", np.isclose(metrics.r2(yte, p), r2_score(yte, p)))

print(f"\n{sum(results)}/{len(results)} kiểm thử đạt")
sys.exit(0 if all(results) else 1)