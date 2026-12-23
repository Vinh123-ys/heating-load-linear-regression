"""Các thí nghiệm của đồ án (dùng các lớp tự cài đặt trong models.py).

  1. Huấn luyện Linear và Ridge, chọn alpha bằng validation, đánh giá trên test.
  2. Gradient Descent: ảnh hưởng của tốc độ học.
  3. Gradient Descent: số vòng lặp hội tụ, có và không chuẩn hóa dữ liệu.
  4. Ridge: đường đi của hệ số theo alpha và đường cong validation.
  5. Giới hạn tổng quát hóa: chia ngẫu nhiên (5-fold) so với bỏ lần lượt từng hình dạng nhà.

Kết quả (bảng .csv và hình .png) được lưu vào thư mục Report/. Chạy: python SRC/experiments.py
"""
import matplotlib

matplotlib.use("Agg")  # chỉ lưu hình, không mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metrics
from models import LinearModel
from preprocessing import (REPORT_DIR, StandardScalerScratch, build_xy, load_data,
                           split_train_val_test)

ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
SEED = 42


def prepare():
    df = load_data()
    X, y = build_xy(df)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_train_val_test(X, y)
    sc = StandardScalerScratch().fit(X_tr)           # fit CHỈ trên train
    return {
        "df": df, "X": X, "y": y, "names": list(X.columns),
        "raw_tr": X_tr.to_numpy(float),
        "Xtr": sc.transform(X_tr), "Xva": sc.transform(X_va), "Xte": sc.transform(X_te),
        "ytr": y_tr.to_numpy(float), "yva": y_va.to_numpy(float), "yte": y_te.to_numpy(float),
    }


def save_table(df, name):
    REPORT_DIR.mkdir(exist_ok=True)
    df.to_csv(REPORT_DIR / name)


# ---------------------------------------------------------------- 1
def exp1_main(d):
    print("\n=== 1. Chọn alpha bằng validation, đánh giá trên test ===")
    rows = []
    for a in ALPHAS:
        m = LinearModel(alpha=a).fit(d["Xtr"], d["ytr"])
        rows.append({"alpha": a, "RMSE_validation": metrics.rmse(d["yva"], m.predict(d["Xva"]))})
    val = pd.DataFrame(rows).set_index("alpha")
    best_alpha = float(val["RMSE_validation"].idxmin())
    print(val.round(4))
    print("Alpha tốt nhất:", best_alpha)

    lin = LinearModel(alpha=0).fit(d["Xtr"], d["ytr"])
    rdg = LinearModel(alpha=best_alpha).fit(d["Xtr"], d["ytr"])
    res = pd.DataFrame({
        "Linear Regression": metrics.evaluate(d["yte"], lin.predict(d["Xte"])),
        f"Ridge (alpha={best_alpha:g})": metrics.evaluate(d["yte"], rdg.predict(d["Xte"])),
    }).T.round(4)
    print("\nKết quả trên tập test:")
    print(res)
    save_table(val, "scratch_alpha_validation.csv")
    save_table(res, "scratch_metrics_test.csv")
    return best_alpha


# ---------------------------------------------------------------- 2
def exp2_learning_rate(d):
    print("\n=== 2. Gradient Descent: ảnh hưởng của tốc độ học (dữ liệu đã chuẩn hóa) ===")
    optimum = LinearModel(alpha=0).fit(d["Xtr"], d["ytr"]).loss(d["Xtr"], d["ytr"])
    rows = []
    plt.figure(figsize=(7, 4.5))
    for lr in [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
        m = LinearModel(solver="gd", lr=lr, n_iter=2000).fit(d["Xtr"], d["ytr"])
        h = np.array(m.history_)
        final = np.nan if m.diverged_ else h[-1]
        rows.append({"lr": lr, "phan_ky": m.diverged_, "MSE_train_sau_2000_vong": final})
        h_plot = np.where(np.isfinite(h) & (h < 1e6), h, np.nan)
        plt.semilogy(h_plot, label=f"η = {lr}" + (" (phân kỳ)" if m.diverged_ else ""))
    plt.axhline(optimum, color="k", ls="--", lw=1, label="nghiệm Normal Equation")
    plt.xlabel("Vòng lặp")
    plt.ylabel("MSE trên tập train")
    plt.title("Gradient Descent với các tốc độ học khác nhau")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "gd_learning_rates.png", dpi=150)
    plt.close()
    tab = pd.DataFrame(rows).set_index("lr")
    print(f"MSE train tối ưu (Normal Equation) = {optimum:.4f}")
    print(tab)
    save_table(tab, "gd_learning_rates.csv")


# ---------------------------------------------------------------- 3
def exp3_convergence(d):
    print("\n=== 3. Gradient Descent: số vòng lặp tới khi chuẩn gradient < 1e-6 ===")
    max_iter = 100000
    rows = []
    for lr in [0.01, 0.05, 0.1, 0.2]:
        m = LinearModel(solver="gd", lr=lr, n_iter=max_iter, tol=1e-6).fit(d["Xtr"], d["ytr"])
        rows.append({"du_lieu": "đã chuẩn hóa", "lr": lr, "phan_ky": m.diverged_,
                     "so_vong_lap": m.n_iter_run_, "hoi_tu": m.n_iter_run_ < max_iter and not m.diverged_})
    for lr in [1e-6, 1e-7]:
        m = LinearModel(solver="gd", lr=lr, n_iter=max_iter, tol=1e-6).fit(d["raw_tr"], d["ytr"])
        rows.append({"du_lieu": "chưa chuẩn hóa", "lr": lr, "phan_ky": m.diverged_,
                     "so_vong_lap": m.n_iter_run_, "hoi_tu": m.n_iter_run_ < max_iter and not m.diverged_})
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    tab.to_csv(REPORT_DIR / "gd_convergence.csv", index=False)


# ---------------------------------------------------------------- 4
def exp4_ridge_path(d, best_alpha):
    print("\n=== 4. Ridge: hệ số và RMSE validation theo alpha ===")
    grid = np.logspace(-3, 4, 40)
    coefs = np.array([LinearModel(alpha=a).fit(d["Xtr"], d["ytr"]).coef_ for a in grid])
    val_rmse = [metrics.rmse(d["yva"], LinearModel(alpha=a).fit(d["Xtr"], d["ytr"]).predict(d["Xva"]))
                for a in grid]

    plt.figure(figsize=(7, 4.5))
    for j, name in enumerate(d["names"]):
        plt.plot(grid, coefs[:, j], label=name)
    plt.xscale("log")
    plt.axvline(best_alpha, color="k", ls="--", lw=1)
    plt.xlabel("alpha")
    plt.ylabel("Hệ số (dữ liệu đã chuẩn hóa)")
    plt.title("Đường đi của hệ số Ridge theo alpha")
    plt.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "ridge_path.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(grid, val_rmse)
    plt.xscale("log")
    plt.axvline(best_alpha, color="r", ls="--", label=f"alpha chọn = {best_alpha:g}")
    plt.xlabel("alpha")
    plt.ylabel("RMSE trên tập validation")
    plt.title("Chọn alpha bằng tập validation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "ridge_validation_curve.png", dpi=150)
    plt.close()

    lin = LinearModel(alpha=0).fit(d["Xtr"], d["ytr"])
    rdg = LinearModel(alpha=best_alpha).fit(d["Xtr"], d["ytr"])
    tab = pd.DataFrame({"Linear": lin.coef_, "Ridge": rdg.coef_}, index=d["names"])
    tab["|Linear|-|Ridge|"] = np.abs(tab["Linear"]) - np.abs(tab["Ridge"])
    print(f"Chuẩn L2 của hệ số: Linear = {np.linalg.norm(lin.coef_):.3f}, Ridge = {np.linalg.norm(rdg.coef_):.3f}")
    print(tab.round(3))
    save_table(tab.round(4), "ridge_vs_linear_coefs.csv")


# ---------------------------------------------------------------- 5
def _cv_predict(X, y, folds, alpha):
    """Dự đoán 'ngoài mẫu': mỗi fold fit scaler và mô hình trên phần train của fold."""
    pred = np.empty(len(y))
    for test_idx in folds:
        train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
        sc = StandardScalerScratch().fit(X[train_idx])
        m = LinearModel(alpha=alpha).fit(sc.transform(X[train_idx]), y[train_idx])
        pred[test_idx] = m.predict(sc.transform(X[test_idx]))
    return pred


def exp5_generalization(d, best_alpha):
    print("\n=== 5. Giới hạn tổng quát hóa: 5-fold ngẫu nhiên và bỏ từng hình dạng nhà ===")
    X, y = d["X"].to_numpy(float), d["y"].to_numpy(float)
    groups = d["df"]["X1"].to_numpy()            # mỗi hình dạng nhà có một giá trị X1 riêng
    shapes = np.unique(groups)
    assert len(shapes) == 12, "kỳ vọng 12 hình dạng nhà cơ bản"

    rng = np.random.default_rng(SEED)
    random_folds = np.array_split(rng.permutation(len(y)), 5)
    shape_folds = [np.where(groups == s)[0] for s in shapes]

    rows = {}
    for scheme, folds in [("5-fold ngẫu nhiên", random_folds),
                          ("Bỏ từng hình dạng (12 fold)", shape_folds)]:
        for name, a in [("Linear Regression", 0.0), (f"Ridge (alpha={best_alpha:g})", best_alpha)]:
            pred = _cv_predict(X, y, folds, a)
            rows[(scheme, name)] = metrics.evaluate(y, pred)
    tab = pd.DataFrame(rows).T.round(4)
    tab.index.names = ["Cách chia", "Mô hình"]
    print(tab)
    tab.to_csv(REPORT_DIR / "generalization_cv.csv")

    # RMSE theo từng hình dạng khi bị bỏ ra (Linear Regression)
    pred = _cv_predict(X, y, shape_folds, 0.0)
    per = pd.DataFrame({"X1_hinh_dang": shapes,
                        "RMSE": [metrics.rmse(y[f], pred[f]) for f in shape_folds]}).set_index("X1_hinh_dang")
    print("\nRMSE của Linear Regression khi bỏ từng hình dạng:")
    print(per.round(3))
    save_table(per.round(4), "generalization_per_shape.csv")


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    d = prepare()
    best_alpha = exp1_main(d)
    exp2_learning_rate(d)
    exp3_convergence(d)
    exp4_ridge_path(d, best_alpha)
    exp5_generalization(d, best_alpha)
    print("\nĐã lưu bảng và hình vào thư mục Report/")


if __name__ == "__main__":
    main()