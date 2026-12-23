"""Linear Regression và Ridge Regression tự cài đặt bằng numpy (Chương 2).

Mô hình:  y_hat = w0 + w1*x1 + ... + wd*xd
Hàm mục tiêu (hệ số chặn w0 KHÔNG bị phạt):
    J(w) = sum (y_i - y_hat_i)^2 + alpha * sum_{j>=1} w_j^2
alpha = 0 là Linear Regression, alpha > 0 là Ridge.

Hai cách giải:
    solver="normal": giải (X^T X + alpha P) w = X^T y   (P = I, riêng P[0,0] = 0)
                     alpha = 0 dùng lstsq: nghiệm bình phương tối thiểu có chuẩn nhỏ nhất,
                     vẫn đúng khi X^T X suy biến (xem mục 2.1.7).
    solver="gd":     Gradient Descent  w <- w - lr * (2/n) * (X^T (X w - y) + alpha P w)
"""
import numpy as np


class LinearModel:
    def __init__(self, alpha=0.0, solver="normal", lr=0.1, n_iter=5000, tol=None):
        if solver not in ("normal", "gd"):
            raise ValueError("solver phải là 'normal' hoặc 'gd'")
        self.alpha = float(alpha)
        self.solver = solver
        self.lr = lr
        self.n_iter = n_iter
        self.tol = tol

    @staticmethod
    def _add_bias(X):
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def _penalty_matrix(self, size):
        P = self.alpha * np.eye(size)
        P[0, 0] = 0.0                      # không phạt hệ số chặn
        return P

    def fit(self, X, y):
        Xb = self._add_bias(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        n, p = Xb.shape
        P = self._penalty_matrix(p)
        self.history_, self.diverged_, self.n_iter_run_ = [], False, 0

        if self.solver == "normal":
            if self.alpha == 0:
                w = np.linalg.lstsq(Xb, y, rcond=None)[0]
            else:
                w = np.linalg.solve(Xb.T @ Xb + P, Xb.T @ y)
        else:
            w = np.zeros(p)
            with np.errstate(all="ignore"):
                for k in range(self.n_iter):
                    err = Xb @ w - y
                    loss = (np.sum(err ** 2) + self.alpha * np.sum(w[1:] ** 2)) / n
                    self.history_.append(float(loss))
                    if not np.isfinite(loss):          # tốc độ học quá lớn: phân kỳ
                        self.diverged_ = True
                        break
                    grad = (2.0 / n) * (Xb.T @ err + P @ w)
                    self.n_iter_run_ = k + 1
                    if self.tol is not None and np.linalg.norm(grad) < self.tol:
                        break
                    w = w - self.lr * grad

        self.intercept_ = float(w[0])
        self.coef_ = w[1:]
        return self

    def predict(self, X):
        return self.intercept_ + np.asarray(X, dtype=float) @ self.coef_

    def loss(self, X, y):
        """Giá trị hàm mục tiêu chia n (để so sánh giữa các solver)."""
        err = self.predict(X) - np.asarray(y, dtype=float)
        return float((np.sum(err ** 2) + self.alpha * np.sum(self.coef_ ** 2)) / len(err))