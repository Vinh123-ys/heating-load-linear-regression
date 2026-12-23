"""Các độ đo đánh giá hồi quy, tự cài đặt bằng numpy (công thức ở mục 2.5 của báo cáo)."""
import numpy as np


def mae(y_true, y_pred):
    """Sai số tuyệt đối trung bình: (1/n) * sum|y - y_hat|."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mse(y_true, y_pred):
    """Sai số bình phương trung bình: (1/n) * sum (y - y_hat)^2."""
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def rmse(y_true, y_pred):
    """Căn của MSE, cùng đơn vị với Y1."""
    return float(np.sqrt(mse(y_true, y_pred)))


def r2(y_true, y_pred):
    """R^2 = 1 - SSE / SST."""
    y_true = np.asarray(y_true, dtype=float)
    sse = np.sum((y_true - np.asarray(y_pred)) ** 2)
    sst = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - sse / sst)


def evaluate(y_true, y_pred):
    """Trả về dict MAE, RMSE, R2."""
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "R2": r2(y_true, y_pred)}