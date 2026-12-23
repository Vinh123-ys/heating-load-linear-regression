"""Đọc dữ liệu, mã hóa One-Hot, chia train/validation/test và chuẩn hóa (Chương 3)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "Data" / "ENB2012_data.xlsx"
REPORT_DIR = ROOT / "Report"

FEATURES = [f"X{i}" for i in range(1, 9)]   # chỉ X1..X8, KHÔNG có Y2
CATEGORICAL = ["X6", "X8"]                  # orientation, glazing area distribution
TARGET = "Y1"
SEED = 42


def load_data():
    """Đọc file Excel gốc (768 dòng, 10 cột)."""
    return pd.read_excel(DATA_FILE)


def build_xy(df):
    """Tách X (X1..X8, One-Hot X6 và X8) và y (Y1). Y2 không bao giờ đi vào X."""
    X = pd.get_dummies(df[FEATURES], columns=CATEGORICAL, drop_first=True, dtype=float)
    y = df[TARGET]
    assert "Y2" not in X.columns and TARGET not in X.columns
    return X, y


def split_train_val_test(X, y, seed=SEED):
    """Chia 70/15/15, cố định random_state."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


class StandardScalerScratch:
    """z = (x - mean) / std, mean và std chỉ tính trên tập được fit (tập train)."""

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)                       # độ lệch chuẩn tổng thể (ddof = 0)
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)