from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_excel(ROOT / "Data" / "ENB2012_data.xlsx")

print("Kích thước:", df.shape)
print("\nKiểu dữ liệu:")
df.info()
print("\nThống kê mô tả:")
print(df.describe().round(2))
# --- Tính tay thống kê của Y1 để đối chiếu với describe()
y = df["Y1"].to_numpy()
print("\nThống kê Y1 tính tay:")
print("min, max:", y.min(), y.max())
mean = y.sum() / len(y)
print("trung bình:", round(mean, 2))
var = ((y - mean) ** 2).sum() / (len(y) - 1)
print("phương sai:", round(var, 2))
print("độ lệch chuẩn:", round(var ** 0.5, 2))
print("\nGiá trị thiếu mỗi cột:")
print(df.isnull().sum())
print("\nCác giá trị của X6 (orientation):")
print(df["X6"].value_counts().sort_index())
print("\nCác giá trị của X8 (glazing distribution):")
print(df["X8"].value_counts().sort_index())
print("\nTương quan với Y1:")
print(df.corr()["Y1"].sort_values(ascending=False).round(3))

# --- Ma trận tương quan giữa các đặc trưng X ---
features = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
corr = df[features].corr().round(2)
print("\nTương quan giữa các đặc trưng X:")
print(corr)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(features)))
ax.set_yticks(range(len(features)))
ax.set_xticklabels(features)
ax.set_yticklabels(features)
for i in range(len(features)):
    for j in range(len(features)):
        ax.text(j, i, corr.iloc[i, j], ha="center", va="center", fontsize=8)
fig.colorbar(im)
ax.set_title("Ma trận tương quan giữa các đặc trưng")
plt.tight_layout()
plt.savefig(ROOT / "Report" / "correlation_matrix.png", dpi=150)
plt.show()