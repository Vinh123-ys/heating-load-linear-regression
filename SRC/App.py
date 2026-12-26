"""App demo dự đoán tải sưởi ấm (ML10). Đặt trong SRC/, chạy: streamlit run SRC/app.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import metrics
from models import LinearModel
from preprocessing import (REPORT_DIR, StandardScalerScratch, build_xy, load_data,
                           split_train_val_test)

ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
HUONG = {2: "Bắc", 3: "Đông", 4: "Nam", 5: "Tây"}
PHAN_BO = {0: "Không kính", 1: "Đều 4 mặt", 2: "Dồn phía Bắc", 3: "Dồn phía Đông",
           4: "Dồn phía Nam", 5: "Dồn phía Tây"}
XANH, CAM = "#1f5f8b", "#d9822b"

st.set_page_config(page_title="Dự đoán tải sưởi ấm", page_icon="🏠", layout="wide")
st.markdown(f"""<style>
.dau {{background-color:{XANH}; color:#fff; padding:22px 28px; border-radius:6px;
  background-image:linear-gradient(#ffffff18 1px,transparent 1px),
  linear-gradient(90deg,#ffffff18 1px,transparent 1px); background-size:22px 22px;}}
.dau h1 {{color:#fff; margin:0; padding:0; font-size:2rem;}}
[data-testid="stMetric"] {{border-left:5px solid {CAM}; padding:6px 14px;}}
</style>
<div class="dau"><h1>Dự đoán tải sưởi ấm của công trình</h1>
Linear Regression và Ridge Regression trên dữ liệu mô phỏng Energy Efficiency (UCI)</div>""",
            unsafe_allow_html=True)


@st.cache_resource
def huan_luyen():
    df = load_data()
    X, y = build_xy(df)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_train_val_test(X, y)
    sc = StandardScalerScratch().fit(X_tr)                  # chỉ fit trên train
    fit = lambda a: LinearModel(alpha=a).fit(sc.transform(X_tr), y_tr)
    alpha = min(ALPHAS, key=lambda a: metrics.rmse(y_va, fit(a).predict(sc.transform(X_va))))
    models = {"Linear Regression": fit(0), f"Ridge (alpha = {alpha:g})": fit(alpha)}
    tap = {i: ten for ten, part in [("train", X_tr), ("validation", X_va), ("test", X_te)]
           for i in part.index}
    return df, list(X.columns), sc, models, tap, sc.transform(X_te), y_te.to_numpy(float)


df, cot, sc, models, tap, Xte, yte = huan_luyen()
tab_tq, tab_dl, tab_tt, tab_demo, tab_test, tab_tn, tab_kl = st.tabs(
    ["Tổng quan", "Dữ liệu", "Thuật toán", "Demo dự đoán", "Kết quả test", "Thí nghiệm", "Kết luận"])

with tab_demo:
    trai, phai = st.columns([1, 1.5], gap="large")
    with trai:
        hinh = df[["X1", "X2", "X3", "X4", "X5"]].drop_duplicates().reset_index(drop=True)
        mac_dinh = int(np.argmax(np.isclose(hinh.X1, 0.90)))
        i = st.selectbox("Hình dạng nhà", range(len(hinh)), index=mac_dinh,
                         format_func=lambda k: f"X1 = {hinh.X1[k]:.2f}, cao {hinh.X5[k]:g} m")
        h = hinh.loc[i]
        st.caption(f"Bề mặt {h.X2:g} m², tường {h.X3:g} m², mái {h.X4:g} m²")
        x6 = st.selectbox("Hướng nhà", list(HUONG), index=1, format_func=HUONG.get)
        x7 = st.select_slider("Tỉ lệ diện tích kính", [0.0, 0.10, 0.25, 0.40], value=0.25)
        if x7 == 0:
            x8 = 0
            st.caption("Không có kính nên không có kiểu phân bố.")
        else:
            x8 = st.selectbox("Phân bố kính", [1, 2, 3, 4, 5], index=1, format_func=PHAN_BO.get)

    moi = {"X1": h.X1, "X2": h.X2, "X3": h.X3, "X4": h.X4, "X5": h.X5, "X7": x7}
    moi.update({c: 0.0 for c in cot if c.startswith(("X6_", "X8_"))})
    for c in (f"X6_{x6}", f"X8_{x8}"):
        if c in moi:                  # mức tham chiếu không có cột riêng
            moi[c] = 1.0
    x = np.array([[moi[c] for c in cot]], dtype=float)
    z = sc.transform(x)

    khop = df[np.isclose(df.X1, h.X1) & (df.X6 == x6) & np.isclose(df.X7, x7) & (df.X8 == x8)]
    with phai:
        that = khop.Y1.iloc[0] if len(khop) else None
        for o, (ten, m) in zip(st.columns(2), models.items()):
            du_doan = m.predict(z)[0]
            o.metric(ten, f"{du_doan:.2f}")
            if that is not None:
                o.caption(f"Sai số tuyệt đối: {abs(du_doan - that):.2f}")
        if that is not None:
            ten_tap = tap[khop.index[0]]
            st.info(f"Y1 mô phỏng của cấu hình này: **{that:.2f}** (dòng thuộc tập {ten_tap}).")

        st.subheader("Cách mô hình tính ra kết quả")
        ten = st.radio("Mô hình", list(models), horizontal=True)
        m = models[ten]
        bang = pd.DataFrame({"x": x[0], "trung bình train": sc.mean_, "độ lệch chuẩn": sc.scale_,
                             "z": z[0], "hệ số w": m.coef_, "w × z": m.coef_ * z[0]}, index=cot)
        st.latex(r"z=\frac{x-\mu}{\sigma},\qquad \hat y=w_0+\sum_j w_j z_j")
        st.write(f"ŷ = w₀ + Σ(w × z) = {m.intercept_:.4f} + ({bang['w × z'].sum():.4f}) "
                 f"= **{m.predict(z)[0]:.2f}**")
        st.dataframe(bang.round(4), use_container_width=True)

with tab_test:
    st.dataframe(pd.DataFrame({t: metrics.evaluate(yte, m.predict(Xte))
                               for t, m in models.items()}).T.round(4), use_container_width=True)
    for kieu in ("Thực tế và dự đoán", "Phần dư"):
        st.subheader(kieu)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, (t, m) in zip(axes, models.items()):
            p = m.predict(Xte)
            if kieu == "Phần dư":
                ax.scatter(p, yte - p, color=XANH, alpha=0.7)
                ax.axhline(0, color=CAM, ls="--")
                ax.set(title=t, xlabel="Y1 dự đoán", ylabel="Thực tế - dự đoán")
            else:
                ax.scatter(yte, p, color=XANH, alpha=0.7)
                ax.plot([5, 45], [5, 45], color=CAM, ls="--")
                ax.set(title=t, xlabel="Y1 thực tế", ylabel="Y1 dự đoán")
        st.pyplot(fig)
        plt.close(fig)

with tab_tq:
    st.subheader("Bài toán")
    st.write("Dự đoán tải sưởi ấm Y1 của công trình mô phỏng từ 8 tham số thiết kế X1–X8. "
             "Mô hình chính là Linear Regression, đối chứng với Ridge. Không dùng Y2 làm đặc trưng.")
    st.write("Quy trình: One-Hot X6, X8 → chia 70/15/15 → chuẩn hóa (fit trên train) → "
             "chọn alpha bằng validation → đánh giá trên test.")
    st.caption("Đồ án cơ sở ngành ML10. GVHD: thầy Mai Cường Thọ, Đại học Nha Trang.")

with tab_dl:
    st.write(f"{df.shape[0]} mẫu, {df.shape[1]} cột, {int(df.isnull().sum().sum())} giá trị thiếu.")
    st.dataframe(df.head(10), use_container_width=True)
    st.subheader("Thống kê mô tả")
    st.dataframe(df.describe().round(2), use_container_width=True)
    st.subheader("Tương quan với Y1")
    st.bar_chart(df.drop(columns="Y2").corr()["Y1"].drop("Y1"))
    st.caption("X6 và X8 là biến danh mục nên hệ số tương quan của chúng không có nhiều ý nghĩa.")

with tab_tt:
    st.subheader("Linear Regression")
    st.latex(r"\hat y=w_0+\sum_j w_jx_j,\qquad J(w)=\frac1n\sum_i(y_i-\hat y_i)^2")
    st.latex(r"X^TXw=X^Ty")
    st.subheader("Ridge Regression")
    st.latex(r"J(w)=\sum_i(y_i-\hat y_i)^2+\alpha\sum_{j\ge1}w_j^2,\qquad (X^TX+\alpha P)w=X^Ty")
    st.subheader("Gradient Descent")
    st.latex(r"w\leftarrow w-\eta\cdot\frac2nX^T(Xw-y)")
    st.subheader("Ví dụ tính tay (4 mẫu minh họa)")
    st.table(pd.DataFrame({"x": [0, 0.10, 0.25, 0.40], "y": [10, 14, 19, 24]}))
    st.write("w₁ = 3,1875 / 0,091875 ≈ 34,69; w₀ ≈ 10,25. Với x = 0,30 thì ŷ ≈ 20,65.")


def hien(ten, tieu_de):
    """Hiện hình hoặc bảng do experiments.py lưu trong Report/."""
    f = REPORT_DIR / ten
    st.subheader(tieu_de)
    if not f.exists():
        st.warning(f"Chưa có {ten}. Hãy chạy: python SRC/experiments.py")
    elif f.suffix == ".png":
        st.image(str(f))
    else:
        st.dataframe(pd.read_csv(f), use_container_width=True)


with tab_tn:
    hien("scratch_alpha_validation.csv", "Chọn alpha trên validation")
    hien("ridge_validation_curve.png", "Đường cong validation")
    hien("ridge_path.png", "Hệ số Ridge theo alpha")
    hien("ridge_vs_linear_coefs.csv", "So sánh hệ số Linear và Ridge")
    hien("gd_learning_rates.png", "Gradient Descent và tốc độ học")
    hien("gd_convergence.csv", "Số vòng lặp hội tụ")
    hien("generalization_cv.csv", "Chia ngẫu nhiên và bỏ từng hình dạng")
    hien("generalization_per_shape.csv", "RMSE theo từng hình dạng")

with tab_kl:
    st.subheader("Kết luận")
    st.write("Hai mô hình cho kết quả gần như nhau khi chia ngẫu nhiên (xem tab Kết quả test). "
             "Ridge ổn định hơn khi dữ liệu đa cộng tuyến.")
    st.subheader("Giới hạn")
    st.markdown("- Dữ liệu mô phỏng, không phải mức tiêu thụ đo thực tế.\n"
                "- Chỉ có 12 hình dạng nhà, dự đoán hình dạng mới kém hơn.\n"
                "- Mô hình tuyến tính chưa nắm hết quan hệ, phần dư còn cấu trúc.")
    st.subheader("Hướng phát triển")
    st.markdown("- Thêm đặc trưng đa thức hoặc tương tác.\n"
                "- Chọn alpha bằng cross-validation theo nhóm hình dạng.\n"
                "- Thử mô hình phi tuyến và dữ liệu đo thực tế.")
