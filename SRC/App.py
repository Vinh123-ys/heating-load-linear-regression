"""App demo dự đoán tải sưởi ấm (ML10). Đặt trong SRC/, chạy: streamlit run SRC/App.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import metrics
from models import LinearModel
from preprocessing import (REPORT_DIR, StandardScalerScratch, build_xy, load_data,
                           split_train_val_test)

# --- CẤU HÌNH & BẢNG MÀU ---
ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
HUONG = {2: "2", 3: " 3", 4: " 4", 5: "5"}
PHAN_BO = {
    0: "Không có kính (0)",
    1: " 1",
    2: "2",
    3: "3",
    4: " 4",
    5: " 5",
}
XANH_DAM = "#163f5f"
XANH = "#1f6f9f"
CAM = "#e07a2b"
XAM_NHE = "#f4f6f9"

st.set_page_config(
    page_title="Dự đoán tải sưởi ấm | ML10",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- CSS TÙY CHỈNH ---
st.markdown(
    f"""
    <style>
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }}
    .hero-banner {{
        background: linear-gradient(135deg, {XANH_DAM} 0%, {XANH} 100%);
        color: #ffffff;
        padding: 26px 32px;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 18px rgba(22, 63, 95, 0.18);
        background-image:
            linear-gradient(rgba(255,255,255,0.06) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,0.06) 1px, transparent 1px),
            linear-gradient(135deg, {XANH_DAM} 0%, {XANH} 100%);
        background-size: 24px 24px, 24px 24px, 100% 100%;
    }}
    .hero-banner h1 {{
        color: #ffffff !important;
        margin: 0 0 6px 0;
        padding: 0;
        font-size: 2.1rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }}
    .hero-subtitle {{
        font-size: 1.02rem;
        opacity: 0.92;
        margin: 0;
    }}
    .hero-badge {{
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        margin-top: 12px;
        margin-right: 6px;
    }}
    [data-testid="stMetric"] {{
        background: #ffffff;
        border: 1px solid #e6ebf1;
        border-left: 5px solid {CAM};
        padding: 12px 16px;
        border-radius: 8px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }}
    .info-card {{
        background: {XAM_NHE};
        border: 1px solid #e1e6ec;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
        height: 100%;
    }}
    .info-card h4 {{
        color: {XANH_DAM};
        margin-top: 0;
        margin-bottom: 8px;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        border-bottom: 1px solid #dce2e8;
        padding-bottom: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 6px 6px 0 0;
        padding: 8px 16px;
        font-weight: 500;
    }}
    </style>
    <div class="hero-banner">
        <h1>🏠 Dự đoán tải sưởi ấm của công trình</h1>
        <p class="hero-subtitle">So sánh <b>Linear Regression</b> và <b>Ridge Regression</b> (tự cài đặt bằng NumPy) trên bộ dữ liệu Energy Efficiency (UCI)</p>
        <span class="hero-badge">Đồ án cơ sở ngành </span>
        <span class="hero-badge">Đại học Nha Trang</span>
    </div>
    """,
    unsafe_allow_html=True,
)


def style_ax(ax):
    """Làm đẹp trục biểu đồ Matplotlib cho đồng bộ giao diện."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c8d0d8")
    ax.spines["bottom"].set_color("#c8d0d8")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#9aa5b1")
    ax.set_axisbelow(True)


@st.cache_resource
def huan_luyen():
    df = load_data()
    X, y = build_xy(df)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_train_val_test(X, y)
    sc = StandardScalerScratch().fit(X_tr)  # Chỉ fit trên tập train

    def fit_model(a):
        return LinearModel(alpha=a).fit(sc.transform(X_tr), y_tr)

    best_alpha = min(ALPHAS, key=lambda a: metrics.rmse(y_va, fit_model(a).predict(sc.transform(X_va))))
    models = {
        "Linear Regression": fit_model(0),
        f"Ridge (α = {best_alpha:g})": fit_model(best_alpha),
    }
    tap = {
        i: ten
        for ten, part in [("train", X_tr), ("validation", X_va), ("test", X_te)]
        for i in part.index
    }
    return {
        "df": df,
        "cot": list(X.columns),
        "sc": sc,
        "models": models,
        "best_alpha": best_alpha,
        "tap": tap,
        "sizes": (len(X_tr), len(X_va), len(X_te)),
        "Xte": sc.transform(X_te),
        "yte": y_te.to_numpy(float),
    }


data = huan_luyen()
df = data["df"]
cot = data["cot"]
sc = data["sc"]
models = data["models"]
best_alpha = data["best_alpha"]
tap = data["tap"]
Xte, yte = data["Xte"], data["yte"]
n_tr, n_va, n_te = data["sizes"]

tab_tq, tab_dl, tab_tt, tab_demo, tab_test, tab_tn, tab_kl = st.tabs([
    "Tổng quan",
    "Dữ liệu",
    "Thuật toán",
    "Demo dự đoán",
    "Kết quả test",
    "Thí nghiệm",
    "Kết luận",
])

# ==============================================================================
# TAB 1: TỔNG QUAN
# ==============================================================================
with tab_tq:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số mẫu dữ liệu", f"{df.shape[0]}", "12 hình dạng nhà")
    c2.metric("Đặc trưng đầu vào", "8 biến gốc", f"{len(cot)} cột sau One-Hot")
    c3.metric("Chia tập dữ liệu", f"{n_tr} / {n_va} / {n_te}", "70% / 15% / 15%")
    c4.metric("Alpha tối ưu (Ridge)", f"{best_alpha:g}", "Chọn trên Validation")

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2, gap="medium")
    with col_l:
        st.markdown(
            """
            <div class="info-card">
                <h4>🎯 Mục tiêu bài toán</h4>
                <p>Dự đoán <b>tải sưởi ấm (Y1 - Heating Load)</b> của công trình mô phỏng từ 8 tham số thiết kế kiến trúc <b>X1–X8</b>.</p>
                <ul>
                    <li>Mô hình chính: <b>Linear Regression</b> (Normal Equation & Gradient Descent).</li>
                    <li>Mô hình đối chứng: <b>Ridge Regression</b> (giảm đa cộng tuyến).</li>
                    <li><b>Lưu ý quan trọng:</b> Không sử dụng Y2 (tải làm mát) làm đặc trưng để tránh rò rỉ dữ liệu.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            """
            <div class="info-card">
                <h4>🔄 Quy trình thực nghiệm</h4>
                <ol>
                    <li><b>Tiền xử lý:</b> Mã hóa One-Hot cho X6 (hướng) và X8 (phân bố kính).</li>
                    <li><b>Chia tập:</b> 70% Train / 15% Validation / 15% Test (seed = 42).</li>
                    <li><b>Chuẩn hóa:</b> <code>StandardScalerScratch</code> chỉ fit trên tập Train.</li>
                    <li><b>Tinh chỉnh & đánh giá:</b> Chọn α trên Validation, đánh giá cuối trên Test.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==============================================================================
# TAB 2: DỮ LIỆU
# ==============================================================================
with tab_dl:
    c1, c2, c3 = st.columns(3)
    c1.metric("Tổng số dòng × cột", f"{df.shape[0]} × {df.shape[1]}")
    c2.metric("Giá trị thiếu (Null)", f"{int(df.isnull().sum().sum())}")
    c3.metric("Khoảng giá trị Y1", f"{df['Y1'].min():.2f} – {df['Y1'].max():.2f}")

    st.subheader("Xem trước 10 dòng đầu tiên")
    st.dataframe(df.head(10), use_container_width=True)

    col_stat, col_corr = st.columns([1.2, 1], gap="large")
    with col_stat:
        st.subheader("Thống kê mô tả")
        st.dataframe(df.describe().round(2), use_container_width=True)
    with col_corr:
        st.subheader("Tương quan tuyến tính với Y1")
        corr_y1 = df.drop(columns="Y2").corr()["Y1"].drop("Y1").sort_values()
        fig, ax = plt.subplots(figsize=(6, 4.2))
        colors = [CAM if v < 0 else XANH for v in corr_y1.values]
        ax.barh(corr_y1.index, corr_y1.values, color=colors, edgecolor="none", height=0.65)
        ax.axvline(0, color="#4a5568", linewidth=1)
        ax.set_xlabel("Hệ số tương quan Pearson")
        style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Ghi chú: X6 và X8 là biến danh mục nên hệ số tương quan tuyến tính chỉ mang tính tham khảo.")

# ==============================================================================
# TAB 3: THUẬT TOÁN
# ==============================================================================
with tab_tt:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### 1. Linear Regression")
        st.latex(r"\hat{y} = w_0 + \sum_{j=1}^{d} w_j x_j")
        st.latex(r"J(w) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2")
        st.latex(r"X^T X w = X^T y")
        st.caption("Khi XᵀX suy biến (ví dụ X2 = X3 + 2·X4), ta dùng `np.linalg.lstsq` để lấy nghiệm có chuẩn L2 nhỏ nhất.")

        st.markdown("### 3. Gradient Descent")
        st.latex(r"w \leftarrow w - \eta \cdot \frac{2}{n}\left(X^T(Xw - y) + \alpha P w\right)")

    with c2:
        st.markdown("### 2. Ridge Regression")
        st.latex(r"J(w) = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j \ge 1} w_j^2")
        st.latex(r"(X^T X + \alpha P)w = X^T y")
        st.caption("Ma trận P là ma trận đơn vị với P[0, 0] = 0 (không phạt hệ số chặn w₀).")

        st.markdown("### 4. Ví dụ tính tay (4 mẫu minh họa)")
        st.dataframe(pd.DataFrame({"x": [0.00, 0.10, 0.25, 0.40], "y": [10, 14, 19, 24]}), use_container_width=True)
        st.info("w₁ = 3,1875 / 0,091875 ≈ **34,69** | w₀ ≈ **10,25** → Với x = 0,30 thì ŷ ≈ **20,65**.")

# ==============================================================================
# TAB 4: DEMO DỰ ĐOÁN
# ==============================================================================
with tab_demo:
    trai, phai = st.columns([1, 1.7], gap="large")
    with trai:
        st.markdown("#### Cấu hình công trình")
        with st.container(border=True):
            hinh = df[["X1", "X2", "X3", "X4", "X5"]].drop_duplicates().reset_index(drop=True)
            mac_dinh = int(np.argmax(np.isclose(hinh.X1, 0.90)))
            i = st.selectbox(
                "Hình dạng nhà (X1, X5)",
                range(len(hinh)),
                index=mac_dinh,
                format_func=lambda k: f"Độ đặc X1 = {hinh.X1[k]:.2f} | Cao {hinh.X5[k]:g} m",
            )
            h = hinh.loc[i]
            st.caption(f"📐 Bề mặt **X2**: {h.X2:g} m² • Tường **X3**: {h.X3:g} m² • Mái **X4**: {h.X4:g} m²")

            x6 = st.selectbox("Hướng nhà (X6)", list(HUONG), index=1, format_func=HUONG.get)
            x7 = st.select_slider("Tỉ lệ diện tích kính (X7)", [0.0, 0.10, 0.25, 0.40], value=0.25)
            if x7 == 0:
                x8 = 0
                st.caption("ℹ️ Không có kính nên kiểu phân bố X8 tự động là 0.")
            else:
                x8 = st.selectbox("Phân bố kính (X8)", [1, 2, 3, 4, 5], index=1, format_func=PHAN_BO.get)

    # Tạo vector đầu vào và chuẩn hóa
    moi = {"X1": h.X1, "X2": h.X2, "X3": h.X3, "X4": h.X4, "X5": h.X5, "X7": x7}
    moi.update({c: 0.0 for c in cot if c.startswith(("X6_", "X8_"))})
    for c in (f"X6_{x6}", f"X8_{x8}"):
        if c in moi:
            moi[c] = 1.0
    x = np.array([[moi[c] for c in cot]], dtype=float)
    z = sc.transform(x)

    khop = df[np.isclose(df.X1, h.X1) & (df.X6 == x6) & np.isclose(df.X7, x7) & (df.X8 == x8)]

    with phai:
        st.markdown("#### Kết quả dự đoán tải sưởi ấm (Y1)")
        that = khop.Y1.iloc[0] if len(khop) else None

        m_cols = st.columns(3 if that is not None else 2)
        for col_obj, (ten, m) in zip(m_cols[:2], models.items()):
            du_doan = m.predict(z)[0]
            delta_txt = f"Lệch {du_doan - that:+.2f}" if that is not None else None
            col_obj.metric(ten, f"{du_doan:.2f}", delta=delta_txt, delta_color="off")

        if that is not None:
            ten_tap = tap[khop.index[0]]
            m_cols[2].metric("Y1 mô phỏng thực tế", f"{that:.2f}", delta=f"Thuộc tập {ten_tap}", delta_color="off")

        st.markdown("#### Giải thích mức đóng góp từng đặc trưng ($w_j \\times z_j$)")
        ten_chon = st.radio("Chọn mô hình để phân tích", list(models), horizontal=True)
        m_chon = models[ten_chon]
        dong_gop = pd.Series(m_chon.coef_ * z[0], index=cot).sort_values()

        # Chỉ hiển thị các biến có đóng góp khác 0 đáng kể để biểu đồ thoáng
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        mau_cot = [CAM if v < 0 else XANH for v in dong_gop.values]
        ax.barh(dong_gop.index, dong_gop.values, color=mau_cot, height=0.68)
        ax.axvline(0, color="#334155", linewidth=1)
        ax.set_xlabel("Mức đóng góp vào Y1 (so với hệ số chặn w₀)")
        ax.set_title(
            f"w₀ = {m_chon.intercept_:.2f}  |  Tổng đóng góp = {dong_gop.sum():+.2f}  →  ŷ = {m_chon.predict(z)[0]:.2f}",
            fontsize=10,
            color=XANH_DAM,
            pad=10,
        )
        style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("Xem bảng chi tiết từng bước tính toán (x → z → w × z)"):
            bang = pd.DataFrame(
                {
                    "x": x[0],
                    "μ (train)": sc.mean_,
                    "σ (train)": sc.scale_,
                    "z = (x-μ)/σ": z[0],
                    "w": m_chon.coef_,
                    "w × z": m_chon.coef_ * z[0],
                },
                index=cot,
            )
            st.latex(r"z=\frac{x-\mu}{\sigma},\qquad \hat y=w_0+\sum_j w_j z_j")
            st.write(
                f"ŷ = **{m_chon.intercept_:.4f}** + (**{bang['w × z'].sum():.4f}**) = **{m_chon.predict(z)[0]:.2f}**"
            )
            st.dataframe(bang.round(4), use_container_width=True)

# ==============================================================================
# TAB 5: KẾT QUẢ TEST
# ==============================================================================
with tab_test:
    st.subheader("Bảng so sánh chỉ số trên tập Test")
    res_df = pd.DataFrame({t: metrics.evaluate(yte, m.predict(Xte)) for t, m in models.items()}).T.round(4)
    st.dataframe(res_df, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Thực tế vs Dự đoán")
        fig1, axes1 = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        for ax, (t, m) in zip(axes1, models.items()):
            p = m.predict(Xte)
            ax.scatter(yte, p, color=XANH, alpha=0.72, edgecolors="white", linewidths=0.4, s=42)
            ax.plot([5, 45], [5, 45], color=CAM, ls="--", lw=1.6, label="Lý tưởng (y = x)")
            ax.set(title=t, xlabel="Y1 thực tế", ylabel="Y1 dự đoán")
            ax.legend(fontsize=8)
            style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_b:
        st.subheader("Biểu đồ phần dư (Residuals)")
        fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        for ax, (t, m) in zip(axes2, models.items()):
            p = m.predict(Xte)
            ax.scatter(p, yte - p, color=XANH, alpha=0.72, edgecolors="white", linewidths=0.4, s=42)
            ax.axhline(0, color=CAM, ls="--", lw=1.6)
            ax.set(title=t, xlabel="Y1 dự đoán", ylabel="Thực tế − dự đoán")
            style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("So sánh độ lớn hệ số hồi quy (đã chuẩn hóa)")
    m_list = list(models.values())
    coef_df = pd.DataFrame(
        {ten: m.coef_ for ten, m in models.items()},
        index=cot,
    )
    st.bar_chart(coef_df)

# ==============================================================================
# TAB 6: THÍ NGHIỆM
# ==============================================================================
def hien(ten, tieu_de):
    """Hiển thị hình hoặc bảng do experiments.py lưu trong thư mục Report/."""
    f = REPORT_DIR / ten
    st.markdown(f"#### {tieu_de}")
    if not f.exists():
        st.warning(f"Chưa tìm thấy `{ten}`. Hãy chạy lệnh: `python SRC/experiments.py`")
    elif f.suffix == ".png":
        st.image(str(f), use_container_width=True)
    else:
        st.dataframe(pd.read_csv(f), use_container_width=True)


with tab_tn:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        hien("scratch_alpha_validation.csv", "1. Chọn alpha trên Validation")
        hien("ridge_validation_curve.png", "2. Đường cong Validation")
        hien("gd_learning_rates.png", "5. Gradient Descent & tốc độ học")
        hien("generalization_cv.csv", "7. Chia ngẫu nhiên vs Bỏ từng hình dạng")
    with c2:
        hien("ridge_vs_linear_coefs.csv", "3. So sánh hệ số Linear & Ridge")
        hien("ridge_path.png", "4. Đường đi của hệ số Ridge theo alpha")
        hien("gd_convergence.csv", "6. Số vòng lặp hội tụ")
        hien("generalization_per_shape.csv", "8. RMSE theo từng hình dạng nhà")

# ==============================================================================
# TAB 7: KẾT LUẬN
# ==============================================================================
with tab_kl:
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h4>✅ Kết luận chính</h4>
                <ul>
                    <li>Linear và Ridge cho kết quả rất sát nhau khi chia ngẫu nhiên (train/test).</li>
                    <li>Thuật toán tự cài đặt bằng NumPy khớp chính xác với <code>scikit-learn</code>.</li>
                    <li>Ridge cải thiện tính ổn định số học khi dữ liệu có đa cộng tuyến.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>⚠️ Giới hạn</h4>
                <ul>
                    <li>Dữ liệu mô phỏng, chưa phải số liệu đo đạc thực tế.</li>
                    <li>Chỉ có 12 hình dạng nhà cơ bản nên dự đoán hình dạng mới kém hơn.</li>
                    <li>Phần dư vẫn còn cấu trúc do quan hệ phi tuyến chưa được mô hình hóa.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="info-card">
                <h4>🚀 Hướng phát triển</h4>
                <ul>
                    <li>Bổ sung đặc trưng đa thức hoặc tương tác giữa các biến.</li>
                    <li>Chọn alpha bằng cross-validation theo nhóm hình dạng nhà.</li>
                    <li>Thử nghiệm mô hình phi tuyến và kiểm chứng trên dữ liệu thực tế.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )