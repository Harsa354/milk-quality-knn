import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Konfigurasi Halaman
st.set_page_config(
    page_title="MilkGrade — Klasifikasi Oksidasi Susu Mentah",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk Tampilan Modern
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.15);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #dbeafe;
        margin: 0;
    }
    .guide-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #2563eb;
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 1.2rem;
        color: #1e293b;
        font-size: 0.92rem;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .metric-label {
        font-size: 0.84rem;
        color: #64748b;
        font-weight: 500;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #2563eb;
        margin-top: 0.2rem;
        font-weight: 500;
    }
    .result-card {
        padding: 1.4rem;
        border-radius: 14px;
        margin-top: 0.5rem;
        border-left: 6px solid;
    }
    .result-normal {
        background-color: #ecfdf5;
        border-color: #10b981;
        color: #065f46;
    }
    .result-oxidized {
        background-color: #fef2f2;
        border-color: #ef4444;
        color: #991b1b;
    }
    .result-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
    }
    .result-desc {
        font-size: 0.94rem;
        margin: 0;
        opacity: 0.92;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #1d4ed8, #2563eb);
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def prepare_data():
    raw_df = pd.read_csv("data/Final_Data_All_Farm.csv")
    cols = ["lactose", "protein", "bf", "solids", "scc"]
    df = raw_df[cols].dropna().drop_duplicates().copy()

    # Pelabelan kondisi oksidasi susu mentah
    df["Condition"] = np.where((df["scc"] > 200000) | (df["lactose"] < 4.65), "Oxidized", "Not Oxidized")

    X = df[cols]
    y = df["Condition"].map({"Not Oxidized": 0, "Oxidized": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Cari nilai k optimal default via 5-Fold Stratified CV
    best_k, best_cv = 5, 0.0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k in [3, 5, 7, 9, 11]:
        knn_temp = KNeighborsClassifier(n_neighbors=k, metric="manhattan")
        score = cross_val_score(knn_temp, X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()
        if score > best_cv:
            best_cv = score
            best_k = k

    return df, cols, scaler, X_train_scaled, X_test_scaled, y_train, y_test, best_k

def train_custom_knn(X_train_scaled, X_test_scaled, y_train, y_test, k_val, metric_name):
    metric_map = {
        "Manhattan (L1)": "manhattan",
        "Euclidean (L2)": "euclidean",
        "Minkowski (p=3)": "minkowski"
    }
    metric_param = metric_map[metric_name]
    p_val = 3 if metric_name == "Minkowski (p=3)" else 2

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = KNeighborsClassifier(n_neighbors=k_val, metric=metric_param, p=p_val)
    cv_acc = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    test_acc = accuracy_score(y_test, y_pred)
    return model, cv_acc, test_acc, y_pred

def render_dashboard():
    df, feature_cols, scaler, X_train_scaled, X_test_scaled, y_train, y_test, optimal_k = prepare_data()

    if "selected_k" not in st.session_state:
        st.session_state.selected_k = optimal_k
    if "selected_metric" not in st.session_state:
        st.session_state.selected_metric = "Manhattan (L1)"
    if "preset" not in st.session_state:
        st.session_state.preset = {
            "lactose": 4.82, "protein": 3.18, "bf": 3.90, "solids": 12.85, "scc": 110000
        }

    # Sidebar Interaktif
    with st.sidebar:
        st.markdown("### 🥛 MilkGrade")
        st.caption("Tugas Besar Kecerdasan Buatan")
        st.divider()

        st.markdown("### ⚙️ Pengaturan Model KNN")
        st.caption("Ubah jumlah tetangga ($k$) atau rumus jarak di bawah untuk melihat perubahan akurasi secara langsung:")

        selected_k = st.select_slider(
            "Jumlah Tetangga Terdekat (k)",
            options=[1, 3, 5, 7, 9, 11, 13, 15],
            value=st.session_state.selected_k,
            key="selected_k",
            help="Pilih angka ganjil agar tidak terjadi seri saat voting tetangga terdekat."
        )

        selected_metric = st.selectbox(
            "Metrik Jarak (Distance Metric)",
            options=["Manhattan (L1)", "Euclidean (L2)", "Minkowski (p=3)"],
            key="selected_metric"
        )

        if st.button(f"🔄 Reset ke Rekomendasi Terbaik (k={optimal_k})", use_container_width=True):
            st.session_state.selected_k = optimal_k
            st.session_state.selected_metric = "Manhattan (L1)"
            st.rerun()

        st.divider()
        st.markdown("**Tim Pengembang**")
        st.markdown("""
        1. **Mohammad Harsa Avava** (`101032430004`)
        2. **Azmi Lazimatun Ni'mah** (`101032400158`)
        3. **Rika Devi Saputri** (`101032400212`)
        """)
        st.divider()
        st.link_button("🔗 Repositori GitHub", "https://github.com/Harsa354/milk-quality-knn", use_container_width=True)

    # Latih model sesuai pilihan k dan metric dari sidebar
    model, cv_acc, test_acc, y_pred = train_custom_knn(
        X_train_scaled, X_test_scaled, y_train, y_test, selected_k, selected_metric
    )

    # Hero Banner
    st.markdown(f"""
    <div class="hero-box">
        <div class="hero-badge">RAW MILK OXIDATION DETECTION • KNN (k={selected_k} • {selected_metric})</div>
        <div class="hero-title">MilkGrade — Klasifikasi Kondisi Oksidasi Susu Mentah</div>
        <p class="hero-subtitle">Sistem prediksi kondisi oksidasi susu mentah (Oxidized vs Not Oxidized) menggunakan 5 parameter komponen kimia & sel somatik.</p>
    </div>
    """, unsafe_allow_html=True)

    # Kotak Panduan Penggunaan Singkat (Human-Friendly)
    st.markdown("""
    <div class="guide-box">
        <b>📖 Cara Menggunakan Aplikasi Ini (3 Langkah Mudah):</b><br>
        1. <b>Atur Model (Opsional):</b> Geser nilai <b>k (3, 5, 7, 9, dst.)</b> atau ganti metrik jarak di panel sebelah kiri.<br>
        2. <b>Masukkan Data Susu:</b> Klik tombol contoh cepat (<b>Hijau/Merah</b>) atau ketik langsung 5 parameter uji susu di bawah.<br>
        3. <b>Lihat Hasil:</b> Hasil status oksidasi beserta persentase keyakinan tetangga KNN langsung muncul di sebelah kanan.
    </div>
    """, unsafe_allow_html=True)

    # Kartu Statistik Utama
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div
