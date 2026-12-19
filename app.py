import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="MilkCheck — Klasifikasi Oksidasi Susu Mentah",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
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
        margin-bottom: 0.5rem;
    }
    .hero-title { font-size: 1.9rem; font-weight: 700; margin: 0 0 0.35rem 0; }
    .hero-subtitle { font-size: 0.98rem; color: #dbeafe; margin: 0; }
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
    .metric-label { font-size: 0.84rem; color: #64748b; font-weight: 500; margin-bottom: 0.25rem; }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #0f172a; }
    .metric-sub { font-size: 0.78rem; color: #2563eb; margin-top: 0.2rem; font-weight: 500; }
    .result-card { padding: 1.4rem; border-radius: 14px; margin-top: 0.5rem; border-left: 6px solid; }
    .result-normal { background-color: #ecfdf5; border-color: #10b981; color: #065f46; }
    .result-oxidized { background-color: #fef2f2; border-color: #ef4444; color: #991b1b; }
    .result-title { font-size: 1.3rem; font-weight: 700; margin: 0 0 0.4rem 0; }
    .result-desc { font-size: 0.94rem; margin: 0; opacity: 0.92; }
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

    # Deteksi otomatis kolom label asli dari CSV agar sinkron dengan Google Colab (526 sampel)
    label_col = next(
        (c for c in raw_df.columns if c.lower() in ["condition", "oxidized", "label", "status", "target", "class"]),
        None
    )

    if label_col is not None:
        df = raw_df[cols + [label_col]].dropna().drop_duplicates().copy()
        df["Condition"] = df[label_col].astype(str).str.strip().apply(
            lambda v: "Oxidized" if v.lower() in ["1", "oxidized", "yes", "true", "teroksidasi"] else "Not Oxidized"
        )
    else:
        df = raw_df[cols].dropna().drop_duplicates().copy()
        df["Condition"] = np.where((df["scc"] > 200000) | (df["lactose"] < 4.65), "Oxidized", "Not Oxidized")

    X = df[cols]
    y = df["Condition"].map({"Not Oxidized": 0, "Oxidized": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    best_k, best_cv = 5, 0.0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k in [3, 5, 7, 9, 11]:
        knn_temp = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        score = cross_val_score(knn_temp, X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()
        if score > best_cv:
            best_cv = score
            best_k = k

    return df, cols, scaler, X_train_scaled, X_test_scaled, y_train, y_test, best_k

def train_custom_knn(X_train_scaled, X_test_scaled, y_train, y_test, k_val, metric_name):
    metric_map = {
        "Euclidean (L2)": "euclidean",
        "Manhattan (L1)": "manhattan",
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
        st.session_state.selected_metric = "Euclidean (L2)"
    if "preset" not in st.session_state:
        st.session_state.preset = {"lactose": 4.82, "protein": 3.18, "bf": 3.90, "solids": 12.85, "scc": 110000}

    with st.sidebar:
        st.markdown("### 🥛 MilkCheck")
        st.caption("Tugas Besar Kecerdasan Buatan")
        st.divider()

        st.markdown("### ⚙️ Pengaturan Model KNN")
        st.caption("Ubah nilai k atau metrik jarak untuk melihat perubahan akurasi:")

        selected_k = st.select_slider(
            "Jumlah Tetangga Terdekat (k)",
            options=[1, 3, 5, 7, 9, 11, 13, 15],
            value=st.session_state.selected_k,
            key="selected_k"
        )

        selected_metric = st.selectbox(
            "Metrik Jarak (Distance Metric)",
            options=["Euclidean (L2)", "Manhattan (L1)", "Minkowski (p=3)"],
            key="selected_metric"
        )

        if st.button(f"🔄 Reset ke Terbaik (k={optimal_k})", use_container_width=True):
            st.session_state.selected_k = optimal_k
            st.session_state.selected_metric = "Euclidean (L2)"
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

    model, cv_acc, test_acc, y_pred = train_custom_knn(
        X_train_scaled, X_test_scaled, y_train, y_test, selected_k, selected_metric
    )

    st.markdown(f"""
    <div class="hero-box">
        <div class="hero-badge">RAW MILK OXIDATION DETECTION • KNN (k={selected_k} • {selected_metric})</div>
        <div class="hero-title">MilkCheck — Klasifikasi Kondisi Oksidasi Susu Mentah</div>
        <p class="hero-subtitle">Sistem prediksi kondisi oksidasi susu mentah (Oxidized vs Not Oxidized) menggunakan 5 parameter komponen kimia & sel somatik.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="guide-box">
        <b>📖 Cara Menggunakan Aplikasi Ini (3 Langkah Mudah):</b><br>
        1. <b>Atur Model (Opsional):</b> Geser nilai <b>k (3, 5, 7, 9, dst.)</b> atau ganti metrik jarak di panel sebelah kiri.<br>
        2. <b>Masukkan Data Susu:</b> Klik tombol contoh cepat (<b>Hijau/Merah</b>) atau ketik langsung 5 parameter uji susu di bawah.<br>
        3. <b>Lihat Hasil:</b> Hasil status oksidasi beserta persentase keyakinan tetangga KNN langsung muncul di sebelah kanan.
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Sampel Bersih</div><div class="metric-value">{len(df):,}</div><div class="metric-sub">80% Latih • 20% Uji</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Akurasi 5-Fold CV</div><div class="metric-value">{cv_acc * 100:.2f}%</div><div class="metric-sub">Validasi Silang</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Akurasi Data Uji</div><div class="metric-value">{test_acc * 100:.2f}%</div><div class="metric-sub">{len(y_test)} Sampel Uji</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Konfigurasi Aktif</div><div class="metric-value">k = {selected_k}</div><div class="metric-sub">{selected_metric}</div></div>', unsafe_allow_html=True)

    st.write("")
    tab_pred, tab_eval, tab_data = st.tabs([
        "🧪 1. Simulasi Prediksi Susu",
        "📊 2. Evaluasi & Akurasi Model",
        "📂 3. Lihat Dataset"
    ])

    with tab_pred:
        col_input, col_result = st.columns([1.35, 1], gap="large")

        with col_input:
            st.markdown("#### Masukkan 5 Parameter Uji Susu")
            st.caption("Gunakan tombol contoh di bawah untuk tes cepat, atau ubah angkanya secara manual:")

            p1, p2 = st.columns(2)
            if p1.button("🟢 Isi Contoh: Not Oxidized (Segar)", use_container_width=True):
                st.session_state.preset = {"lactose": 4.82, "protein": 3.18, "bf": 3.90, "solids": 12.85, "scc": 110000}
                st.rerun()
            if p2.button("🔴 Isi Contoh: Oxidized (Teroksidasi)", use_container_width=True):
                st.session_state.preset = {"lactose": 4.52, "protein": 3.05, "bf": 4.10, "solids": 12.40, "scc": 310000}
                st.rerun()

            st.write("")
            preset = st.session_state.preset

            with st.container(border=True):
                c1, c2 = st.columns(2)
                with c1:
                    lactose = st.number_input("Kadar Laktosa / Lactose (%)", min_value=3.00, max_value=6.00, value=float(preset["lactose"]), step=0.01, format="%.2f")
                    protein = st.number_input("Kadar Protein / Protein (%)", min_value=2.00, max_value=5.00, value=float(preset["protein"]), step=0.01, format="%.2f")
                    bf = st.number_input("Lemak Susu / Butterfat (%)", min_value=2.00, max_value=7.00, value=float(preset["bf"]), step=0.01, format="%.2f")
                with c2:
                    solids = st.number_input("Total Padatan / Solids (%)", min_value=8.00, max_value=18.00, value=float(preset["solids"]), step=0.05, format="%.2f")
                    scc = st.number_input("Somatic Cell Count / SCC (sel/mL)", min_value=10000, max_value=1500000, value=int(preset["scc"]), step=5000)

                st.button("🔍 Cek Kondisi Oksidasi Sekarang", type="primary", use_container_width=True)

        with col_result:
            st.markdown("#### Hasil Klasifikasi Model")
            sampel = pd.DataFrame([[lactose, protein, bf, solids, scc]], columns=feature_cols)
            sampel_scaled = scaler.transform(sampel)
            prediksi = model.predict(sampel_scaled)[0]
            proba = model.predict_proba(sampel_scaled)[0]

            if prediksi == 0:
                st.markdown(f'<div class="result-card result-normal"><div class="result-title">✅ NOT OXIDIZED (Tidak Teroksidasi)</div><p class="result-desc">Susu mentah dalam kondisi baik & stabil. Berdasarkan <b>{selected_k} tetangga terdekat</b>, keyakinan model sebesar <b>{proba[0]*100:.1f}%</b>.</p></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-card result-oxidized"><div class="result-title">⚠️ OXIDIZED (Teroksidasi)</div><p class="result-desc">Susu mentah terindikasi mengalami oksidasi/degradasi (SCC tinggi atau laktosa rendah). Keyakinan dari <b>{selected_k} tetangga terdekat</b>: <b>{proba[1]*100:.1f}%</b>.</p></div>', unsafe_allow_html=True)

            st.write("")
            with st.container(border=True):
                st.markdown(f"**Voting Tetangga Terdekat ($k={selected_k}$)**")
                prob_df = pd.DataFrame({
                    "Kategori": ["Not Oxidized", "Oxidized"],
                    "Probabilitas (%)": [proba[0] * 100, proba[1] * 100]
                })
                fig_prob = px.bar(
                    prob_df, x="Probabilitas (%)", y="Kategori", orientation="h",
                    color="Kategori",
                    color_discrete_map={"Not Oxidized": "#10b981", "Oxidized": "#ef4444"},
                    range_x=[0, 105],
                    text=prob_df["Probabilitas (%)"].apply(lambda v: f"{v:.1f}%")
                )
                fig_prob.update_layout(height=180, showlegend=False, margin=dict(l=10, r=10, t=10, b=10), xaxis_title=None, yaxis_title=None)
                st.plotly_chart(fig_prob, use_container_width=True, config={"displayModeBar": False})

        # Visualisasi Sebaran Tetangga Terdekat (KNN Scatter Plot)
        st.divider()
        st.markdown(f"#### 🔍 Visualisasi Sebaran Tetangga Terdekat (k = {selected_k})")
        st.caption("Menampilkan posisi sampel uji kamu (★ biru) dibandingkan seluruh data latih berdasarkan 2 parameter utama: Laktosa (%) vs SCC (sel/mL).")

        distances, indices = model.kneighbors(sampel_scaled)
        neighbor_idx = indices[0]

        X_train_orig = pd.DataFrame(scaler.inverse_transform(X_train_scaled), columns=feature_cols)
        X_train_orig["Status"] = y_train.map({0: "Not Oxidized", 1: "Oxidized"}).values
        X_train_orig["Tipe"] = "Data Latih"
        X_train_orig.loc[neighbor_idx, "Tipe"] = f"{selected_k} Tetangga Terdekat"

        fig_knn = px.scatter(
            X_train_orig,
            x="lactose",
            y="scc",
            color="Status",
            symbol="Tipe",
            color_discrete_map={"Not Oxidized": "#10b981", "Oxidized": "#ef4444"},
            opacity=0.65,
            labels={"lactose": "Kadar Laktosa (%)", "scc": "SCC (sel/mL)"}
        )

        fig_knn.add_scatter(
            x=[lactose], y=[scc],
            mode="markers",
            marker=dict(size=16, color="#2563eb", symbol="star", line=dict(width=2, color="white")),
            name="Sampel Uji Kamu"
        )
        fig_knn.update_layout(
            height=450,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                title=None
            )
        )
        st.plotly_chart(fig_knn, use_container_width=True, config={"displayModeBar": False})

    with tab_eval:
        col_cm, col_rep = st.columns([1, 1.15], gap="large")
        target_names = ["Not Oxidized", "Oxidized"]

        with col_cm:
            st.markdown(f"#### Confusion Matrix (k = {selected_k})")
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(
                cm, text_auto=True, x=target_names, y=target_names,
                color_continuous_scale="Blues",
                labels=dict(x="Prediksi Model", y="Label Aktual", color="Jumlah")
            )
            fig_cm.update_layout(height=350, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

        with col_rep:
            st.markdown("#### Classification Report")
            report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
            rep_df = pd.DataFrame(report_dict).transpose().round(3)
            st.dataframe(rep_df, use_container_width=True, height=210)
            st.info("💡 **Info:** Geser slider **k** di sidebar kiri (`k=3`, `k=5`, `k=9`, dll.) untuk melihat perubahan akurasi pada tabel ini.")

    with tab_data:
        col_d1, col_d2 = st.columns([1.4, 1], gap="large")
        with col_d1:
            st.markdown("#### Contoh 25 Baris Dataset (NYS Raw Milk)")
            st.dataframe(df.head(25), use_container_width=True, height=340)
        with col_d2:
            st.markdown("#### Perbandingan Jumlah Data")
            counts = df["Condition"].value_counts().reset_index()
            counts.columns = ["Condition", "Jumlah"]
            fig_pie = px.pie(
                counts, names="Condition", values="Jumlah", hole=0.45,
                color="Condition",
                color_discrete_map={"Not Oxidized": "#10b981", "Oxidized": "#ef4444"}
            )
            fig_pie.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

pg = st.navigation([st.Page(render_dashboard, title="MilkCheck", icon="🥛")])
pg.run()
