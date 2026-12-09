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
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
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
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #dbeafe;
        margin: 0;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748b;
        font-weight: 500;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.65rem;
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
        padding: 1.5rem;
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
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
    }
    .result-desc {
        font-size: 0.95rem;
        margin: 0;
        opacity: 0.92;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #1d4ed8, #2563eb);
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 15px rgba(37, 99, 235, 0.3);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_and_train_model():
    # Mengambil dataset riil dari Hugging Face (food-ai-nexus/raw-milk-quality-nys-farms)
    url = "https://huggingface.co/datasets/food-ai-nexus/raw-milk-quality-nys-farms/resolve/main/Final_Data_All_Farm.csv"
    raw_df = pd.read_csv(url)

    # Memilih 5 parameter utama & menghapus missing values / duplikat
    cols = ["lactose", "protein", "bf", "solids", "scc"]
    df = raw_df[cols].dropna().drop_duplicates().copy()

    # Pelabelan kondisi oksidasi berdasarkan indikator fisiologis & kimia susu mentah:
    # Susu mentah berisiko mengalami oksidasi jika SCC tinggi (> 200.000 sel/mL) atau kadar laktosa menurun (< 4.65%)
    df["Condition"] = np.where((df["scc"] > 200000) | (df["lactose"] < 4.65), "Oxidized", "Not Oxidized")

    X = df[cols]
    y = df["Condition"].map({"Not Oxidized": 0, "Oxidized": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Mencari k ganjil terbaik (3, 5, 7, 9) dengan Manhattan Distance
    best_k, best_cv = 5, 0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k in [3, 5, 7, 9]:
        knn_temp = KNeighborsClassifier(n_neighbors=k, metric="manhattan")
        score = cross_val_score(knn_temp, X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()
        if score > best_cv:
            best_cv = score
            best_k = k

    model = KNeighborsClassifier(n_neighbors=best_k, metric="manhattan")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    test_acc = accuracy_score(y_test, y_pred)

    return df, cols, scaler, model, best_k, best_cv, test_acc, y_test, y_pred

def render_dashboard():
    df, feature_cols, scaler, model, best_k, cv_acc, test_acc, y_test, y_pred = load_and_train_model()

    if "preset" not in st.session_state:
        st.session_state.preset = {
            "lactose": 4.80, "protein": 3.15, "bf": 3.85, "solids": 12.80, "scc": 115000
        }

    # Sidebar Profil Proyek
    with st.sidebar:
        st.markdown("### 🥛 MilkGrade")
        st.caption("Tugas Besar Kecerdasan Buatan\nUniversitas Telkom • 2026")
        st.divider()
        st.markdown("**Spesifikasi Model**")
        st.markdown(f"""
        - **Algoritma:** K-Nearest Neighbors
        - **Optimal $k$:** `{best_k}` tetangga terdekat
        - **Metrik Jarak:** `Manhattan (L1)`
        - **Preprocessing:** `StandardScaler`
        - **Dataset:** NYS Raw Milk (Hugging Face)
        """)
        st.divider()
        st.markdown("**Tim Pengembang**")
        st.markdown("""
        1. **Mohammad Harsa Avava** (`101032430004`)
        2. Anggota Kelompok 2
        3. Anggota Kelompok 3
        """)
        st.divider()
        st.link_button("🔗 Repositori GitHub", "https://github.com/Harsa354/milk-quality-knn", use_container_width=True)

    # Hero Banner
    st.markdown(f"""
    <div class="hero-box">
        <div class="hero-badge">RAW MILK OXIDATION DETECTION • KNN (k={best_k})</div>
        <div class="hero-title">MilkGrade — Klasifikasi Kondisi Oksidasi Susu Mentah</div>
        <p class="hero-subtitle">Deteksi kondisi oksidasi susu mentah (Oxidized vs Not Oxidized) berdasarkan 5 parameter komponen kimia & sel somatik menggunakan algoritma K-Nearest Neighbors.</p>
    </div>
    """, unsafe_allow_html=True)

    # Kartu Statistik Utama
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Sampel Unik Bersih</div>
            <div class="metric-value">{len(df):,}</div>
            <div class="metric-sub">80% Latih • 20% Uji</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Akurasi 5-Fold CV</div>
            <div class="metric-value">{cv_acc * 100:.2f}%</div>
            <div class="metric-sub">Stratified K-Fold</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Akurasi Data Uji</div>
            <div class="metric-value">{test_acc * 100:.2f}%</div>
            <div class="metric-sub">{len(y_test)} Sampel Pengujian</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Konfigurasi Terbaik</div>
            <div class="metric-value">k = {best_k}</div>
            <div class="metric-sub">Manhattan Distance</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    tab_pred, tab_eval, tab_data = st.tabs([
        "🧪 Simulasi Klasifikasi Oksidasi",
        "📊 Performa & Evaluasi Model",
        "📂 Eksplorasi Dataset"
    ])

    # TAB 1: PREDIKSI
    with tab_pred:
        col_input, col_result = st.columns([1.35, 1], gap="large")

        with col_input:
            st.markdown("#### Parameter Uji Susu Mentah (5 Fitur)")
            st.caption("Pilih contoh sampel cepat di bawah atau masukkan hasil uji laboratorium:")

            p1, p2 = st.columns(2)
            if p1.button("🟢 Contoh Not Oxidized (Segar)", use_container_width=True):
                st.session_state.preset = {"lactose": 4.82, "protein": 3.18, "bf": 3.90, "solids": 12.85, "scc": 110000}
            if p2.button("🔴 Contoh Oxidized (Teroksidasi)", use_container_width=True):
                st.session_state.preset = {"lactose": 4.52, "protein": 3.05, "bf": 4.10, "solids": 12.40, "scc": 310000}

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

                st.button("🔍 Analisis Kondisi Oksidasi", type="primary", use_container_width=True)

        with col_result:
            st.markdown("#### Hasil Klasifikasi Model")
            sampel = pd.DataFrame([[lactose, protein, bf, solids, scc]], columns=feature_cols)
            sampel_scaled = scaler.transform(sampel)
            prediksi = model.predict(sampel_scaled)[0]
            proba = model.predict_proba(sampel_scaled)[0]

            if prediksi == 0:
                st.markdown(f"""
                <div class="result-card result-normal">
                    <div class="result-title">✅ NOT OXIDIZED (Tidak Teroksidasi)</div>
                    <p class="result-desc">Komposisi laktosa, protein, lemak, padatan, serta jumlah sel somatik (SCC) berada dalam rentang normal dan stabil. Keyakinan tetangga KNN: <b>{proba[0]*100:.1f}%</b>.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card result-oxidized">
                    <div class="result-title">⚠️ OXIDIZED (Teroksidasi)</div>
                    <p class="result-desc">Sampel susu mentah terindikasi mengalami degradasi/oksidasi akibat tingginya aktivitas sel somatik (SCC) atau penurunan kadar laktosa. Keyakinan tetangga KNN: <b>{proba[1]*100:.1f}%</b>.</p>
                </div>
                """, unsafe_allow_html=True)

            st.write("")
            with st.container(border=True):
                st.markdown(f"**Distribusi Probabilitas Tetangga Terdekat ($k={best_k}$)**")
                prob_df = pd.DataFrame({
                    "Kategori": ["Not Oxidized", "Oxidized"],
                    "Probabilitas (%)": [proba[0] * 100, proba[1] * 100]
                })
                fig_prob = px.bar(
                    prob_df, x="Probabilitas (%)", y="Kategori", orientation="h",
                    color="Kategori",
                    color_discrete_map={
                        "Not Oxidized": "#10b981",
                        "Oxidized": "#ef4444"
                    },
                    range_x=[0, 105],
                    text=prob_df["Probabilitas (%)"].apply(lambda v: f"{v:.1f}%")
                )
                fig_prob.update_layout(
                    height=180, showlegend=False,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title=None, yaxis_title=None
                )
                st.plotly_chart(fig_prob, use_container_width=True)

    # TAB 2: EVALUASI MODEL
    with tab_eval:
        col_cm, col_rep = st.columns([1, 1.15], gap="large")
        target_names = ["Not Oxidized", "Oxidized"]

        with col_cm:
            st.markdown("#### Confusion Matrix (Data Uji)")
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=target_names,
                y=target_names,
                color_continuous_scale="Blues",
                labels=dict(x="Prediksi Model", y="Label Aktual", color="Jumlah")
            )
            fig_cm.update_layout(height=350, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_rep:
            st.markdown("#### Classification Report")
            report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
            rep_df = pd.DataFrame(report_dict).transpose().round(3)
            st.dataframe(rep_df, use_container_width=True, height=210)
            st.info("💡 **Catatan Evaluasi:** Normalisasi dengan *StandardScaler* sangat krusial pada dataset ini karena rentang nilai `scc` (puluhan hingga ratusan ribu) jauh lebih besar dibanding `lactose`, `protein`, maupun `bf` (satuan persen).")

    # TAB 3: EKSPLORASI DATASET
    with tab_data:
        col_d1, col_d2 = st.columns([1.4, 1], gap="large")
        with col_d1:
            st.markdown("#### Pratinjau Sampel Dataset (NYS Raw Milk)")
            st.dataframe(df.head(25), use_container_width=True, height=340)
        with col_d2:
            st.markdown("#### Proporsi Kondisi Oksidasi")
            counts = df["Condition"].value_counts().reset_index()
            counts.columns = ["Condition", "Jumlah"]
            fig_pie = px.pie(
                counts, names="Condition", values="Jumlah", hole=0.45,
                color="Condition",
                color_discrete_map={"Not Oxidized": "#10b981", "Oxidized": "#ef4444"}
            )
            fig_pie.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

pg = st.navigation([
    st.Page(render_dashboard, title="MilkGrade", icon="🥛")
])
pg.run()
