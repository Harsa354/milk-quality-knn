import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Konfigurasi Halaman
st.set_page_config(
    page_title="MilkGrade — Klasifikasi Kualitas Susu Sapi",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk Tampilan 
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
    .result-high {
        background-color: #ecfdf5;
        border-color: #10b981;
        color: #065f46;
    }
    .result-medium {
        background-color: #fffbeb;
        border-color: #f59e0b;
        color: #92400e;
    }
    .result-low {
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
    df = pd.read_csv("data/milknew.csv")
    X = df.drop("Grade", axis=1)
    y = df["Grade"].map({"low": 0, "medium": 1, "high": 2})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=3, metric="manhattan")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    test_acc = accuracy_score(y_test, y_pred)

    return df, X.columns, scaler, model, cv_scores.mean(), test_acc, y_test, y_pred

def render_dashboard():
    df, feature_cols, scaler, model, cv_acc, test_acc, y_test, y_pred = load_and_train_model()

    if "preset" not in st.session_state:
        st.session_state.preset = {
            "ph": 6.6, "suhu": 35, "warna": 254,
            "rasa": 1, "aroma": 1, "lemak": 1, "keruh": 0
        }

    # Sidebar Profil Proyek
    with st.sidebar:
        st.markdown("### 🥛 MilkGrade")
        st.caption("Tugas Besar Kecerdasan Buatan\nUniversitas Telkom • 2026")
        st.divider()
        st.markdown("**Spesifikasi Model**")
        st.markdown("""
        - **Algoritma:** K-Nearest Neighbors
        - **Optimal $k$:** `3` tetangga terdekat
        - **Metrik Jarak:** `Manhattan (L1)`
        - **Preprocessing:** `StandardScaler`
        """)
        st.divider()
        st.markdown("**Tim Pengembang**")
        st.markdown("""
        1. **Mohammad Harsa Avava** (`101032430004`)
        2. Azmi Lazimatun Ni'mah (`101032400158`)
        3. Rika Devi Saputri (`101032400212`)
        """)
        st.divider()
        st.link_button("🔗 Repositori GitHub", "https://github.com/Harsa354/milk-quality-knn", use_container_width=True)

    # Hero Banner
    st.markdown("""
    <div class="hero-box">
        <div class="hero-badge">CLASSIFICATION SYSTEM • KNN (k=3)</div>
        <div class="hero-title">MilkGrade — Klasifikasi Kualitas Susu Sapi</div>
        <p class="hero-subtitle">Deteksi otomatis mutu susu segar (Low, Medium, High) berbasis 7 parameter fisik-kimia menggunakan algoritma K-Nearest Neighbors.</p>
    </div>
    """, unsafe_allow_html=True)

    # Kartu Statistik Utama
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Sampel Data</div>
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
            <div class="metric-sub">212 Sampel Pengujian</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Konfigurasi Terbaik</div>
            <div class="metric-value">k = 3</div>
            <div class="metric-sub">Manhattan Distance</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    tab_pred, tab_eval, tab_data = st.tabs([
        "🧪 Simulasi Prediksi Kualitas",
        "📊 Performa & Evaluasi Model",
        "📂 Eksplorasi Dataset"
    ])

    # TAB 1: PREDIKSI
    with tab_pred:
        col_input, col_result = st.columns([1.35, 1], gap="large")

        with col_input:
            st.markdown("#### Parameter Uji Sampel Susu")
            st.caption("Pilih contoh cepat di bawah atau atur nilai sensor secara manual:")

            p1, p2, p3 = st.columns(3)
            if p1.button("🟢 Contoh Kualitas High", use_container_width=True):
                st.session_state.preset = {"ph": 6.6, "suhu": 35, "warna": 254, "rasa": 1, "aroma": 1, "lemak": 1, "keruh": 0}
            if p2.button("🟡 Contoh Kualitas Medium", use_container_width=True):
                st.session_state.preset = {"ph": 6.5, "suhu": 37, "warna": 255, "rasa": 0, "aroma": 0, "lemak": 0, "keruh": 0}
            if p3.button("🔴 Contoh Kualitas Low", use_container_width=True):
                st.session_state.preset = {"ph": 4.5, "suhu": 55, "warna": 245, "rasa": 0, "aroma": 0, "lemak": 1, "keruh": 1}

            st.write("")
            preset = st.session_state.preset

            with st.container(border=True):
                c1, c2 = st.columns(2)
                with c1:
                    ph = st.slider("Tingkat Keasaman (pH)", 3.0, 9.5, float(preset["ph"]), 0.1)
                    suhu = st.number_input("Suhu Susu (°C)", 30, 95, int(preset["suhu"]), 1)
                    warna = st.slider("Indeks Warna (240 – 255)", 240, 255, int(preset["warna"]), 1)
                with c2:
                    rasa = st.selectbox("Rasa (Taste)", [1, 0], index=0 if preset["rasa"] == 1 else 1,
                                        format_func=lambda x: "Normal / Baik (1)" if x == 1 else "Asam / Menyimpang (0)")
                    aroma = st.selectbox("Aroma (Odor)", [1, 0], index=0 if preset["aroma"] == 1 else 1,
                                         format_func=lambda x: "Segar / Normal (1)" if x == 1 else "Berbau / Tidak Sedap (0)")
                    lemak = st.selectbox("Kadar Lemak (Fat)", [1, 0], index=0 if preset["lemak"] == 1 else 1,
                                         format_func=lambda x: "Optimal (1)" if x == 1 else "Rendah (0)")
                    keruh = st.selectbox("Kekeruhan (Turbidity)", [0, 1], index=0 if preset["keruh"] == 0 else 1,
                                         format_func=lambda x: "Jernih / Normal (0)" if x == 0 else "Keruh / Ada Endapan (1)")

                st.button("🔍 Analisis & Prediksi Kualitas Susu", type="primary", use_container_width=True)

        with col_result:
            st.markdown("#### Hasil Klasifikasi Model")
            sampel = pd.DataFrame([[ph, suhu, rasa, aroma, lemak, keruh, warna]], columns=feature_cols)
            sampel_scaled = scaler.transform(sampel)
            prediksi = model.predict(sampel_scaled)[0]
            proba = model.predict_proba(sampel_scaled)[0]

            if prediksi == 2:
                st.markdown(f"""
                <div class="result-card result-high">
                    <div class="result-title">✅ KUALITAS TINGGI (HIGH)</div>
                    <p class="result-desc">Sampel susu memenuhi standar mutu optimal (pH seimbang, bebas bau menyimpang, dan kejernihan terjaga). Tingkat keyakinan tetangga KNN: <b>{proba[2]*100:.1f}%</b>.</p>
                </div>
                """, unsafe_allow_html=True)
            elif prediksi == 1:
                st.markdown(f"""
                <div class="result-card result-medium">
                    <div class="result-title">⚠️ KUALITAS SEDANG (MEDIUM)</div>
                    <p class="result-desc">Sampel susu masih layak konsumsi namun memiliki penurunan pada beberapa indikator sensorik/lemak. Tingkat keyakinan tetangga KNN: <b>{proba[1]*100:.1f}%</b>.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card result-low">
                    <div class="result-title">❌ KUALITAS RENDAH (LOW)</div>
                    <p class="result-desc">Sampel susu terindikasi mengalami penurunan mutu signifikan (keasaman/suhu ekstrem atau kekeruhan tinggi). Tingkat keyakinan tetangga KNN: <b>{proba[0]*100:.1f}%</b>.</p>
                </div>
                """, unsafe_allow_html=True)

            st.write("")
            with st.container(border=True):
                st.markdown("**Distribusi Probabilitas Tetangga Terdekat ($k=3$)**")
                prob_df = pd.DataFrame({
                    "Kategori": ["Low (Rendah)", "Medium (Sedang)", "High (Tinggi)"],
                    "Probabilitas (%)": [proba[0] * 100, proba[1] * 100, proba[2] * 100]
                })
                fig_prob = px.bar(
                    prob_df, x="Probabilitas (%)", y="Kategori", orientation="h",
                    color="Kategori",
                    color_discrete_map={
                        "Low (Rendah)": "#ef4444",
                        "Medium (Sedang)": "#f59e0b",
                        "High (Tinggi)": "#10b981"
                    },
                    range_x=[0, 105],
                    text=prob_df["Probabilitas (%)"].apply(lambda v: f"{v:.1f}%")
                )
                fig_prob.update_layout(
                    height=210, showlegend=False,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title=None, yaxis_title=None
                )
                st.plotly_chart(fig_prob, use_container_width=True)

    # TAB 2: EVALUASI MODEL
    with tab_eval:
        col_cm, col_rep = st.columns([1, 1.15], gap="large")
        target_names = ["Low (Rendah)", "Medium (Sedang)", "High (Tinggi)"]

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
            fig_cm.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_rep:
            st.markdown("#### Classification Report")
            report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
            rep_df = pd.DataFrame(report_dict).transpose().round(3)
            st.dataframe(rep_df, use_container_width=True, height=235)
            st.info("💡 **Catatan Evaluasi:** Penggunaan *StandardScaler* dan metrik jarak *Manhattan* pada $k=3$ menghasilkan pemisahan kelas yang sangat presisi tanpa bias pada fitur berskala besar seperti `Colour` (240–255) maupun `Temprature`.")

    # TAB 3: EKSPLORASI DATASET
    with tab_data:
        col_d1, col_d2 = st.columns([1.4, 1], gap="large")
        with col_d1:
            st.markdown("#### Pratinjau Sampel Dataset (`milknew.csv`)")
            st.dataframe(df.head(25), use_container_width=True, height=340)
        with col_d2:
            st.markdown("#### Proporsi Kelas Kualitas Susu")
            counts = df["Grade"].value_counts().reset_index()
            counts.columns = ["Grade", "Jumlah"]
            fig_pie = px.pie(
                counts, names="Grade", values="Jumlah", hole=0.45,
                color="Grade",
                color_discrete_map={"low": "#ef4444", "medium": "#f59e0b", "high": "#10b981"}
            )
            fig_pie.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

# Mengganti teks bawaan "Streamlit" di tab/sidebar menjadi "MilkGrade"
pg = st.navigation([
    st.Page(render_dashboard, title="MilkGrade", icon="🥛")
])
pg.run()
