import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="Klasifikasi Kualitas Susu Sapi (KNN)",
    page_icon="🥛",
    layout="wide"
)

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

df, feature_cols, scaler, model, cv_acc, test_acc, y_test, y_pred = load_and_train_model()

st.title("🥛 Sistem Klasifikasi Kualitas Susu Sapi")
st.markdown("Implementasi algoritma **K-Nearest Neighbors (KNN)** dengan konfigurasi optimal **$k = 3$** dan **Manhattan Distance**.")

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Total Sampel Dataset", f"{len(df):,} sampel")
col_m2.metric("Akurasi 5-Fold CV", f"{cv_acc * 100:.2f}%")
col_m3.metric("Akurasi Data Uji (20%)", f"{test_acc * 100:.2f}%")

st.divider()

tab_pred, tab_eval, tab_data = st.tabs(["🔍 Prediksi Kualitas Susu", "📊 Evaluasi Model", "📁 Eksplorasi Dataset"])

with tab_pred:
    st.subheader("Masukkan Parameter Pengujian Sampel Susu")
    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)
        with c1:
            ph = st.slider("Tingkat Keasaman (pH)", min_value=3.0, max_value=9.5, value=6.6, step=0.1)
            suhu = st.number_input("Suhu Susu (°C)", min_value=30, max_value=95, value=35, step=1)
            warna = st.slider("Spektrum Warna (240 - 255)", min_value=240, max_value=255, value=254, step=1)
        with c2:
            rasa = st.selectbox("Rasa Susu (Taste)", options=[1, 0], format_func=lambda x: "1 - Normal / Baik" if x == 1 else "0 - Tidak Normal / Asam")
            aroma = st.selectbox("Aroma Susu (Odor)", options=[1, 0], format_func=lambda x: "1 - Normal / Segar" if x == 1 else "0 - Menyimpang")
            lemak = st.selectbox("Kadar Lemak (Fat)", options=[1, 0], format_func=lambda x: "1 - Optimal" if x == 1 else "0 - Rendah")
            keruh = st.selectbox("Kekeruhan (Turbidity)", options=[0, 1], format_func=lambda x: "0 - Jernih / Normal" if x == 0 else "1 - Keruh / Ada Endapan")

        submit = st.form_submit_button("Prediksi Kualitas Susu", type="primary", use_container_width=True)

    if submit:
        sampel = pd.DataFrame([[ph, suhu, rasa, aroma, lemak, keruh, warna]], columns=feature_cols)
        prediksi = model.predict(scaler.transform(sampel))[0]
        proba = model.predict_proba(scaler.transform(sampel))[0]

        if prediksi == 2:
            st.success(f"### Hasil Klasifikasi: HIGH (Kualitas Tinggi) — Keyakinan {proba[2]*100:.1f}%")
        elif prediksi == 1:
            st.warning(f"### Hasil Klasifikasi: MEDIUM (Kualitas Sedang) — Keyakinan {proba[1]*100:.1f}%")
        else:
            st.error(f"### Hasil Klasifikasi: LOW (Kualitas Rendah) — Keyakinan {proba[0]*100:.1f}%")

with tab_eval:
    st.subheader("Performa Model KNN (k=3, Manhattan)")
    target_names = ["Low (Rendah)", "Medium (Sedang)", "High (Tinggi)"]
    report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    st.markdown("**Classification Report (Data Uji):**")
    st.dataframe(pd.DataFrame(report_dict).transpose().round(3), use_container_width=True)

    st.markdown("**Confusion Matrix:**")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=[f"Aktual: {n}" for n in target_names], columns=[f"Prediksi: {n}" for n in target_names])
    st.dataframe(cm_df, use_container_width=True)

with tab_data:
    st.subheader("Pratinjau Dataset (`milknew.csv`)")
    st.dataframe(df.head(20), use_container_width=True)
    st.bar_chart(df["Grade"].value_counts())
