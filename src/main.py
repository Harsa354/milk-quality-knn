import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def main():
    # 1. Load Dataset
    df = pd.read_csv("data/milknew.csv")
    X = df.drop("Grade", axis=1)
    y = df["Grade"].map({"low": 0, "medium": 1, "high": 2})

    # 2. Stratified Split & Scaling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Validasi Cross-Validation (k=3, Manhattan)
    model = KNeighborsClassifier(n_neighbors=3, metric="manhattan")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")
    print(f"Rata-rata Akurasi 5-Fold CV : {cv_scores.mean() * 100:.2f}%")

    # 4. Pelatihan & Evaluasi Data Uji
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    target_names = ["Low (Rendah)", "Medium (Sedang)", "High (Tinggi)"]

    print(f"Akurasi Data Uji            : {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print("=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("=== CONFUSION MATRIX ===")
    print(confusion_matrix(y_test, y_pred))

    # 5. Simulasi Prediksi Interaktif
    print("\n=== SIMULASI PREDIKSI KUALITAS SUSU ===")
    reverse_map = {0: "LOW (Rendah)", 1: "MEDIUM (Sedang)", 2: "HIGH (Tinggi)"}
    try:
        ph = float(input("Masukkan pH (contoh 6.6)            : "))
        suhu = float(input("Masukkan Suhu °C (contoh 35)        : "))
        rasa = int(input("Rasa normal? (1=Ya, 0=Tidak)        : "))
        aroma = int(input("Aroma normal? (1=Ya, 0=Tidak)       : "))
        lemak = int(input("Lemak optimal? (1=Ya, 0=Tidak)      : "))
        keruh = int(input("Kekeruhan tinggi? (1=Ya, 0=Tidak)   : "))
        warna = float(input("Nilai Warna 240-255 (contoh 254)    : "))

        sampel = pd.DataFrame([[ph, suhu, rasa, aroma, lemak, keruh, warna]], columns=X.columns)
        hasil = model.predict(scaler.transform(sampel))[0]
        print(f"\n>> Hasil Klasifikasi Kualitas Susu: {reverse_map[hasil]}")
    except ValueError:
        print("Input tidak valid, pastikan memasukkan angka sesuai format.")

if __name__ == "__main__":
    main()