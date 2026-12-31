import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load & Bersihkan Data (Sesuai Google Colab: 526 sampel)
raw_df = pd.read_csv("data/Final_Data_All_Farm.csv")
cols = ["lactose", "protein", "bf", "solids", "scc"]

df = raw_df[cols + ["Attributes"]].dropna().drop_duplicates().copy()
df["Condition"] = df["Attributes"].astype(str).str.strip().apply(
    lambda v: "Oxidized" if v.lower() == "oxidized" else "Not Oxidized"
)

X = df[cols]
y = df["Condition"].map({"Not Oxidized": 0, "Oxidized": 1})

print(f"Total sampel bersih: {len(df)}")

# 2. Split Data & Scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Cari Nilai k Terbaik (Euclidean)
best_k, best_cv = 5, 0.0
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for k in [1, 3, 5, 7, 9]:
    knn_temp = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    score = cross_val_score(make_pipeline(StandardScaler(), knn_temp), X_train, y_train, cv=cv, scoring="accuracy").mean()
    print(f"k = {k} | CV Accuracy (Euclidean): {score * 100:.2f}%")
    if score > best_cv:
        best_cv = score
        best_k = k

# 4. Latih Model Terbaik & Evaluasi
model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

print(f"\nModel Terbaik: k = {best_k} (Euclidean)")
print(f"Akurasi Data Uji: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Oxidized", "Oxidized"]))

# 5. Simulasi Prediksi Interaktif
print("\n=== SIMULASI PREDIKSI OKSIDASI SUSU MENTAH ===")
reverse_map = {0: "Not Oxidized (Tidak Teroksidasi)", 1: "Oxidized (Teroksidasi)"}
try:
    lactose = float(input("Masukkan kadar Lactose (%) (contoh 4.82)   : "))
    protein = float(input("Masukkan kadar Protein (%) (contoh 3.18)   : "))
    bf = float(input("Masukkan kadar Butterfat (%) (contoh 3.90) : "))
    solids = float(input("Masukkan kadar Solids (%) (contoh 12.85)   : "))
    scc = float(input("Masukkan nilai SCC (contoh 110000)         : "))

    sampel = pd.DataFrame([[lactose, protein, bf, solids, scc]], columns=cols)
    sampel_scaled = scaler.transform(sampel)
    hasil = model.predict(sampel_scaled)[0]
    proba = model.predict_proba(sampel_scaled)[0]

    print(f"\nHasil Prediksi : {reverse_map[hasil]}")
    print(f"Keyakinan      : {proba[hasil] * 100:.1f}%")
except ValueError:
    print("Input tidak valid. Masukkan angka saja.")
