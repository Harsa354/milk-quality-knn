# 🥛 MilkGrade — Sistem Klasifikasi Kondisi Oksidasi Susu Mentah (KNN)

Aplikasi web interaktif berbasis **Streamlit** dan **K-Nearest Neighbors (KNN)** untuk mengklasifikasikan kondisi oksidasi susu mentah ke dalam dua kategori (**Not Oxidized** dan **Oxidized**) berdasarkan lima parameter kimia dan sel somatik susu.

---

## 👥 Tim Pengembang
**Tugas Besar Kecerdasan Buatan**
1. **Mohammad Harsa Avava** (`101032430004`)
2. **Azmi Lazimatun Ni'mah** (`101032400158`)
3. **Rika Devi Saputri** (`101032400212`)

---

## 📊 Dataset & Parameter Uji
Dataset menggunakan **NYS Raw Milk Quality** (`Final_Data_All_Farm.csv`) dari Hugging Face (`food-ai-nexus/raw-milk-quality-nys-farms`) yang telah dibersihkan dari nilai kosong (*missing values*) dan duplikat.

| Parameter | Nama Kolom | Satuan | Keterangan |
| :--- | :--- | :--- | :--- |
| **Kadar Laktosa** | `lactose` | `%` | Kandungan gula susu yang menurun saat terjadi degradasi/infeksi |
| **Kadar Protein** | `protein` | `%` | Kandungan protein total dalam susu mentah |
| **Lemak Susu** | `bf` | `%` | Kadar *butterfat* (lemak susu) |
| **Total Padatan** | `solids` | `%` | Akumulasi padatan total (*total solids*) dalam susu |
| **Sel Somatik** | `scc` | `sel/mL` | *Somatic Cell Count* sebagai indikator kesehatan ambing & risiko oksidasi |

### Kategori Target (`Condition`)
* **`Not Oxidized` (Tidak Teroksidasi):** Komposisi laktosa, protein, lemak, padatan, dan sel somatik berada pada kondisi normal dan stabil.
* **`Oxidized` (Teroksidasi):** Susu mentah terindikasi mengalami degradasi/oksidasi akibat tingginya jumlah sel somatik (`scc > 200.000 sel/mL`) atau penurunan kadar laktosa (`lactose < 4,65%`).

---

## ⚙️ Metodologi Pemodelan
1. **Data Cleaning:** Seleksi 5 fitur utama, penghapusan *missing values*, dan deduplikasi sampel.
2. **Data Splitting:** Pembagian dataset secara *stratified* dengan rasio **80% data latih** dan **20% data uji**.
3. **Feature Scaling:** Normalisasi fitur menggunakan `StandardScaler` agar rentang nilai `scc` (puluhan hingga ratusan ribu) seimbang dengan fitur persentase (`lactose`, `protein`, `bf`, `solids`).
4. **Hyperparameter Tuning:** Evaluasi nilai $k$ ganjil (`3, 5, 7, 9`) menggunakan **5-Fold Stratified Cross-Validation** dengan metrik jarak **Manhattan ($L_1$)**.

---

## 🚀 Cara Menjalankan Secara Lokal

1. **Clone repositori ini:**
   ```bash
   git clone [https://github.com/Harsa354/milk-quality-knn.git](https://github.com/Harsa354/milk-quality-knn.git)
   cd milk-quality-knn
