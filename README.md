# Klasifikasi Kualitas Susu Sapi Menggunakan K-Nearest Neighbors (KNN)

Tugas Besar Mata Kuliah Kecerdasan Buatan — Semester Ganjil 2026/2027, Universitas Telkom.

## Anggota Kelompok
1. **Mohammad Harsa Avava** (NIM: 101032430004)
2. **Rika Devi Saputri** (NIM: 101032400212)
3. **Azmi Lazimatun** (NIM: 101032400158)

## Deskripsi Proyek
Sistem ini mengklasifikasikan kualitas susu sapi ke dalam tiga kategori (**Low**, **Medium**, dan **High**) berdasarkan tujuh parameter fisik-kimia menggunakan algoritma **K-Nearest Neighbors (KNN)**:
- `pH` (tingkat keasaman)
- `Temprature` (suhu dalam °C)
- `Taste` (rasa: 1 = normal, 0 = tidak normal)
- `Odor` (aroma: 1 = normal, 0 = menyimpang)
- `Fat` (kandungan lemak: 1 = optimal, 0 = rendah)
- `Turbidity` (kekeruhan: 1 = keruh, 0 = jernih)
- `Colour` (spektrum warna: 240–255)

## Sumber Dataset
- **Dataset:** Milk Quality Prediction (`1.059` sampel)
- **Sumber:** [Kaggle - Milk Quality Prediction](https://www.kaggle.com/datasets/cpluzshrijayan/milkquality)

## Cara Menjalankan Program
1. Clone repositori ini:
   ```bash
   git clone [https://github.com/Harsa354/milk-quality-knn.git](https://github.com/Harsa354/milk-quality-knn.git)
   cd milk-quality-knn
