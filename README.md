# TirtaCerdas

### Klasifikasi dan Penjelasan Kondisi Kualitas Air Berbasis Machine Learning

TirtaCerdas adalah prototipe aplikasi web lokal berbasis **Streamlit** dan **Scikit-Learn** untuk melakukan skrining awal kondisi kualitas air berdasarkan parameter fisik-kimia. Sistem memprediksi apakah sampel air **Memenuhi Kriteria Awal** (`1`) atau **Tidak Memenuhi Kriteria / Perlu Pengolahan** (`0`), lalu menampilkan probabilitas keyakinan, penjelasan faktor pemicu utama, peringatan zona ambigu, serta rekomendasi tindakan awal.

Proyek ini dikembangkan sebagai Proyek Akhir Mata Kuliah Machine Learning, Program Studi Informatika, Fakultas Teknik, Universitas Bengkulu, 2026.

> **Catatan penggunaan:** TirtaCerdas merupakan prototipe alat bantu skrining awal untuk keperluan non-konsumsi (seperti pemantauan lingkungan lokal, irigasi, atau perikanan). Sistem **bukan** pengganti uji maupun sertifikasi kelayakan air minum resmi dari laboratorium terakreditasi.

## 1. Latar Belakang

Penilaian awal kondisi kualitas air sering dilakukan secara manual dengan membaca angka parameter fisik-kimia satu per satu atau membandingkannya dengan tabel ambang batas sederhana. Pendekatan tersebut kurang efisien dan rentan keliru ketika parameter saling bertolak belakang atau berada di sekitar batas acuan.

TirtaCerdas dikembangkan untuk membantu pengguna melakukan skrining awal secara terstruktur dengan memadukan model klasifikasi *Machine Learning* (bebas kebocoran data *preprocessing*), deduplikasi lintas dataset, ringkasan kontribusi fitur, kalibrasi *threshold* keputusan, dan saran penanganan awal.

## 2. Fitur Utama

### 2.1 Klasifikasi kondisi air & kalibrasi threshold

* Memprediksi status awal sampel air (`0` = Tidak Memenuhi Kriteria / Perlu Pengolahan, `1` = Memenuhi Kriteria Awal).
* Menampilkan tingkat keyakinan/probabilitas prediksi serta peringatan **Zona Ambigu** saat probabilitas berada dekat dengan ambang keputusan ($\pm 0{,}08$).
* Menyediakan *slider* **Ambang Keputusan (Threshold)** di *sidebar* dengan nilai bawaan otomatis dari hasil kalibrasi *Cross-Validation* (`best_threshold`).

### 2.2 Rekomendasi tindakan awal

| Kondisi terdeteksi | Contoh tindakan awal |
| :--- | :--- |
| pH terlalu asam ($< 6{,}5$) atau basa ($> 8{,}5$) | Netralisasi bertahap (mis. kapur pertanian/filter kalsit) atau aerasi sesuai kebutuhan. |
| Kekeruhan tinggi ($> 4{,}5$ NTU) | Sedimentasi awal atau filtrasi pasir-kerikil. |
| Padatan terlarut tinggi ($> 25{.}000$ ppm) | Pertimbangkan filtrasi membran/RO atau pengenceran sumber air. |
| Kloramin / Trihalomethanes tinggi | Gunakan filtrasi karbon aktif untuk menurunkan residu senyawa kimia. |

### 2.3 Penjelasan faktor pemicu prediksi

* Menampilkan ringkasan **3 Faktor Pemicu Utama** langsung di area keputusan agar mudah dibaca.
* Mengurutkan seluruh parameter berdasarkan kombinasi bobot *feature importance* model dan deviasi nilai input terhadap statistik data latih.
* Menyajikan status tiap parameter terhadap rentang acuan agar pengguna memahami alasan di balik keputusan model.

### 2.4 Skenario uji cepat (*preset*)

*Sidebar* menyediakan skenario cepat (**Input Manual**, **Contoh Air Baik (Normal)**, **Contoh Air Keruh & Asam**, dan **Kasus Batas (Edge Case)**) untuk mempermudah demonstrasi dan pengujian pengguna.

### 2.5 Visualisasi eksplorasi data (EDA)

Menyediakan visualisasi distribusi kelas target, matriks korelasi linear antarvariabel, dan sebaran parameter utama per kelas.

| Distribusi Target | Korelasi Fitur | Boxplot Parameter |
| :---: | :---: | :---: |
| ![Distribusi kelas target](outputs/eda_1_distribusi_target.png) | ![Matriks korelasi fitur](outputs/eda_2_korelasi_fitur.png) | ![Boxplot parameter per kelas](outputs/eda_3_boxplot_parameter.png) |

### 2.6 Perbandingan model, metadata dataset & analisis kesalahan

Menampilkan tabel metrik evaluasi (*CV F1-Score*, *Test Accuracy*, *Test F1-Score*, *Test ROC-AUC*), ringkasan dataset aktif (nama file termuat, jumlah baris mentah gabungan, dan jumlah baris unik setelah deduplikasi), serta *threshold* optimal hasil kalibrasi CV.

## 3. Pengguna dan Ruang Lingkup

| Pengguna sasaran | Tujuan |
| :--- | :--- |
| Pengelola lingkungan / pembudidaya | Melakukan skrining awal kondisi air sebelum pemakaian non-konsumsi. |
| Mahasiswa / evaluator | Memeriksa alur eksperimen, integrasi multi-dataset, deduplikasi, revisi, dan keterbatasan prototipe. |

**Ruang lingkup prototipe:**

* Menggunakan kumpulan dataset publik kualitas air tanpa data pribadi individu.
* Dapat dijalankan secara lokal menggunakan Streamlit maupun melalui Jupyter Notebook / Google Colab.
* Tidak menerbitkan sertifikat kelayakan air minum.

## 4. Alur Sistem

1. **Memuat & menormalisasi multi-dataset** — membaca berkas CSV dari `DATA_PATHS` (`water_potability.csv`, `water_quality.csv`, dan `water_potability-updated.csv`), menyelaraskan nama kolom via `normalize_columns()`, dan menghapus duplikat berbasis pembulatan 4 desimal agar tidak terjadi *data leakage* lintas sumber.
2. **Eksplorasi data (EDA)** — memeriksa nilai kosong dan menyimpan 3 grafik ke `outputs/`.
3. **Pemisahan data** — melakukan *stratified train-test split* (80:20) **sebelum** imputasi dan *scaling* berparameter.
4. **Rekayasa fitur domain** — menambahkan jumlah nilai kosong per baris dan jarak `ph` dari titik netral `7.0` melalui `FunctionTransformer` di dalam `Pipeline`.
5. **Pelatihan & perbandingan** — melatih *baseline* kelas mayoritas, *Random Forest*, dan *Gradient Boosting* dengan *Stratified 5-Fold Cross-Validation*.
6. **Kalibrasi threshold & analisis kesalahan** — mencari *threshold* optimal via `cross_val_predict` pada data latih, lalu meninjau kesalahan pada data uji.
7. **Penyimpanan artefak** — menyimpan model ke `models/water_model.joblib` dan statistik/metrik/metadata dataset/`best_threshold` ke `models/metadata.json`.
8. **Inferensi & penjelasan** — pengguna memasukkan parameter di `app.py`, lalu sistem menampilkan status, 3 faktor utama, peringatan zona ambigu, rekomendasi awal, serta ringkasan dataset aktif.

## 5. Metode dan Teknologi

### 5.1 Fitur masukan

* 9 fitur asli: `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`.
* 2 fitur turunan domain: jumlah nilai kosong per baris (*missing count*, bernilai `0` untuk baris dari dataset yang sudah terimputasi) dan jarak absolut `ph` dari `7.0` (`|ph - 7.0|`).
* Target: `Potability` (`0` / `1`).

### 5.2 Model yang dibandingkan

| Metode | Peran |
| :--- | :--- |
| Baseline (`DummyClassifier`) | Acuan prediksi kelas mayoritas. |
| Random Forest | Model *ensemble* berbasis pohon keputusan (`class_weight="balanced"`). |
| Gradient Boosting | Model *boosting* untuk menangkap pola non-linear. |

### 5.3 Teknologi

| Teknologi | Penggunaan |
| :--- | :--- |
| Python | Bahasa pemrograman utama. |
| Pandas & NumPy | Pengolahan data tabular, normalisasi kolom, dan deduplikasi. |
| Scikit-learn | `Pipeline`, `FunctionTransformer`, `SimpleImputer`, `StandardScaler`, validasi, dan metrik evaluasi. |
| Matplotlib & Seaborn | Visualisasi EDA dan analisis distribusi. |
| Joblib | Penyimpanan *pipeline* model terlatih. |
| Streamlit | Antarmuka aplikasi web lokal. |
| Jupyter Notebook / Google Colab | Eksperimen, pelatihan model, dan alternatif menjalankan aplikasi. |

## 6. Prasyarat dan Instalasi

### 6.1 Prasyarat

* Python 3.x dan `pip` (untuk menjalankan secara lokal).
* Akun Google / Google Colab (jika ingin menjalankan melalui *notebook* tanpa instalasi lokal).
* Git (opsional, untuk *clone* repositori).
* Browser web.

### 6.2 Cara A: Menjalankan secara Lokal (Terminal / VS Code)

1. **Clone repositori:**
   ```bash
   git clone <URL_REPOSITORY>
   cd ML
   ```

2. **Buat dan aktifkan virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Pada macOS/Linux gunakan `source .venv/bin/activate`).*

3. **Instal dependensi:**
   ```bash
   python -m pip install -r requirements.txt
   ```
   *(Jika belum ada `requirements.txt`: `python -m pip install streamlit scikit-learn joblib pandas numpy matplotlib seaborn`).*

4. **Siapkan dataset & latih model:**
   Pastikan berkas tersedia di folder `data/`:
   * `data/water_potability.csv`
   * `data/water_quality.csv`
   * `data/water_potability-updated.csv`

   Lalu jalankan:
   ```bash
   python train.py
   ```
   Perintah ini menghasilkan grafik di `outputs/` serta `models/water_model.joblib` dan `models/metadata.json`.

5. **Jalankan aplikasi Streamlit:**
   ```bash
   python -m streamlit run app.py
   ```
   Buka alamat lokal yang ditampilkan Streamlit (umumnya `http://localhost:8501`).

### 6.3 Cara B: Menjalankan melalui Notebook (Jupyter / Google Colab)

Metode ini direkomendasikan apabila Anda tidak ingin melakukan konfigurasi Python lokal di komputer Anda.

1. **Siapkan folder di Google Drive:**
   Unggah folder proyek (`data/water_potability.csv`, `data/water_quality.csv`, `data/water_potability-updated.csv`, `train.py`, dan `app.py`) ke Google Drive, misalnya di lokasi `MyDrive/ML/`.

2. **Hubungkan Google Drive & masuk ke direktori proyek:**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')

   %cd /content/drive/MyDrive/ML
   ```

3. **Instal dependensi yang dibutuhkan:**
   ```python
   !pip install -q streamlit scikit-learn joblib pandas numpy matplotlib seaborn
   ```

4. **Jalankan pelatihan model (`train.py`):**
   ```python
   !python train.py
   ```

5. **Jalankan antarmuka Streamlit dari Notebook (Cloudflared):**
   ```python
   !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
   !chmod +x cloudflared
   !streamlit run app.py --server.port 8501 &>/content/logs.txt &
   !./cloudflared tunnel --url http://localhost:8501
   ```
   Buka tautan `https://*.trycloudflare.com` yang muncul di output sel.

6. **Alternatif buka Run.ipynb:**
  Buka Run.ipynb di notebook dan jalankan perintahnya


## 7. Struktur Folder

```text
ML/
├── data/
│   ├── water_potability.csv
│   ├── water_quality.csv
│   └── water_potability-updated.csv
├── models/
│   ├── water_model.joblib
│   └── metadata.json
├── outputs/
│   ├── eda_1_distribusi_target.png
│   ├── eda_2_korelasi_fitur.png
│   └── eda_3_boxplot_parameter.png
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

| File / Folder | Fungsi |
| :--- | :--- |
| `train.py` | Memuat & mendeduplikasi multi-dataset, EDA, *split* data, *feature engineering* domain, *pipeline* preprocessing, perbandingan model, kalibrasi *threshold*, analisis kesalahan, dan penyimpanan artefak. |
| `app.py` | Antarmuka Streamlit, input parameter, *slider threshold*, prediksi, peringatan zona ambigu, ringkasan 3 faktor utama, rekomendasi, metadata dataset aktif, dan tabel evaluasi. |
| `data/` | Menyimpan berkas CSV dataset sumber. |
| `models/` | Menyimpan model terlatih dan metadata statistik/metrik/dataset/`best_threshold`. |
| `outputs/` | Menyimpan grafik hasil EDA. |
| `requirements.txt` | Daftar dependensi Python. |

## 8. Dataset dan Pengolahan Data

Sistem mengintegrasikan tiga berkas CSV dengan skema fitur dan target yang sama:

* `water_potability.csv` (3.276 baris; memiliki nilai kosong pada `Sulfate` 781, `ph` 491, dan `Trihalomethanes` 162).
* `water_quality.csv` (3.276 baris; memiliki struktur dan nilai kosong yang sama serta tumpang tindih tinggi dengan `water_potability.csv`).
* `water_potability-updated.csv` (9.154 baris; 0 nilai kosong / sudah terimputasi sebelumnya).

**Pencegahan *data leakage* & deduplikasi:**

* Seluruh baris yang digabung dideduplikasi menggunakan pembulatan 4 desimal pada fitur dan target (`round(4)`) sebelum pemisahan data latih-uji agar salinan atau baris nyaris kembar tidak bocor ke set evaluasi.
* Pembagian data latih (80%) dan data uji (20%, *stratified*) dilakukan sebelum proses imputasi dan *scaling*.
* Nilai hilang ditangani menggunakan `SimpleImputer(strategy="median")` dan fitur dinormalisasi menggunakan `StandardScaler` di dalam `Pipeline`.

## 9. Eksperimen dan Evaluasi Model

### 9.1 Acuan hasil awal (1 dataset, sebelum revisi threshold)

| Model | CV F1-Score | Test Accuracy | Test F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Kelas Mayoritas) | 0.0000 | 0.6098 | 0.0000 | 0.5000 |
| **Random Forest** | **0.4759** | **0.6570** | **0.4444** | **0.6731** |
| Gradient Boosting | 0.3797 | 0.6570 | 0.3733 | 0.6588 |

### 9.2 Evaluasi multi-dataset & kalibrasi threshold

* Menjalankan `train.py` versi 3 dataset akan memperbarui tabel metrik, `best_threshold`, `loaded_datasets`, `raw_rows_combined`, dan `unique_rows_after_dedup` di dalam `models/metadata.json`.
* Nilai metrik terbaru dapat langsung ditinjau pada tab **Performa & Evaluasi Model** di `app.py` maupun log terminal hasil pelatihan.

## 10. Tampilan dan Petunjuk Penggunaan

### 10.1 Visualisasi artefak EDA

| Distribusi Target | Korelasi Fitur | Boxplot Parameter |
| :---: | :---: | :---: |
| ![Distribusi kelas target](outputs/eda_1_distribusi_target.png) | ![Matriks korelasi fitur](outputs/eda_2_korelasi_fitur.png) | ![Boxplot parameter per kelas](outputs/eda_3_boxplot_parameter.png) |

### 10.2 Petunjuk penggunaan

1. Pastikan `python train.py` sudah dijalankan (lokal atau notebook) sehingga `models/water_model.joblib` dan `models/metadata.json` tersedia.
2. Jalankan aplikasi menggunakan `streamlit run app.py` (lokal) atau tautan Cloudflared dari Google Colab.
3. Pilih **Skenario Cepat** atau isi 9 parameter kualitas air di *sidebar*.
4. Sesuaikan **Ambang Keputusan (Threshold)** bila diperlukan.
5. Klik **Analisis Kondisi Air** lalu tinjau status, peringatan zona ambigu, 3 faktor pemicu utama, dan rekomendasi.
6. Buka tab **Performa & Evaluasi Model** untuk memeriksa metrik perbandingan, *threshold* optimal, dan ringkasan dataset aktif.


### 10.3 Menggunakan Sistem Revisi
1. Buka Folder Revisi
2. Hapus Kurung dan Kata Revisi di File
3. Taruh File sesuai dengan tempat file sistem yang lama

## 11. Pengujian Pengguna dan Keterbatasan

* **Keterbatasan:**
  * Penggabungan dataset dengan tingkat tumpang tindih tinggi (`water_potability.csv` dan `water_quality.csv`) serta dataset hasil pra-imputasi (`water_potability-updated.csv`) memerlukan deduplikasi ketat agar evaluasi tetap jujur.
  * Fitur `missing_count` bernilai `0` pada baris dari `water_potability-updated.csv`.
  * Ambang acuan rekomendasi bersifat indikatif dan belum divalidasi untuk sertifikasi air minum atau sensor *real-time*.

## 12. Referensi

1. Pedregosa, F., dkk. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
2. Streamlit. *Dokumentasi Streamlit*. https://docs.streamlit.io
3. Kaggle. [*Water Potability Detection Dataset*](https://www.kaggle.com/datasets/fadikaram/water-potability-detection-dataset). 
4. Kaggle. [*Water Quality & Potability Dataset*](https://www.kaggle.com/datasets/tusharpaul2001/crop-water-management-and-quality/data). 
5. Kaggle. *[Water Potability Dataset](https://www.kaggle.com/datasets/devanshibavaria/water-potability-dataset-with-10-parameteres)*. 

## Penggunaan AI generatif
Draf awal rancangan, kode, dan dokumen dibantu AI. 
