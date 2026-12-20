# TirtaCerdas

### Klasifikasi dan Penjelasan Kondisi Kualitas Air Berbasis Machine Learning

TirtaCerdas adalah prototipe aplikasi web lokal berbasis **Streamlit** dan **Scikit-Learn** untuk melakukan skrining awal kondisi kualitas air berdasarkan parameter fisik-kimia. Sistem memprediksi apakah sampel air **Memenuhi Kriteria Awal** (`1`) atau **Tidak Memenuhi Kriteria / Perlu Pengolahan** (`0`), lalu menampilkan probabilitas keyakinan, penjelasan faktor pemicu utama, serta rekomendasi tindakan awal.

Proyek ini dikembangkan sebagai Proyek Akhir Mata Kuliah Machine Learning, Program Studi Informatika, Fakultas Teknik, Universitas Bengkulu, 2026.

> **Catatan penggunaan:** TirtaCerdas merupakan prototipe alat bantu skrining awal untuk keperluan non-konsumsi (seperti pemantauan lingkungan lokal, irigasi, atau perikanan). Sistem **bukan** pengganti uji maupun sertifikasi kelayakan air minum resmi dari laboratorium terakreditasi.

## 1. Latar Belakang

Penilaian awal kondisi kualitas air sering dilakukan secara manual dengan membaca angka parameter fisik-kimia satu per satu atau membandingkannya dengan tabel ambang batas sederhana. Pendekatan tersebut kurang efisien dan rentan keliru ketika parameter saling bertolak belakang atau berada di sekitar batas acuan.

TirtaCerdas dikembangkan untuk membantu pengguna melakukan skrining awal secara terstruktur dengan memadukan model klasifikasi *Machine Learning* (bebas kebocoran data *preprocessing*), ringkasan kontribusi fitur, kalibrasi *threshold* keputusan, dan saran penanganan awal.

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

### 2.6 Perbandingan model dan analisis kesalahan

Menampilkan tabel metrik evaluasi (*CV F1-Score*, *Test Accuracy*, *Test F1-Score*, *Test ROC-AUC*), *classification report*, *confusion matrix*, serta ringkasan rata-rata fitur pada sampel uji yang salah diprediksi.

## 3. Pengguna dan Ruang Lingkup

| Pengguna sasaran | Tujuan |
| :--- | :--- |
| Pengelola lingkungan / pembudidaya | Melakukan skrining awal kondisi air sebelum pemakaian non-konsumsi. |
| Mahasiswa / evaluator | Memeriksa alur eksperimen, perbandingan model, revisi, dan keterbatasan prototipe. |

**Ruang lingkup prototipe:**

* Menggunakan dataset publik *Water Potability* tanpa data pribadi individu.
* Dapat dijalankan secara lokal menggunakan Streamlit maupun melalui Jupyter Notebook / Google Colab.
* Tidak menerbitkan sertifikat kelayakan air minum.

## 4. Alur Sistem

1. **Memuat dataset** — membaca `data/water_potability.csv` (3.276 baris, 10 kolom).
2. **Eksplorasi data (EDA)** — memeriksa nilai kosong dan menyimpan 3 grafik ke `outputs/`.
3. **Pemisahan data** — melakukan *stratified train-test split* (80:20) **sebelum** imputasi dan *scaling* berparameter untuk mencegah *data leakage*.
4. **Rekayasa fitur domain (revisi)** — menambahkan jumlah nilai kosong per baris dan jarak `ph` dari titik netral `7.0` melalui `FunctionTransformer` di dalam `Pipeline`.
5. **Pelatihan & perbandingan** — melatih *baseline* kelas mayoritas, *Random Forest*, dan *Gradient Boosting* dengan *Stratified 5-Fold Cross-Validation*.
6. **Kalibrasi threshold & analisis kesalahan** — mencari *threshold* optimal via `cross_val_predict` pada data latih untuk meningkatkan *recall* kelas `1`, lalu meninjau kesalahan pada data uji.
7. **Penyimpanan artefak** — menyimpan model ke `models/water_model.joblib` dan statistik/metrik/`best_threshold` ke `models/metadata.json`.
8. **Inferensi & penjelasan** — pengguna memasukkan parameter di `app.py`, lalu sistem menampilkan status, 3 faktor utama, peringatan zona ambigu, dan rekomendasi awal.

## 5. Metode dan Teknologi

### 5.1 Fitur masukan

* 9 fitur asli: `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`.
* 2 fitur turunan domain (revisi): jumlah nilai kosong per baris (*missing count*) dan jarak absolut `ph` dari `7.0` (`|ph - 7.0|`).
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
| Pandas & NumPy | Pengolahan data tabular dan operasi numerik. |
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
   cd water-quality-ml
   ```

2. **Buat dan aktifkan virtual environment:**
   ```bash
   python -m venv .venv
   ```
   * **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```
   * **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```

3. **Instal dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Siapkan dataset & latih model:**
   Letakkan berkas dataset di `data/water_potability.csv`, lalu jalankan:
   ```bash
   python train.py
   ```
   Perintah ini menghasilkan grafik di `outputs/` serta `models/water_model.joblib` dan `models/metadata.json`.

5. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Buka alamat lokal yang ditampilkan Streamlit (umumnya `http://localhost:8501`).

### 6.3 Cara B: Menjalankan melalui Notebook (Jupyter / Google Colab)

Metode ini direkomendasikan apabila Anda tidak ingin melakukan konfigurasi Python lokal di komputer Anda.

1. **Siapkan folder di Google Drive:**
   Unggah folder proyek (`data/water_potability.csv`, `train.py`, dan `app.py`) ke Google Drive, misalnya di lokasi `MyDrive/ML/`.

2. **Hubungkan Google Drive & masuk ke direktori proyek:**
   Jalankan sel berikut di Google Colab:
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
   Sel ini akan menyimpan 3 grafik EDA di folder `outputs/` serta artefak model di `models/water_model.joblib` dan `models/metadata.json`.

5. **Jalankan antarmuka Streamlit dari Notebook:**
   Anda dapat menjalankan Streamlit di latar belakang menggunakan *tunneling* (contoh dengan **Cloudflared**):
   ```python
   # Unduh cloudflared (cukup sekali jika belum ada)
   !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
   !chmod +x cloudflared

   # Jalankan Streamlit di background
   !streamlit run app.py --server.port 8501 &>/content/logs.txt &

   # Buka URL publik sementara
   !./cloudflared tunnel --url http://localhost:8501
   ```
   Buka tautan `https://*.trycloudflare.com` yang muncul di output sel untuk mengakses aplikasi TirtaCerdas langsung melalui *browser*.

   
6. **Alternatif buka Run.ipynb:**
  Buka Run.ipynb di notebook dan jalankan perintahnya

   
## 7. Struktur Folder

```text
water-quality-ml/
├── data/
│   └── water_potability.csv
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
| `train.py` | EDA, *split* data, *feature engineering* domain, *preprocessing* dalam *pipeline*, perbandingan model, kalibrasi *threshold*, analisis kesalahan, dan penyimpanan artefak. |
| `app.py` | Antarmuka Streamlit, input parameter, *slider threshold*, prediksi, peringatan zona ambigu, ringkasan 3 faktor utama, rekomendasi, dan tabel evaluasi. |
| `data/` | Menyimpan dataset CSV sumber. |
| `models/` | Menyimpan model terlatih dan metadata statistik/metrik/`best_threshold`. |
| `outputs/` | Menyimpan grafik hasil EDA. |
| `requirements.txt` | Daftar dependensi Python. |

## 8. Dataset dan Pengolahan Data

Dataset yang digunakan adalah `water_potability.csv` dengan total **3.276 baris** dan **10 kolom** (9 fitur numerik `float64` dan 1 target `int64`).

**Nilai kosong (*missing values*) yang ditemukan:**

* `Sulfate`: 781 nilai kosong
* `ph`: 491 nilai kosong
* `Trihalomethanes`: 162 nilai kosong
* Kolom lainnya: 0 nilai kosong

**Pencegahan *data leakage*:**

* Pembagian data latih (80%) dan data uji (20%, *stratified*) dilakukan sebelum proses imputasi dan *scaling*.
* Nilai hilang ditangani menggunakan `SimpleImputer(strategy="median")` dan fitur dinormalisasi menggunakan `StandardScaler` di dalam `Pipeline`.

## 9. Eksperimen dan Evaluasi Model

### 9.1 Perbandingan awal (sebelum revisi threshold)

| Model | CV F1-Score | Test Accuracy | Test F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Kelas Mayoritas) | 0.0000 | 0.6098 | 0.0000 | 0.5000 |
| **Random Forest** | **0.4759** | **0.6570** | **0.4444** | **0.6731** |
| Gradient Boosting | 0.3797 | 0.6570 | 0.3733 | 0.6588 |

**Random Forest** terpilih sebagai model terbaik karena memiliki *CV F1-Score* (`0.4759`), *Test F1-Score* (`0.4444`), dan *Test ROC-AUC* (`0.6731`) tertinggi.

### 9.2 Matriks konfusi model awal (656 sampel uji)

| Aktual \ Prediksi | Prediksi `0` | Prediksi `1` |
| :--- | :---: | :---: |
| **Aktual `0` (Tidak Memenuhi)** | TN = 341 | FP = 59 |
| **Aktual `1` (Memenuhi)** | FN = 166 | TP = 90 |

### 9.3 Analisis kesalahan & revisi

* *Recall* kelas `1` pada ambang default `0.50` masih rendah (`0.35`), dengan **166 *False Negative*** dan **225 total kesalahan dari 656 sampel uji**.
* Rata-rata nilai fitur pada sampel yang salah (`ph`: `6.93`, `Turbidity`: `3.95`, `Solids`: `22.751.96`) berada di sekitar nilai tengah, menunjukkan adanya tumpang tindih batas antarkelas.
* Sebagai tindak lanjut revisi, `train.py` diperbarui dengan fitur turunan domain dan kalibrasi `best_threshold` via *cross-validation*, sedangkan `app.py` dilengkapi *slider threshold*, ringkasan 3 faktor utama, dan peringatan zona ambigu.

## 10. Tampilan dan Petunjuk Penggunaan

### 10.1 Visualisasi artefak EDA

| Distribusi Target | Korelasi Fitur | Boxplot Parameter |
| :---: | :---: | :---: |
| ![Distribusi kelas target](outputs/eda_1_distribusi_target.png) | ![Matriks korelasi fitur](outputs/eda_2_korelasi_fitur.png) | ![Boxplot parameter per kelas](outputs/eda_3_boxplot_parameter.png) |

### 10.2 Petunjuk penggunaan

1. Pastikan `python train.py` sudah dijalankan (secara lokal maupun di notebook) sehingga `models/water_model.joblib` dan `models/metadata.json` tersedia.
2. Jalankan aplikasi menggunakan `streamlit run app.py` (lokal) atau melalui tautan Cloudflared dari Google Colab.
3. Pada *sidebar* kiri, pilih **Skenario Cepat** (opsional) atau masukkan nilai `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, dan `Turbidity`.
4. Sesuaikan **Ambang Keputusan (Threshold)** bila diperlukan (bawaan menggunakan hasil kalibrasi model).
5. Klik **Analisis Kondisi Air**.
6. Pada tab **Hasil Prediksi & Penjelasan**, periksa status klasifikasi, persentase keyakinan, peringatan zona ambigu (jika muncul), ringkasan **3 Faktor Pemicu Utama**, rekomendasi tindakan awal, serta tabel detail kontribusi seluruh parameter.
7. Pada tab **Performa & Evaluasi Model**, tinjau tabel perbandingan *baseline* dan model ML.
8. Gunakan hasil sebagai skrining awal dan lakukan verifikasi lanjutan sebelum mengambil keputusan operasional.

### 10.2 Menggunakan Sistem Revisi
1. Buka Folder Revisi
2. Hapus Kurung dan Kata Revisi di File
3. Taruh File sesuai dengan tempat file sistem yang lama

## 11. Pengujian Pengguna dan Keterbatasan

* Uji prototipe dilakukan bersama minimal 2 calon pengguna/peserta simulasi menggunakan skenario normal, tercemar, dan kasus batas, dengan mencatat ketepatan keputusan, waktu penyelesaian, serta umpan balik.
* **Keterbatasan:**
  * Dataset memiliki nilai kosong yang cukup besar pada `Sulfate` (781), `ph` (491), dan `Trihalomethanes` (162).
  * *Recall* kelas `1` pada model awal masih rendah (`0.35`) karena tumpang tindih pola fitur antarkelas.
  * Ambang acuan rekomendasi bersifat indikatif dan belum divalidasi untuk sertifikasi air minum atau kondisi sensor *real-time*.

## 12. Referensi

1. Pedregosa, F., dkk. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
2. Streamlit. *Dokumentasi Streamlit*. https://docs.streamlit.io
3. Kaggle. [*Water Potability Detection Dataset*](https://www.kaggle.com/datasets/fadikaram/water-potability-detection-dataset). 
4. Kaggle. [*Water Quality & Potability Dataset*](https://www.kaggle.com/datasets/tusharpaul2001/crop-water-management-and-quality/data). 
5. Kaggle. *[Water Potability Dataset](https://www.kaggle.com/datasets/devanshibavaria/water-potability-dataset-with-10-parameteres)*. 

## Penggunaan AI generatif
Draf awal rancangan, kode, dan dokumen dibantu AI. 
