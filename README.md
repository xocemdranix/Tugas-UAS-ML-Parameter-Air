# AquaCheckML

### Klasifikasi dan Penjelasan Kondisi Kualitas Air untuk Skrining Awal Non-Konsumsi

**AquaCheckML** adalah prototipe aplikasi berbasis *Machine Learning* untuk membantu pengelola lingkungan lokal, pembudidaya ikan, atau masyarakat umum melakukan skrining awal kondisi kualitas air berdasarkan parameter fisik-kimia. Sistem mengolah 9 variabel kualitas air, menghasilkan probabilitas status kelayakan awal, lalu menerjemahkannya menjadi status klasifikasi (**Memenuhi Kriteria Awal** atau **Tidak Memenuhi Kriteria / Perlu Pengolahan**), penjelasan faktor pemicu utama, serta rekomendasi tindakan awal.

Proyek ini dikembangkan sebagai Proyek Akhir Mata Kuliah Machine Learning, Program Studi Informatika, Fakultas Teknik, Universitas Bengkulu, 2026.

> **Catatan penggunaan:** AquaCheckML merupakan prototipe alat bantu skrining awal untuk keperluan non-konsumsi (seperti irigasi, perikanan, atau pemantauan lingkungan lokal). Sistem **bukan** pengganti uji laboratorium terakreditasi maupun sertifikasi kelayakan air minum resmi.

---

## 1. Latar Belakang

Penilaian awal kondisi kualitas air secara manual umumnya dilakukan dengan membandingkan angka parameter fisik-kimia satu per satu terhadap tabel baku mutu. Pendekatan ini membutuhkan waktu lebih lama dan rentan menimbulkan kekeliruan ketika beberapa parameter berada di area batas atau saling berinteraksi secara non-linear.

AquaCheckML dikembangkan untuk membantu proses skrining awal kualitas air menggunakan pendekatan *Machine Learning*. Model mengklasifikasikan sampel air ke dalam kategori memenuhi kriteria awal atau perlu pengolahan berdasarkan kombinasi 9 parameter fisik-kimia.

Selain menampilkan status prediksi dan tingkat keyakinan, aplikasi menyediakan penjelasan faktor pemicu utama serta rekomendasi tindakan awal agar hasil model lebih mudah dipahami dan ditindaklanjuti.

## 2. Fitur Utama

### 2.1 Klasifikasi kondisi kualitas air

* Memperkirakan status kondisi kualitas air berdasarkan 9 parameter fisik-kimia.
* Menampilkan probabilitas keyakinan model dalam bentuk persentase.
* Menggunakan *pipeline* yang telah melalui proses imputasi dan *scaling* bebas *data leakage*.

### 2.2 Rekomendasi tindakan awal

| Kondisi / Temuan | Ambang acuan | Makna tindakan |
| ----- | ----- | ----- |
| **Memenuhi Kriteria Awal** | Kelas `1` | Parameter utama berada dalam profil yang memenuhi kriteria awal; tetap lakukan pemantauan berkala. |
| **Area Batas / Perlu Verifikasi** | Probabilitas 45%–60% | Prediksi berada di area ambang keraguan; disarankan verifikasi ulang parameter. |
| **Perlu Pengolahan** | Kelas `0` | Terdeteksi penyimpangan parameter; ikuti saran penanganan awal seperti netralisasi pH, sedimentasi, atau filtrasi karbon aktif. |

### 2.3 Penjelasan faktor pemicu utama

* Menghitung skor pengaruh tiap parameter berdasarkan kombinasi bobot *feature importance* model dan deviasi nilai input terhadap median data latih.
* Menyajikan tabel urutan parameter paling berpengaruh beserta perbandingan terhadap rentang acuan.

### 2.4 Skenario uji cepat (*Preset*)

Dashboard menyediakan pilihan skenario cepat di panel samping untuk mempermudah demonstrasi dan pengujian pengguna:

* **Input Manual**
* **Contoh Air Baik (Normal)**
* **Contoh Air Keruh & Asam**
* **Kasus Batas (*Edge Case*)**

### 2.5 Visualisasi eksplorasi data (EDA)

Menyediakan minimal 3 visualisasi bermakna dari proses pelatihan (`train.py`): distribusi kelas target, matriks korelasi linear antarvariabel, dan *boxplot* sebaran parameter kunci per kelas.

| Distribusi Kelas Target | Matriks Korelasi Fitur |
| ----- | ----- |
| ![Distribusi kelas target](outputs/eda_1_distribusi_target.png) | ![Matriks korelasi fitur](outputs/eda_2_korelasi_fitur.png) |

| Boxplot Parameter Kunci (`ph` & `Turbidity`) |
| ----- |
| ![Boxplot parameter kunci](outputs/eda_3_boxplot_parameter.png) |

### 2.6 Performa dan evaluasi model

Menampilkan tabel perbandingan model (*Baseline*, *Random Forest*, dan *Gradient Boosting*) secara langsung pada tab evaluasi di aplikasi Streamlit.

## 3. Pengguna dan Ruang Lingkup

| Pengguna sasaran | Tujuan |
| ----- | ----- |
| Pengelola lingkungan lokal | Melakukan skrining awal sampel air sebelum pengujian lanjutan. |
| Pembudidaya ikan / pengelola irigasi | Mendapatkan gambaran cepat penyimpangan parameter fisik-kimia air. |

**Ruang lingkup prototipe:**

* Prediksi dilakukan berdasarkan dataset publik *Water Potability* (9 fitur fisik-kimia).
* Target prediksi adalah klasifikasi biner (`0` = Tidak Memenuhi Kriteria, `1` = Memenuhi Kriteria Awal).
* Aplikasi berjalan secara lokal menggunakan Streamlit dan tidak menyediakan autentikasi atau manajemen akun.
* Sistem bukan pengganti pengujian laboratorium resmi atau sertifikasi kelayakan air minum.

## 4. Alur Sistem

1. **Memuat dataset** — membaca `data/water_potability.csv` (atau membuat data simulasi sementara jika file CSV belum tersedia).
2. **Eksplorasi data (EDA)** — memeriksa struktur data, *missing values*, dan membuat 3 visualisasi ke folder `outputs/`.
3. **Pemisahan data (*Split*)** — membagi data menjadi 80% data latih dan 20% data uji secara *stratified* sebelum *preprocessing*.
4. **Preprocessing & Pipeline** — melakukan imputasi median (`SimpleImputer`) dan standardisasi (`StandardScaler`) di dalam `Pipeline`.
5. **Eksperimen dan evaluasi** — membandingkan 1 *baseline* (`DummyClassifier`) dan 2 model ML (`RandomForestClassifier` & `GradientBoostingClassifier`) dengan *Stratified 5-Fold Cross-Validation*.
6. **Analisis kesalahan & penyimpanan** — mencatat *Confusion Matrix*, *Classification Report*, sampel yang salah diprediksi, lalu menyimpan `models/water_model.joblib` dan `models/metadata.json`.
7. **Input pengguna** — pengguna mengisi 9 parameter fisik-kimia atau memilih *preset* pada Streamlit.
8. **Prediksi & penjelasan** — aplikasi menampilkan status klasifikasi, probabilitas, faktor pemicu utama, dan rekomendasi tindakan awal.

## 5. Metode dan Teknologi

### 5.1 Fitur masukan (9 variabel fisik-kimia)

* `ph` — Tingkat keasaman atau kebasaan air (0–14)
* `Hardness` — Kesadahan air (mg/L)
* `Solids` — Total padatan terlarut / TDS (ppm)
* `Chloramines` — Kadar kloramin (ppm)
* `Sulfate` — Kadar sulfat (mg/L)
* `Conductivity` — Konduktivitas listrik (μS/cm)
* `Organic_carbon` — Total karbon organik (ppm)
* `Trihalomethanes` — Kadar trihalomethanes (μg/L)
* `Turbidity` — Tingkat kekeruhan air (NTU)

### 5.2 Algoritma dan pembanding

| Metode | Keterangan |
| ----- | ----- |
| Baseline (Kelas Mayoritas) | Menggunakan `DummyClassifier(strategy="most_frequent")` sebagai pembanding dasar. |
| Random Forest | Algoritma *ensemble* berbasis kumpulan pohon keputusan dengan `class_weight="balanced"`. |
| Gradient Boosting | Algoritma *ensemble boosting* sekuensial untuk menangkap pola non-linear. |

### 5.3 Teknologi

| Teknologi | Penggunaan |
| ----- | ----- |
| Python | Bahasa pemrograman utama. |
| Pandas dan NumPy | Pengolahan data dan operasi numerik. |
| Scikit-learn | Pipeline, imputasi, *scaling*, pelatihan, validasi, dan evaluasi model. |
| Matplotlib dan Seaborn | Visualisasi eksplorasi data (EDA). |
| Joblib | Penyimpanan dan pemuatan artefak model. |
| Streamlit | Antarmuka aplikasi web lokal. |
| Jupyter Notebook | Eksplorasi dan dokumentasi eksperimen (opsional). |

## 6. Prasyarat dan Instalasi

### 6.1 Prasyarat

* Python 3.x
* `pip`
* Git (opsional, untuk *clone* repository)
* Browser web

### 6.2 Clone repository

```bash
git clone <URL_REPOSITORY>
cd water-quality-ml
```

### 6.3 Buat dan aktifkan virtual environment

```bash
python -m venv .venv
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 6.4 Instal dependensi

```bash
pip install -r requirements.txt
```

### 6.5 Siapkan dataset & jalankan pelatihan

Letakkan dataset `water_potability.csv` di dalam folder `data/`, kemudian jalankan:

```bash
python train.py
```

Perintah tersebut akan membuat 3 grafik EDA di folder `outputs/`, mencetak hasil perbandingan model serta analisis kesalahan di terminal, dan menyimpan artefak model ke folder `models/`.

### 6.6 Jalankan aplikasi web lokal

```bash
streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit pada terminal (umumnya `http://localhost:8501`).

## 7. Struktur Folder

```text
water-quality-ml/
├── data/
│   └── water_potability.csv          # Dataset publik kualitas air
├── models/                           # Artefak hasil pelatihan
│   ├── water_model.joblib            # Pipeline model terpilih
│   └── metadata.json                 # Median, std, bobot fitur & tabel metrik
├── outputs/                          # Hasil visualisasi EDA
│   ├── eda_1_distribusi_target.png
│   ├── eda_2_korelasi_fitur.png
│   └── eda_3_boxplot_parameter.png
├── train.py                          # Skrip EDA, split, pelatihan & evaluasi
├── app.py                            # Aplikasi prototipe Streamlit
├── requirements.txt                  # Daftar dependensi Python
└── README.md                         # Dokumentasi proyek
```

| File / Folder | Fungsi |
| ----- | ----- |
| `app.py` | Aplikasi Streamlit untuk input parameter, prediksi, penjelasan faktor, rekomendasi, dan tab evaluasi model. |
| `train.py` | Memuat dataset, menghasilkan EDA, *split* data, melatih *baseline* & 2 model ML, analisis kesalahan, dan menyimpan model. |
| `models/` | Menyimpan model terlatih (`water_model.joblib`) dan statistik acuan (`metadata.json`). |
| `data/` | Menyimpan dataset publik `water_potability.csv`. |
| `outputs/` | Menyimpan 3 visualisasi hasil EDA. |
| `requirements.txt` | Daftar pustaka Python yang dibutuhkan. |

## 8. Dataset dan Pengolahan Data

### 8.1 Sumber dataset

Dataset berasal dari repositori publik **Water Quality / Water Potability Dataset** di Kaggle.

```text
data/water_potability.csv
```

Karakteristik dataset:

* Terdiri dari 9 variabel prediktor fisik-kimia dan 1 variabel target biner (`Potability`).
* Tidak memuat data pribadi yang dapat mengidentifikasi individu.
* Terdapat nilai kosong (*missing values*) pada beberapa kolom seperti `ph`, `Sulfate`, dan `Trihalomethanes`.

### 8.2 Target prediksi

| Nilai target | Definisi |
| ----- | ----- |
| `0` | Tidak memenuhi kriteria awal / perlu pengolahan. |
| `1` | Memenuhi kriteria awal berdasarkan parameter dataset. |

### 8.3 Pencegahan *data leakage*

* Pembagian data latih (80%) dan data uji (20%) dilakukan secara *stratified* **sebelum** imputasi nilai kosong dan standardisasi fitur.
* `SimpleImputer(strategy="median")` dan `StandardScaler()` ditempatkan di dalam `Pipeline` scikit-learn sehingga parameter transformasi hanya dipelajari dari data latih.

## 9. Eksperimen dan Evaluasi Model

### 9.1 Pembagian data & validasi

* Rasio pembagian: **80% data latih** dan **20% data uji** (`stratify=y`, `random_state=42`).
* Validasi silang pada data latih: *Stratified 5-Fold Cross-Validation* dengan metrik utama `F1-Score`.

### 9.2 Perbandingan hasil model

*(Isi angka berikut sesuai output terminal setelah menjalankan `python train.py` pada dataset asli)*

| Model | CV F1-Score | Test Accuracy | Test F1-Score | Test ROC-AUC |
| ----- | ----- | ----- | ----- | ----- |
| Baseline (Kelas Mayoritas) | `[isi]` | `[isi]` | `[isi]` | `[isi]` |
| Random Forest | `[isi]` | `[isi]` | `[isi]` | `[isi]` |
| Gradient Boosting | `[isi]` | `[isi]` | `[isi]` | `[isi]` |

### 9.3 Matriks konfusi model terpilih

| Aktual \ Prediksi | Prediksi Tidak Memenuhi (0) | Prediksi Memenuhi (1) |
| ----- | ----- | ----- |
| **Aktual Tidak Memenuhi (0)** | `TN = [isi]` | `FP = [isi]` |
| **Aktual Memenuhi (1)** | `FN = [isi]` | `TP = [isi]` |

### 9.4 Analisis kesalahan

Berdasarkan output `train.py`, evaluasi kesalahan dilakukan dengan meninjau sampel data uji yang salah diprediksi (*False Positive* dan *False Negative*) serta membandingkan rata-rata nilai fiturnya untuk mengidentifikasi pola kegagalan model.

## 10. Tampilan dan Panduan Penggunaan

### 10.1 Menu aplikasi

| Tab / Area | Fungsi |
| ----- | ----- |
| Panel Samping (Sidebar) | Memilih *preset* skenario cepat dan memasukkan 9 parameter fisik-kimia air. |
| Tab Hasil Prediksi & Penjelasan | Menampilkan status klasifikasi, tingkat keyakinan, peringatan area batas, rekomendasi tindakan awal, dan tabel kontribusi parameter. |
| Tab Performa & Evaluasi Model | Menampilkan model aktif dan tabel perbandingan metrik evaluasi. |

### 10.2 Langkah penggunaan

1. Jalankan aplikasi dengan `streamlit run app.py`.
2. Buka alamat lokal yang ditampilkan di terminal.
3. Pada panel sebelah kiri, pilih skenario cepat atau masukkan nilai 9 parameter secara manual.
4. Klik tombol **Analisis Kondisi Air**.
5. Tinjau status hasil skrining, rekomendasi tindakan awal, dan tabel faktor pemicu utama.
6. Buka tab **Performa & Evaluasi Model** untuk melihat perbandingan metrik model.

## 11. Pengujian Pengguna dan Keterbatasan

### 11.1 Pengujian pengguna

*(Sesuaikan hasil berikut berdasarkan pengujian bersama minimal 2 peserta simulasi)*

| Ukuran | Tanpa aplikasi (Manual) | Dengan AquaCheckML |
| ----- | ----- | ----- |
| Ketepatan keputusan pada skenario uji | `[isi]` | `[isi]` |
| Rata-rata waktu penyelesaian tugas | `[isi]` | `[isi]` |

### 11.2 Revisi berdasarkan umpan balik

1. `[Tuliskan revisi antarmuka atau model yang dilakukan berdasarkan temuan uji pengguna]`

### 11.3 Keterbatasan

* Sistem hanya menggunakan dataset publik yang mungkin tidak sepenuhnya mewakili karakteristik air di wilayah tertentu.
* Beberapa variabel memiliki nilai hilang (*missing values*) yang ditangani melalui imputasi median.
* Prototipe ditujukan untuk skrining awal non-konsumsi dan bukan pengganti uji laboratorium resmi.
* Hasil uji pengguna pada sampel kecil bersifat ilustratif dan tidak dapat digeneralisasi secara luas.

## 12. Tim Pengembang

Proyek ini dikembangkan oleh mahasiswa Program Studi Informatika, Fakultas Teknik, Universitas Bengkulu.

| No. | Nama | NPM | Peran |
| ----- | ----- | ----- | ----- |
| 1 | [Nama Anggota 1] | [NPM] | Data & Masalah |
| 2 | [Nama Anggota 2] | [NPM] | Model & Evaluasi |
| 3 | [Nama Anggota 3] | [NPM] | Produk & Pengguna |

## 13. Referensi

1. Dataset publik *Water Potability* (Kaggle).
2. Pedregosa, F., dkk. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. Streamlit. *Dokumentasi Streamlit*. https://docs.streamlit.io

**AquaCheckML — Skrining Cerdas untuk Mendukung Pemantauan Awal Kualitas Air.**