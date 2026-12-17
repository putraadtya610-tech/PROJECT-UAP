# AeroPredict — Flight Delay Prediction

**Perbandingan Algoritma Random Forest dan XGBoost untuk Prediksi Keterlambatan Keberangkatan Pesawat Menggunakan Data Tabular**

Proyek Ujian Akhir Praktikum Pembelajaran Mesin — Laboratorium Informatika, Universitas Muhammadiyah Malang.

**Kategori:** Transportasi · Data Tabular  
**Repositori:** [PROJECT-UAP](https://github.com/putraadtya610-tech/PROJECT-UAP)  
**Aplikasi:** AeroPredict (Streamlit)  
**Demo langsung:** [Buka AeroPredict](https://aeropretict-uap-rasya.streamlit.app)

Dokumentasi ini disusun mengikuti lima komponen README yang diwajibkan dalam Modul Ujian Akhir Pembelajaran Mesin, Versi 2.0, Januari 2026.

## A. Deskripsi Proyek

Keterlambatan keberangkatan pesawat dapat mengganggu jadwal perjalanan penumpang dan kegiatan operasional maskapai. Dengan memanfaatkan data penerbangan historis, pembelajaran mesin dapat digunakan untuk mengenali pola keterlambatan berdasarkan informasi yang tersedia sebelum keberangkatan.

AeroPredict merupakan aplikasi web berbasis Streamlit yang melakukan klasifikasi keterlambatan keberangkatan pesawat menggunakan Random Forest dan XGBoost.

### Tujuan

1. Membandingkan performa Random Forest dan XGBoost pada data tabular penerbangan.
2. Menerapkan hyperparameter tuning untuk menguji peningkatan performa masing-masing algoritma.
3. Mengembangkan aplikasi web prediksi yang interaktif dengan desain modern dan responsif.

### Dataset

| Informasi | Keterangan |
|---|---|
| Nama | 2015 Flight Delays and Cancellations |
| Topik | Transportasi udara |
| Jenis data | Tabular (numerik dan kategorikal) |
| Sumber | US Department of Transportation melalui Kaggle |
| File | `flights.csv` |
| Jumlah kolom asli | 31 kolom pada dataset yang diperiksa |
| Jumlah data eksperimen | Maksimal 100.000 baris secara default; jumlah aktual tercatat di `output_tuning/informasi_training.json` |
| Target | Keterlambatan keberangkatan lebih dari 15 menit |

**Sumber dataset:** [2015 Flight Delays and Cancellations — Kaggle](https://www.kaggle.com/datasets/usdot/flight-delays)

Modul mensyaratkan minimal 20.000 baris dan 12 kolom pada dataset tabular. Notebook memeriksa jumlah baris serta kolom asli, menampilkan jumlah data valid, dan menyimpan ukuran data eksperimen dalam metadata. Sebelas fitur yang dipakai untuk prediksi tidak mencakup target dan kolom yang baru diketahui setelah keberangkatan.

| Fitur input | Keterangan |
|---|---|
| MONTH, DAY, DAY_OF_WEEK | Informasi tanggal dan hari penerbangan |
| AIRLINE | Kode maskapai |
| ORIGIN_AIRPORT, DESTINATION_AIRPORT | Kode bandara asal dan tujuan |
| SCHEDULED_TIME | Durasi penerbangan terjadwal (menit) |
| DISTANCE | Jarak penerbangan (mil) |
| SCHEDULED_DEP_HOUR, SCHEDULED_DEP_MINUTE | Jam dan menit keberangkatan terjadwal |
| SCHEDULED_ARR_HOUR | Jam kedatangan terjadwal |

Kelas target:

- **0:** Tidak terlambat — keterlambatan keberangkatan maksimal 15 menit.
- **1:** Terlambat — keterlambatan keberangkatan lebih dari 15 menit.

### Fitur dan kreativitas web

- Beranda dengan desain gelap dan navigasi horizontal.
- Form prediksi interaktif untuk satu penerbangan.
- Pilihan Random Forest, XGBoost, atau perbandingan keduanya.
- Tampilan evaluasi, grafik sebelum dan sesudah tuning, confusion matrix, dan ROC curve.
- Halaman Tentang yang membaca informasi eksperimen terbaru dari metadata.
- Layout dengan penyesuaian untuk layar desktop dan perangkat seluler.

## B. Langkah-langkah Instalasi

### Teknologi dan dependensi

Python 3.12, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, joblib, dan Streamlit. Versi library model dicatat secara otomatis dari environment training di `output_tuning/requirements_model.txt`.

### Struktur proyek

```text
PROJECT-UAP/
├── .gitignore
├── app_tuning.py
├── README.md
├── requirements.txt
├── dataset/
│   └── flights.csv
├── notebook/
│   └── Notebook_Prediksi_Pesawat_Hyperparameter_Tuning.ipynb
└── output_tuning/
    ├── random_forest_flight_delay.joblib
    ├── xgboost_flight_delay.joblib
    ├── hasil_evaluasi_model.csv
    ├── hasil_perbandingan_tuning.csv
    ├── hasil_cv_tuning.csv
    ├── pemilihan_model_cv.csv
    ├── perubahan_metrik_pp.csv
    ├── informasi_training.json
    ├── requirements_model.txt
    ├── classification_report.txt
    ├── distribusi_keterlambatan.png
    ├── perbandingan_tuning.png
    ├── perbandingan_model.png
    ├── confusion_matrix.png
    └── roc_curve.png
```

### Instalasi pada macOS

1. Clone repositori dan masuk ke folder proyek. Jika sudah memiliki folder proyek di Mac, lewati proses clone dan buka folder tersebut di VS Code.

```bash
git clone https://github.com/putraadtya610-tech/PROJECT-UAP.git
cd PROJECT-UAP
```

2. Buat virtual environment Python 3.12 apabila belum tersedia.

```bash
python3.12 -m venv .venv_tuning
source .venv_tuning/bin/activate
```

3. Instal dependensi yang telah disediakan di repositori. Versi paket model sebaiknya mengikuti `output_tuning/requirements_model.txt` untuk menjaga kompatibilitas berkas joblib.

```bash
python -m pip install -r requirements.txt
```

Jika `.venv_tuning` sudah dibuat sebelumnya, cukup aktifkan environment tersebut. XGBoost pada macOS juga memerlukan OpenMP. Jika terjadi error `libomp.dylib` dan Homebrew telah terinstal, jalankan:

```bash
brew install libomp
```

Uji instalasi dengan:

```bash
python -c "import sklearn, xgboost, joblib, streamlit; print('Dependensi berhasil dimuat')"
```

4. Pastikan folder `output_tuning/` berisi kedua model yang dilatih dan file evaluasi. Folder tersebut harus sejajar dengan `app_tuning.py`.
5. Jalankan aplikasi Streamlit.

```bash
python -m streamlit run app_tuning.py
```

6. Buka [http://localhost:8501](http://localhost:8501) dan pilih menu Prediksi.

Dataset CSV tidak diperlukan untuk menjalankan aplikasi prediksi karena pipeline model sudah dilatih dan disimpan. Dataset diperlukan jika ingin melakukan training ulang.

### Training ulang

Unduh `flights.csv` dari Kaggle. Dataset mentah tidak disertakan dalam repositori agar ukuran proyek tetap ringan. Letakkan di folder `dataset/` untuk penggunaan lokal atau unggah ke Google Colab. Untuk training lokal, instal juga paket pendukung notebook apabila belum tersedia: `python -m pip install matplotlib seaborn ipykernel`. Buka notebook tuning, sesuaikan path dataset dan output, lalu jalankan semua cell terutama bagian preprocessing, training, evaluasi, dan penyimpanan.

Jika notebook berada di folder `notebook/`, konfigurasi path lokal dapat menggunakan:

```python
from pathlib import Path

BASE_DIR = Path.cwd()
if BASE_DIR.name == "notebook":
    BASE_DIR = BASE_DIR.parent

DATA_PATH = BASE_DIR / "dataset" / "flights.csv"
OUTPUT_DIR = BASE_DIR / "output_tuning"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
```

Jika proses dilakukan di Google Colab, ambil hasil arsip `output_tuning.zip` dan ekstrak isinya ke folder `output_tuning/` pada proyek lokal. Cadangkan output sebelumnya sebelum menggantinya.

## C. Deskripsi Model

### Random Forest

Random Forest merupakan algoritma ensemble yang menggabungkan sejumlah decision tree. Masing-masing pohon dilatih menggunakan sampel data dan subset fitur, kemudian prediksi digabungkan untuk menentukan kelas akhir. Metode ini dapat mempelajari hubungan nonlinear pada data tabular dan membantu mengurangi varians dibandingkan satu decision tree.

### XGBoost

XGBoost merupakan algoritma gradient boosting berbasis decision tree. Model membangun pohon secara bertahap untuk memperbaiki kesalahan model sebelumnya. Regularisasi dan pengaturan hyperparameter dapat membantu mengendalikan kompleksitas model.

### Alur pemodelan

```mermaid
flowchart TD
    A[Dataset flights.csv] --> B[Cleaning dan EDA]
    B --> C[Feature Engineering]
    C --> D[Stratified Split 80% Train dan 20% Test]
    D --> E[Random Forest Baseline]
    D --> F[XGBoost Baseline]
    E --> G[RandomizedSearchCV]
    F --> H[RandomizedSearchCV]
    G --> I[Pemilihan Varian dengan F1 CV]
    H --> I
    I --> J[Evaluasi pada Test Set]
    J --> K[Penyimpanan Pipeline Model]
    K --> L[Aplikasi Streamlit]
```

Data dibersihkan dari penerbangan batal dan target kosong. Fitur jadwal waktu HHMM diubah menjadi jam dan menit. Missing value numerik ditangani dengan median, sedangkan kategori ditangani dengan modus dan one-hot encoding. Preprocessing disimpan di dalam pipeline agar transformasi setiap fold dipelajari dari data latih. Data dibagi menjadi 80% train dan 20% test dengan stratifikasi, menggunakan seed 42.

### Peningkatan performa dengan hyperparameter tuning

RandomizedSearchCV menggunakan tiga fold stratified cross-validation dan delapan kombinasi parameter secara default untuk masing-masing algoritma.

| Random Forest | XGBoost |
|---|---|
| n_estimators, max_depth | n_estimators, max_depth |
| min_samples_split, min_samples_leaf | learning_rate, subsample |
| max_features, class_weight | colsample_bytree, min_child_weight |
| | reg_lambda, scale_pos_weight |

Karena dataset memiliki kelas yang tidak seimbang, pemilihan varian baseline atau tuned dilakukan berdasarkan skor F1 pada cross-validation data training. Data test tidak digunakan dalam pencarian parameter. Konfigurasi terbaik yang aktual tersimpan dalam `output_tuning/informasi_training.json` dan ditampilkan pada halaman Tentang aplikasi.

## D. Hasil dan Analisis

### Metrik evaluasi

- **Accuracy:** proporsi seluruh prediksi yang benar.
- **Precision:** proporsi prediksi terlambat yang benar-benar terlambat.
- **Recall:** proporsi kasus terlambat yang berhasil dikenali.
- **F1-Score:** rata-rata harmonis precision dan recall.
- **ROC-AUC:** kemampuan model membedakan kedua kelas.

### Hasil sebelum dan sesudah tuning

Hasil berikut diperoleh dari `output_tuning/hasil_perbandingan_tuning.csv` berdasarkan hasil eksperimen yang ditampilkan di terminal. Semua metrik ditampilkan sebagai persentase dan dibulatkan hingga dua desimal.

| Algoritma | Varian | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | Baseline | 58,80% | 24,85% | 65,42% | 36,01% | 66,15% |
| Random Forest | Tuned | 65,78% | 27,65% | 57,57% | 37,36% | 67,61% |
| XGBoost | Baseline | 64,29% | 27,41% | 61,58% | 37,94% | 68,60% |
| XGBoost | Tuned | 63,62% | 27,06% | 62,12% | 37,70% | 68,65% |

![Perbandingan performa sebelum dan sesudah tuning](output_tuning/perbandingan_tuning.png)

### Analisis peningkatan performa

| Model | Perubahan Accuracy | Perubahan F1-Score |
|---|---:|---:|
| Random Forest | +6,98 poin persentase | +1,35 poin persentase |
| XGBoost | −0,67 poin persentase | −0,23 poin persentase |

Random Forest mengalami peningkatan accuracy dan F1-Score setelah dilakukan tuning, walaupun recall menurun. Pada XGBoost, accuracy dan F1-Score data uji sedikit menurun, sedangkan recall dan ROC-AUC meningkat. Hasil ini menunjukkan bahwa tuning tidak selalu meningkatkan semua metrik secara bersamaan.

### Pemilihan konfigurasi berdasarkan cross-validation

| Algoritma | F1 CV Baseline | F1 CV Tuned | Varian terpilih |
|---|---:|---:|---|
| Random Forest | 37,07% | 38,08% | Tuned |
| XGBoost | 38,33% | 38,61% | Tuned |

Kedua varian tuned dipilih karena memiliki rata-rata F1 CV lebih tinggi daripada baseline. Model baseline XGBoost memperoleh F1 test sedikit lebih tinggi dari varian tuned, tetapi pemilihan tetap mengikuti cross-validation agar keputusan tidak didasarkan pada test set.

### Hasil model terpilih

| Metrik | Random Forest (Tuned) | XGBoost (Tuned) |
|---|---:|---:|
| Accuracy | **65,78%** | 63,62% |
| Precision | **27,65%** | 27,06% |
| Recall | 57,57% | **62,12%** |
| F1-Score | 37,36% | **37,70%** |
| ROC-AUC | 67,61% | **68,65%** |

![Grafik perbandingan dua model terpilih](output_tuning/perbandingan_model.png)

### Confusion matrix

![Confusion matrix Random Forest dan XGBoost](output_tuning/confusion_matrix.png)

Confusion matrix memperlihatkan prediksi benar dan salah untuk kelas tidak terlambat dan terlambat. False positive terjadi ketika penerbangan diprediksi terlambat tetapi tidak terlambat; false negative terjadi ketika model tidak mendeteksi penerbangan yang sebenarnya terlambat.

### ROC curve

![ROC curve kedua model](output_tuning/roc_curve.png)

Nilai ROC-AUC XGBoost terpilih lebih tinggi daripada Random Forest terpilih, sehingga XGBoost sedikit lebih baik dalam membedakan kedua kelas pada eksperimen ini.

### Distribusi kelas

![Distribusi target keterlambatan](output_tuning/distribusi_keterlambatan.png)

Ketidakseimbangan kelas menjadi alasan penggunaan F1-Score sebagai metrik utama. Accuracy juga perlu dibandingkan dengan baseline kelas mayoritas yang ditampilkan notebook, bukan digunakan sebagai satu-satunya ukuran keberhasilan.

### Kesimpulan

Random Forest memperoleh accuracy tertinggi sebesar 65,78%, sedangkan XGBoost memperoleh recall 62,12%, F1-Score 37,70%, dan ROC-AUC 68,65% pada dua model terpilih. Dengan memprioritaskan F1-Score, XGBoost memiliki keunggulan tipis dibandingkan Random Forest. Kedua model telah diimplementasikan dalam aplikasi AeroPredict sehingga pengguna dapat membandingkan hasil prediksi.

Model masih memiliki keterbatasan: menggunakan data historis tahun 2015, tidak memasukkan cuaca maupun kondisi operasional real-time, serta precision untuk kelas terlambat masih relatif rendah. Pembagian data acak belum menjamin generalisasi ke periode baru. Performa dapat diuji lebih lanjut dengan data yang belum pernah digunakan, validasi berbasis waktu, dan penyesuaian threshold pada data validasi.

## E. Tautan Demo Langsung

| Informasi | Tautan / status |
|---|---|
| Repositori GitHub | [PROJECT-UAP](https://github.com/putraadtya610-tech/PROJECT-UAP) |
| Demo lokal | [http://localhost:8501](http://localhost:8501) (setelah Streamlit dijalankan) |
| Demo online | [AeroPredict — Streamlit Community Cloud](https://aeropretict-uap-rasya.streamlit.app) |

> Tautan localhost hanya dapat digunakan pada komputer yang menjalankan aplikasi. Gunakan tautan demo online di atas untuk mengakses AeroPredict tanpa menjalankan aplikasi melalui VS Code.

### Konfigurasi deployment

- Platform: Streamlit Community Cloud.
- Repository: `putraadtya610-tech/PROJECT-UAP`.
- Branch: `main`.
- Main file: `app_tuning.py`.
- Versi Python: 3.12, menyesuaikan environment training.
- Dependensi: `requirements.txt`.
- Artefak model dan evaluasi: `output_tuning/`.

Tautan repositori dan demo online di atas dapat dicantumkan pada lembar kerja pengumpulan modul. Sebelum penilaian, pastikan halaman prediksi kedua algoritma serta halaman evaluasi dapat digunakan dari perangkat lain.

---

*AeroPredict dikembangkan untuk tujuan akademik dan bukan layanan informasi penerbangan real-time.*
