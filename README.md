# Proyek Data Science — Capstone Asah 2026 (Tim A26-CS022: Pengasah Handal)

**Use Case:** Pembangunan Sistem Informasi Manajemen Pesanan dan Monitoring Pengiriman Berbasis Web pada Toko **Aneka Furniture**

> ⚠️ **Disclaimer Keterbatasan Data:** Seluruh analisis, dashboard, dan eksperimen ML dalam repositori ini menggunakan **dua dataset sintetis** — yaitu dataset publik Kaggle (*Online Furniture Orders: Delivery & Assembly 2025* oleh `pratyushpuri`, lisensi MIT, nominal USD) dan **dataset sintetis klasifikasi kompleksitas pesanan** (`data/order_complexity_dataset.csv`, `1.500 × 20`, dibuat oleh Tim Data Science) — sebagai **proxy demonstrasi metode analisis dan bahan pelatihan model ML**. Seluruh angka statistik **tidak menggambarkan data transaksi nyata UMKM Aneka Furniture**.

---

## 1. Ringkasan Masalah UMKM & Peran Data
- **Mitra UMKM:** **Aneka Furniture** (produsen & penjual furnitur kayu Jati Belanda *custom* sejak 2005).
- **Masalah Utama:** Pencatatan pesanan masih manual (WhatsApp/catatan tertulis), belum ada monitoring status produksi, dan penjadwalan pengiriman belum terpantau → memicu ketidaksesuaian spesifikasi, retur/perbaikan ulang, dan keterlambatan jadwal.
- **Peran Tim Data Science (Himawan Wisnu Pramuditya & Salwa Budhi Fauzia):**
  1. Mendemonstrasikan metode analisis data operasional & kepuasan pelanggan berbasis 3 pertanyaan bisnis **SMART** (**Q1, Q2, Q3**).
  2. Menyediakan dataset bersih (`data/online_furniture_retailer_cleaned.csv`) serta dataset sintetis klasifikasi kompleksitas pesanan (`data/order_complexity_dataset.csv`) beserta kamus data, panduan cleaning/modeling, dan validasi baseline untuk kebutuhan tim **AI Engineer**.
  3. Membangun dashboard interaktif **Streamlit** sebagai prototipe pelaporan metrik monitoring pesanan & pengiriman.

---

## 2. Struktur Folder Proyek

```text
Project_Capstone_Data_Science_Asah/
├── data/
│   ├── online_furniture_retailer.csv           # Dataset mentah Kaggle (1.938 x 14)
│   ├── online_furniture_retailer_cleaned.csv   # Dataset bersih Kaggle siap pakai (1.938 x 15)
│   ├── order_complexity_dataset.csv            # Dataset kompleksitas pesanan buatan Tim Data Science (1.500 x 20)
│   └── order_complexity_dictionary.md          # Kamus 20 kolom, aturan anti-leakage & hasil baseline
├── notebooks/
│   ├── 00_template_Proyek_Analisis_Data.ipynb  # Template acuan struktur notebook
│   ├── 01_gathering_assessing_cleaning.ipynb   # Bagian 1-3: Masalah UMKM, SMART Q, Wrangling, Data Dictionary
│   └── 02_eda_visualization.ipynb              # Bagian 4-7: EDA, Visualisasi Q1-Q3, Uji Statistik, Rekomendasi
├── scripts/
│   └── baseline_complexity_model.py            # Evaluasi baseline ML (Dummy, LogReg, Random Forest)
├── models/
│   └── baseline_complexity_metrics.json        # Hasil metrik CV & hold-out test baseline kompleksitas
├── dashboard/
│   └── app.py                                  # Dashboard interaktif Streamlit + Plotly
├── docs/
│   └── PANDUAN_CLEANING_DAN_MODELING.md        # Panduan kerja cleaning & modeling dataset kompleksitas
├── Data_Source_CAPSTONE.md                     # Dokumentasi sumber data Kaggle
├── logbook.md                                  # Log aktivitas harian tim Data Science
├── PROGRESS.md                                 # Log progres pengerjaan lintas sesi
├── requirements.txt                            # Daftar dependensi Python
└── README.md                                   # Dokumentasi proyek & panduan serah terima tim
```

---

## 3. Cara Menjalankan Notebook & Dashboard

### Prasyarat Environment Lokal
Gunakan virtual environment `.venv` (Python `3.15.2`) yang sudah disiapkan atau buat baru dari `requirements.txt`:

```powershell
# Jika membuat environment baru:
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Menjalankan Notebook Analisis
1. Buka `notebooks/01_gathering_assessing_cleaning.ipynb` atau `notebooks/02_eda_visualization.ipynb`.
2. Pilih interpreter/kernel Python dari `.venv` (`.venv\Scripts\python.exe`).
3. Seluruh path CSV otomatis mendeteksi folder `data/` sehingga aman dijalankan dari root proyek maupun dari dalam folder `notebooks/`.

### Menjalankan Dashboard Streamlit
Jalankan perintah berikut dari root folder proyek:

```powershell
.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

### Menguji Baseline Dataset Kompleksitas Pesanan
Dataset `data/order_complexity_dataset.csv` dapat divalidasi dengan baseline model menggunakan perintah berikut:

```powershell
.venv\Scripts\python.exe scripts/baseline_complexity_model.py
```

---

## 4. Ringkasan Temuan Utama (Q1, Q2, Q3)

| Pertanyaan Bisnis | Temuan Utama (Data Proxy Kaggle) | Implikasi untuk Aneka Furniture |
|---|---|---|
| **Q1 — Status & Risiko Pengiriman** | `Delivered` hanya `17.75%` (`344`), sedangkan total status bermasalah (`Failed Delivery` + `Cancelled` + `Rescheduled`) mencapai **`49.48%`** (`959`). Kategori tertinggi adalah `Dining Room` (`52.15%`) dan terendah `Kitchen` (`48.76%`), tetapi uji Chi-Square menunjukkan perbedaan tidak signifikan (`chi2 = 1.0390, p = 0.9594`). | Perlu struktur pencatatan status produksi & pengiriman yang seragam di sistem web agar kategori produk *custom* yang benar-benar rawan keterlambatan/retur bisa terdeteksi. |
| **Q2 — Delivery Window vs Rating** | Korelasi `delivery_window_days` dan `customer_rating` tidak signifikan baik pada seluruh data ber-rating (`n = 1.658`, Spearman `rho = -0.0029, p = 0.9051`; Pearson `r = -0.0036, p = 0.8842`) maupun khusus `Delivered` (`n = 296`, `rho = +0.0100, p = 0.8644`). | Di operasional nyata UMKM, kepuasan lebih dipengaruhi **ketepatan jadwal** (*on-time vs late delivery*) dibandingkan panjangnya estimasi hari awal. |
| **Q3 — Nilai Produk vs Rating** | `product_price` tidak berkorelasi signifikan dengan `customer_rating` (`rho = +0.0286, p = 0.2449`). Kuartil `Q4 (tinggi)` (`$1,624.89–$2,979.56`) mencatat rata-rata rating `3.126`, tidak jauh berbeda dari `Q1` (`$89.37–$600.98`, `3.101`). Sel `Office – Q4` bernilai `NaN`. | Untuk pesanan *custom* bernilai tinggi di Aneka Furniture, prioritaskan **Quality Control & konfirmasi spesifikasi dua arah** sebelum produksi dimulai. |

---

## 5. Panduan Penggunaan Hasil Kerja DS untuk Anggota Tim Lain (Handoff Guide)

Bagian ini menjelaskan bagaimana hasil kerja Data Science digunakan oleh peran lain dalam tim **A26-CS022**:

### A. Untuk Tim AI Engineer (Kevin & Syifa) — Menggunakan Dataset

Terdapat dua dataset yang tersedia sesuai kebutuhan pemodelan:

#### 1. Dataset Klasifikasi Kompleksitas Pesanan (Direkomendasikan untuk ML)
Gunakan file **`data/order_complexity_dataset.csv`** (`1.500` baris × `20` kolom) yang dibuat oleh **Tim Data Science**, dengan panduan lengkap di [`data/order_complexity_dictionary.md`](data/order_complexity_dictionary.md) dan [`docs/PANDUAN_CLEANING_DAN_MODELING.md`](docs/PANDUAN_CLEANING_DAN_MODELING.md).

- **Latar Belakang:** Uji baseline pada dataset Kaggle untuk target `is_problematic` menunjukkan tidak ada sinyal prediktif (CV ROC-AUC `0,442–0,500`), sehingga Tim Data Science menyusun dataset berdomain furnitur custom ini dengan sinyal yang dapat dipelajari model.
- **Target Klasifikasi (`complexity_class`):** `Rendah`, `Sedang`, `Tinggi` (masing-masing `500` baris), diturunkan dari proxy objektif `production_hours_total` via tertil (`pd.qcut`).
- **Karakteristik Kualitas Data:** Terdapat *missing value* pada 5 kolom (`finishing_level` 52, `delivery_deadline_days` 60, `length_cm` 30, `design_revision` 30, `material_type` 22) serta *trailing whitespace* pada `product_category` (`11` nilai unik → seharusnya `6`) dan `material_type` (`12` → `6`). Jangan hapus baris yang memiliki `NaN` agar distribusi kelas tetap seimbang.
- **Aturan Anti-Leakage:**
  - **Dilarang sebagai fitur (`FORBIDDEN`):** `production_hours_total` (proxy penentu label), `delivery_days_actual` & `is_late` (post-outcome), serta `order_id`, `order_date`, dan `row_id`.
  - Lakukan `train_test_split(..., stratify=y)` (`80/20`) **terlebih dahulu**, lalu jalankan imputasi, *scaling*, dan *one-hot encoding* di dalam `Pipeline` / `ColumnTransformer`.
- **Referensi Hasil Baseline (`scripts/baseline_complexity_model.py`):**
  - `Dummy (mayoritas)`: Test Acc `0,333` | F1-macro `0,167` | ROC-AUC `0,500`
  - `Logistic Regression`: Test Acc `0,777` | F1-macro `0,776` | ROC-AUC `0,926`
  - `Random Forest`: Test Acc `0,753` | F1-macro `0,747` | ROC-AUC `0,886`

#### 2. Dataset Bersih Ritel Furnitur (Kaggle)
Gunakan file **`data/online_furniture_retailer_cleaned.csv`** (`1.938` baris × `15` kolom).

1. **Cara Memuat & Identifikasi Unik:**
   ```python
   import pandas as pd
   df = pd.read_csv("data/online_furniture_retailer_cleaned.csv")
   ```
   - Gunakan **`row_id`** (`1–1.938`) sebagai *primary key* baris. Jangan gunakan `order_id` sebagai pengenal unik karena terdapat `22` `order_id` yang berulang pada transaksi berbeda.
2. **Penanganan Nilai Kosong (`NaN`):**
   - `brand`, `shipping_cost`, dan `assembly_cost` sudah **0 `NaN`** (`brand` kosong diisi `'Unknown'`, biaya kosong dipulihkan dari `total_amount` dan `assembly_service_requested`).
   - **`customer_rating` sengaja tetap memiliki `280` `NaN`** agar tidak membiaskan analisis. Jika `customer_rating` menjadi target regresi, lakukan `.dropna(subset=['customer_rating'])` terlebih dahulu (`n = 1.658`).
3. **Aturan Pencegahan *Data Leakage* Sebelum Modelling:**
   - **Lakukan `train_test_split` terlebih dahulu** sebelum `OneHotEncoder`, `StandardScaler`, atau imputasi berbasis statistik.
   - **Drop kolom ID:** `row_id`, `order_id`, dan `customer_id` wajib dibuang dari fitur pelatihan model.
   - **Jangan masukkan `customer_rating` jika targetnya adalah prediksi status pengiriman (`delivery_status`):** rating pelanggan di dunia nyata baru muncul *setelah* pengiriman selesai (meski di data sintetis ini ada `547` baris `Pending`/`In Transit` yang sudah memiliki rating).
   - **Waspadai multikolinearitas sempurna:** `total_amount = product_price + shipping_cost + assembly_cost`. Untuk model linear/regresi, pilih salah satu representasi (komponen biaya atau `total_amount` saja).

### B. Untuk Tim Web / Frontend / Presentasi — Menggunakan Dashboard & Rekomendasi
1. **Jalankan Dashboard Streamlit (`dashboard/app.py`)** untuk demo visual interaktif selama presentasi capstone:
   - Gunakan **Sidebar Filter** (`product_category`, `delivery_status`, `payment_method`, slider hari & harga) untuk eksplorasi segmen tertentu.
   - Gunakan toggle **Cakupan Analisis Rating** (`Semua Pesanan Ber-rating` vs `Hanya Status Delivered`) untuk mendemonstrasikan ketelitian tim terhadap anomali data sintetis.
2. **Adaptasi Skema Database Aplikasi Web Aneka Furniture:**
   - Karena dataset proxy tidak memiliki data spesifikasi *custom*, tim Web disarankan menyertakan kolom berikut di form pencatatan pesanan MVP: *ukuran/dimensi, jenis bahan/finishing, foto referensi, nominal DP, target tanggal kirim, tanggal kirim aktual, status produksi, serta alasan retur (jika ada)*.
   - Pengumpulan rating pelanggan di aplikasi wajib dibatasi **hanya setelah status pesanan mencapai `Delivered`**.

---

## 6. Checklist Validasi Ketepatan Data & Hasil Analisis (Pra-Solusi Akhir)

Seluruh pemeriksaan berikut telah dijalankan dan diverifikasi sebelum artefak digunakan oleh anggota tim lain:

- [x] **Verifikasi Integritas Dataset Bersih (`01_gathering_assessing_cleaning.ipynb` — 16 sel kode, 0 error):**
  - Shape tetap `1.938` baris (`0` baris terhapus), menjadi `15` kolom setelah penambahan `row_id`.
  - `0` baris inkonsisten pada relasi `total_amount == product_price + shipping_cost + assembly_cost` (toleransi `0.01`).
  - `0` baris pelanggaran logika `assembly_service_requested == False` dengan `assembly_cost > 0`.
  - Seluruh kolom kategorikal sudah dibersihkan dari spasi berlebih (`.str.strip()`) dan konsisten.
- [x] **Verifikasi Statistik & Sensitivitas Analisis (`02_eda_visualization.ipynb` — 36 sel / 18 sel kode, 11 grafik PNG, 0 error):**
  - Seluruh angka korelasi diuji dengan metode non-parametrik (Spearman) dan parametrik (Pearson), dilengkapi Kruskal-Wallis (`p = 0.2059` dan `p = 0.3524`) serta Chi-Square (`p = 0.9594` dan `p = 0.9135`).
  - Uji sensitivitas membandingkan seluruh data ber-rating (`1.658` baris) dengan subset `Delivered`-only (`296` baris) untuk memastikan kesimpulan Q2 & Q3 konsisten dan bebas bias anomali data sintetis.
- [x] **Verifikasi Aplikasi Dashboard (`dashboard/app.py` via `streamlit.testing.v1.AppTest`):**
  - Lolos uji eksekusi pada mode `Semua Pesanan Ber-rating` (`0` exception, `Avg Rating = 3.06 / 5.0`, `n = 1.658`) maupun mode `Hanya Status Delivered` (`0` exception, `Avg Rating = 3.14 / 5.0`, `n = 296`).
  - Penjagaan *edge-case* sudah diterapkan untuk filter kosong, variasi harga < 4 untuk kuartil, dan kelompok uji statistik yang tidak mencukupi.
- [x] **Verifikasi Dataset Kompleksitas Pesanan & Baseline ML (`scripts/baseline_complexity_model.py`):**
  - `data/order_complexity_dataset.csv` tervalidasi (`1.500 × 20`, distribusi kelas seimbang `500/500/500`, metadata tersimpan di `data/order_complexity_generation_meta.json`).
  - Uji baseline dengan pemisahan fitur anti-leakage menghasilkan metrik tersimpan di `models/baseline_complexity_metrics.json` (Logistic Regression Test Acc `0,777`, AUC `0,926`; Random Forest Test Acc `0,753`, AUC `0,886`; jauh di atas Dummy Acc `0,333`).
- [x] **Verifikasi Kepatuhan Konteks UMKM:**
  - Seluruh artefak (Notebook 01, Notebook 02, Dashboard Streamlit, Kamus Data Kompleksitas, Panduan Cleaning & Modeling, dan README) mencantumkan *disclaimer* eksplisit bahwa dataset yang digunakan adalah *proxy* sintetis, bukan data operasional nyata Aneka Furniture.
