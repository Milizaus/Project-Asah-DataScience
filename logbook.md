# Logbook Pengerjaan Data Science — Capstone Asah 2026

| Informasi | Detail |
|---|---|
| **Nama** | Himawan Wisnu Pramuditya |
| **Peran** | Data Science Specialist |
| **Tim Capstone** | A26-CS022 — Pengasah Handal |
| **Mitra UMKM** | Aneka Furniture |
| **Periode** | 16 November 2026 – 4 Desember 2026 (**15 Hari Kerja**) |

---

## Ringkasan Log Harian (15 Hari Kerja)

| Hari | Tanggal | Aktivitas yang Dilakukan | Output / Artefak | Status |
|---|---|---|---|---|
| **Hari 1** | Sen, 16 Nov 2026 | Mempelajari dokumen Project Plan, hasil wawancara UMKM (`Dokumen Interview Usecase`), dan Tech Stack tim; mengidentifikasi 4 masalah operasional Aneka Furniture serta alur bisnis *As-Is*. | Pemahaman use case terpilih & ruang lingkup masalah UMKM | Selesai |
| **Hari 2** | Sel, 17 Nov 2026 | Memetakan peran Data Science terhadap 3 fitur MVP solusi dan mendokumentasikan keterbatasan dataset sintetis Kaggle (*proxy*, nominal USD, non-custom). | `Bagian 1.1–1.5` di `notebooks/01_gathering_assessing_cleaning.ipynb` | Selesai |
| **Hari 3** | Rab, 18 Nov 2026 | Merumuskan dan menyempurnakan 3 Pertanyaan Bisnis **SMART** (**Q1, Q2, Q3**) agar selaras dengan kebutuhan nyata Aneka Furniture dan kolom dataset. | `Bagian 1.6` di `notebooks/01_gathering_assessing_cleaning.ipynb` | Selesai |
| **Hari 4** | Kam, 19 Nov 2026 | Menyiapkan environment lokal (`.venv` Python `3.15.2`, `requirements.txt`, `.gitignore`, kernel Jupyter) serta menyelaraskan struktur notebook dengan `00_template_Proyek_Analisis_Data.ipynb`. | `.venv/`, `requirements.txt`, `.gitignore`, `Bagian 2` notebook 01 | Selesai |
| **Hari 5** | Jum, 20 Nov 2026 | Mendokumentasikan **Bagian 2: Sumber Data** di `notebooks/01_gathering_assessing_cleaning.ipynb` (identitas dataset Kaggle, cara pembuatan data sintetis, kamus kolom awal, catatan kualitas data penulis, keterbatasan untuk konteks capstone, dan hal yang diperiksa pada tahap Assessing). | `Bagian 2` di `notebooks/01_gathering_assessing_cleaning.ipynb` | Selesai |
| **Hari 6** | Sen, 23 Nov 2026 | Melakukan **3.1 Gathering Data** (`online_furniture_retailer.csv`, `1.938 × 14`) dengan auto-deteksi path CSV dan memulai **3.2 Assessing Data** (cek missing values & duplikasi `order_id`). | Temuan `4` kolom `NaN` & `22` duplikat `order_id` (`0` duplikat baris penuh) | Selesai |
| **Hari 7** | Sel, 24 Nov 2026 | Melanjutkan **3.2 Assessing Data**: verifikasi konsistensi `total_amount`, logika `assembly_service_requested` vs `assembly_cost`, kewajaran rating (`547` baris `Pending`/`In Transit` punya rating), serta konsistensi kategori. | `Ringkasan Hasil Assessing` lengkap di notebook 01 | Selesai |
| **Hari 8** | Rab, 25 Nov 2026 | Memulai **3.3 Cleaning Data**: menambah `row_id` (`1–1.938`), mengisi `brand` `NaN` → `'Unknown'` (`96` baris), dan menangani `assembly_cost` (`18` `False` → `0.0`, `19` `True` dipulihkan dari `total_amount`). | Logika cleaning `row_id`, `brand`, & `assembly_cost` | Selesai |
| **Hari 9** | Kam, 26 Nov 2026 | Menyelesaikan **3.3 Cleaning Data** (pemulihan `57` `shipping_cost`, imputasi proporsional `1` baris, `.str.strip()`, verifikasi akhir `0` inkonsistensi), mengeksekusi seluruh `16` sel kode (`0` error), dan menyusun **3.4 Data Dictionary** (`15` kolom). | `data/online_furniture_retailer_cleaned.csv` (`1.938 × 15`) & Cleaning Log | Selesai |
| **Hari 10** | Jum, 27 Nov 2026 | Merancang alur transisi dari Data Analysis menuju Machine Learning (aturan *split-before-preprocessing* untuk mencegah *data leakage*) dan menyiapkan kerangka `notebooks/02_eda_visualization.ipynb`. | Kerangka analisis EDA & catatan desain ML | Selesai |
| **Hari 11** | Sen, 30 Nov 2026 | Melakukan **EDA Univariate & Multivariat** pada dataset bersih (statistik deskriptif, distribusi `6` fitur numerik & `3` kategorikal, heatmap korelasi Spearman, dan boxplot sebaran rating). | Bagian `Exploratory Data Analysis (EDA)` di notebook 02 | Selesai |
| **Hari 12** | Sel, 1 Des 2026 | Mengerjakan **Visualization & Explanatory Analysis Q1 & Q2**: distribusi `delivery_status` (`49.48%` bermasalah, `Dining Room` `52.15%`), analisis binned & harian `delivery_window_days` vs `customer_rating` (`rho = -0.0029, p = 0.9051`). | Visualisasi & insight Q1–Q2 di notebook 02 | Selesai |
| **Hari 13** | Rab, 2 Des 2026 | Mengerjakan **Visualization Q3 & Analisis Lanjutan**: FacetGrid, kuartil harga USD (`Q1–Q4`), heatmap kategori × kuartil (`Office – Q4` `NaN`), uji Kruskal-Wallis, Chi-Square (`p = 0.9594`), dan uji sensitivitas `All` (`1.658`) vs `Delivered-only` (`296`). | Visualisasi Q3 & uji statistik non-parametrik | Selesai |
| **Hari 14** | Kam, 3 Des 2026 | Merapikan struktur `notebooks/02_eda_visualization.ipynb` agar sesuai template (`36` sel, `18` sel kode, `11` grafik PNG, `0` error), menulis `Conclusion & Recommendation`, serta menyusun spesifikasi metrik final Dashboard Streamlit. | `notebooks/02_eda_visualization.ipynb` final & spesifikasi metrik Streamlit | Selesai |
| **Hari 15** | Jum, 4 Des 2026 | Mengimplementasikan dan menguji dashboard interaktif `dashboard/app.py` (Streamlit + Plotly, `AppTest` `0` exception), memperbarui `requirements.txt`, menulis `README.md` (handoff tim AI/Web & checklist validasi akhir), serta memperbarui `PROGRESS.md`. | `dashboard/app.py`, `README.md`, `requirements.txt`, `PROGRESS.md` | Selesai |
