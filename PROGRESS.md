# Progress Kerja Data Science — Capstone A26-CS022 (Pengasah Handal)

> **Catatan untuk sesi berikutnya:** Baca file ini dan `notebooks/01_gathering_assessing_cleaning.ipynb` untuk melanjutkan pekerjaan tepat dari titik terakhir.

---

## 1. Konteks Proyek & Peran
- **ID Tim:** A26-CS022 (Pengasah Handal)
- **User / Peran:** Himawan Wisnu Pramuditya — **Data Science Specialist** (bersama Salwa Budhi Fauzia)
- **UMKM Mitra:** **Aneka Furniture** (furnitur kayu Jati Belanda, produksi custom di workshop sendiri)
- **Masalah Utama (Use Case):** Pengelolaan pesanan belum terstruktur dari awal hingga konfirmasi akhir (pencatatan manual via WhatsApp, tidak ada monitoring produksi dan jadwal pengiriman → retur tinggi, barang tidak sesuai, jadwal terlewat).
- **Dataset:** `data/online_furniture_retailer.csv` (`1.938` baris × `14` kolom, dataset sintetis Kaggle oleh `pratyushpuri`, lisensi MIT). Digunakan sebagai *proxy* untuk mendemonstrasikan metode analisis dan bahan model ML — **bukan** data operasional Aneka Furniture.
- **Acuan Struktur Notebook:** `notebooks/00_template_Proyek_Analisis_Data.ipynb` (struktur disesuaikan sambil menambahkan kebutuhan capstone).

---

## 2. Pertanyaan Bisnis (SMART Questions — Final)
1. **Q1 (Status & Risiko Pengiriman):** Persentase pesanan per `delivery_status` dan `product_category` mana yang paling banyak mengalami status bermasalah (`Failed Delivery`, `Cancelled`, `Rescheduled`).
2. **Q2 (Jendela Pengiriman & Rating):** Apakah `delivery_window_days` yang lebih panjang berkorelasi dengan `customer_rating` yang lebih rendah, dan di rentang hari berapa rata-rata rating mulai turun signifikan.
3. **Q3 (Nilai Pesanan & Rating):** Apakah `product_price` yang lebih tinggi cenderung menghasilkan `customer_rating` lebih baik per `product_category`, dan pada rentang harga berapa rata-rata rating tertinggi (relevan untuk prioritas penanganan pesanan custom bernilai tinggi).

---

## 3. Environment Lokal (Siap Pakai)
- **Virtual Env:** `.venv/` (Python 3.15.2)
- **Packages terinstal:** `pandas` 3.1.1, `numpy` 2.5.5, `matplotlib` 3.11.2, `seaborn` 0.13.2, `scipy` 1.18.1, `ipykernel` 7.4.0
- **Jupyter Kernel:** `Python (.venv Capstone DS)` (`.venv/share/jupyter/kernels/capstone-ds`)
- **File konfigurasi:** `requirements.txt`, `.gitignore`

---

## 4. Status Pengerjaan Saat Ini

### Selesai
- [x] Membaca dan memahami seluruh dokumen capstone (`docs/`, `Data_Source_CAPSTONE.md`, `notebooks/00_template_Proyek_Analisis_Data.ipynb`)
- [x] Menulis **Bagian 1 (Identifikasi Masalah UMKM, Solusi MVP, Peran Data, 3 SMART Questions)** ke `notebooks/01_gathering_assessing_cleaning.ipynb`
- [x] Menyiapkan environment `.venv`, `requirements.txt`, `.gitignore`, dan memperbaiki path load CSV agar otomatis mendeteksi `data/online_furniture_retailer.csv`
- [x] Menjalankan seluruh pemeriksaan **3.2 Assessing Data** dan mengisi **Ringkasan Hasil Assessing** di notebook:
  - **Missing values:** `customer_rating` 280 (14.45%), `brand` 96 (4.95%), `shipping_cost` 58 (2.99%), `assembly_cost` 38 (1.96%)
  - **Duplikasi:** `22` `order_id` duplikat (44 baris terlibat), namun `0` duplikasi baris penuh (transaksi berbeda)
  - **Kesesuaian `total_amount`:** `64` baris selisih > 0.01 saat `NaN` dianggap 0, tetapi `0` baris inkonsisten saat `shipping_cost` dan `assembly_cost` terisi (artinya `total_amount` valid dan bisa dipakai untuk memulihkan biaya yang `NaN`)
  - **Kesesuaian `assembly`:** `0` baris `False` dengan `cost > 0`; `20` baris `True` dengan `cost = NaN` (19 di antaranya hanya `assembly_cost` yang `NaN`); `18` baris `False` dengan `cost = NaN`
  - **Kewajaran rating:** `547` baris berstatus `Pending`/`In Transit` sudah memiliki `customer_rating` (sifat data sintetis; perlu dicatat saat EDA)
  - **Konsistensi kategori:** Semua kolom kategorikal sudah bersih dan konsisten
- [x] Menyelesaikan **3.3 Cleaning Data** dan **3.4 Data Dictionary** di `notebooks/01_gathering_assessing_cleaning.ipynb`:
  - Menambah `row_id` (1–1938) sebagai pengenal unik internal per baris
  - Mengisi `brand` `NaN` (96 baris) → `'Unknown'`
  - Mengisi `assembly_cost` `NaN` + `False` (18 baris) → `0.0`; memulihkan `NaN` + `True` (19 baris) dari `total_amount`
  - Memulihkan `shipping_cost` `NaN` (57 baris) dari `total_amount`
  - Imputasi proporsional untuk 1 baris di mana `shipping_cost` dan `assembly_cost` sama-sama `NaN`
  - Standarisasi `.str.strip()` pada 5 kolom kategorikal
  - Membiarkan `customer_rating` `NaN` (280 baris) agar tidak membiaskan analisis rating
  - Verifikasi akhir: shape `(1938, 15)`, `0` inkonsistensi `total_amount`, `0` pelanggaran logika `assembly`, hanya `customer_rating` yang masih memiliki `NaN` (280 baris)
  - Menyimpan hasil ke `data/online_furniture_retailer_cleaned.csv` dan mengeksekusi seluruh sel notebook
  - Menyusun **Data Dictionary** 15 kolom untuk dataset bersih

- [x] Menyelesaikan & merapikan **Notebook 02 (`notebooks/02_eda_visualization.ipynb`)** sesuai struktur `notebooks/00_template_Proyek_Analisis_Data.ipynb` — 36 sel (18 sel kode), **0 error eksekusi**, 11 grafik tersemat:
  - **Menentukan Pertanyaan Bisnis:** ringkasan 3 SMART Questions (Q1–Q3)
  - **EDA (Univariate & Multivariat):** distribusi 6 variabel numerik + 3 kategorikal, heatmap korelasi Spearman, boxplot rating vs status/kategori, disertai blok Insight
  - **Visualization & Explanatory Analysis:**
    - **Q1 (Status & Risiko):** distribusi persentase `delivery_status` keseluruhan (`Delivered` 17,75%, total bermasalah `49,48%`) + crosstab & stacked bar `product_category` × `delivery_status` + bar % bermasalah (`Dining Room` tertinggi `52,15%`, `Kitchen` terendah `48,76%`)
    - **Q2 (Window & Rating):** scatter + regresi, binned bar (`1–3`/`4–7`/`8–10`/`11–14` hari), tren rata-rata per hari (`1–14`), Spearman `rho = -0,0029` (`p = 0,9051`) & Pearson `r = -0,0036` (`p = 0,8842`) → **tidak signifikan**
    - **Q3 (Price & Rating):** FacetGrid per kategori + tabel rentang harga USD per kuartil (`Q1` `\$89.37–\$600.98` s.d. `Q4` `\$1,624.89–\$2,979.56`) + heatmap kategori × kuartil (`Office – Q4` kosong/`NaN`) + Spearman per kategori (`p > 0,05`) → **tidak signifikan**
  - **Analisis Lanjutan:** Kruskal-Wallis (`rating` vs kategori `p = 0,2059`; vs status `p = 0,3524`), Chi-Square (`product_category` vs `is_problematic` `chi2 = 1,0390, p = 0,9594`; vs `delivery_status` `p = 0,9135`), serta analisis sensitivitas seluruh data (`1.658`) vs hanya `Delivered` (`296`)
  - **Conclusion & Recommendation:** kesimpulan tiap SMART question + catatan keterbatasan data sintetis + action item UMKM + spesifikasi dasar dashboard Looker Studio
- [x] Memasang `nbclient` di `.venv` untuk eksekusi notebook ter-otomatis (belum ditambahkan ke `requirements.txt`)

- [x] Menyelesaikan **Dashboard Interaktif Streamlit (`dashboard/app.py`)** + memperbarui `requirements.txt` (`streamlit`, `plotly`):
  - **Banner & Sidebar Filter:** disclaimer data sintetis, multiselect (`product_category`, `delivery_status`, `payment_method`), slider (`delivery_window_days`, `product_price`), serta toggle cakupan rating (`Semua Pesanan Ber-rating` vs `Hanya Status Delivered`)
  - **6 KPI Cards:** Total Orders, Delivered Rate, Problematic Rate, Avg Rating, Avg Delivery Window, Avg & Total Order Value
  - **4 Tabs:** Q1 (Status & Risiko), Q2 (Delivery Window vs Rating), Q3 (Harga vs Rating + Heatmap), dan Uji Statistik Lanjutan + Rekomendasi UMKM + Unduh CSV terfilter
- [x] Mengisi **[README.md](README.md)** secara lengkap (ringkasan proyek, struktur folder, cara menjalankan notebook & dashboard Streamlit, ringkasan temuan Q1–Q3, panduan penggunaan/handoff untuk tim AI Engineer & Web, serta checklist validasi ketepatan data & analisis untuk menuntaskan Main Quest #6 dan #7)

### Langkah Selanjutnya (Opsional / Lanjutan)
- [ ] *(Opsional)* Merancang **target model ML** untuk **Notebook 03** (prediksi risiko `delivery_status` bermasalah / prediksi `customer_rating`) — catatan: fitur `customer_rating` tidak boleh dipakai untuk prediksi status awal (data leakage)
- [ ] Koordinasi serah terima langsung `data/online_furniture_retailer_cleaned.csv` & panduan di `README.md` kepada tim AI Engineer (Kevin & Syifa) serta tim Web
