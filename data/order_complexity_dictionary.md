# Data Dictionary: `order_complexity_dataset.csv`

> **PENTING — Dataset ini SINTETIS.**
> File ini dibuat secara artifisial untuk memfasilitasi exercise pembelajaran **Machine Learning klasifikasi kompleksitas pesanan**.
> Dataset ini **bukan** data operasional UMKM Aneka Furniture. Fitur, distribusi, dan noise-nya didesain supaya *mirip* realitas UMKM kayu custom,
> tetapi tidak boleh diklaim sebagai observasi nyata.

---

## 1. Informasi Umum

| Item | Nilai |
|---|---|
| Generator | [`scripts/generate_complexity_dataset.py`](../scripts/generate_complexity_dataset.py) |
| Random seed | `42` |
| Jumlah baris | `1.500` |
| Jumlah kolom | `20` |
| Format | CSV, encoding UTF-8 |
| Regenerasi | `.venv/Scripts/python.exe scripts/generate_complexity_dataset.py` |

## 2. Definisi Label

| Kolom | Peran | Definisi |
|---|---|---|
| `complexity_class` | **Target klasifikasi** | Kategori kompleksitas pesanan. |
| `production_hours_total` | **Proxy objektif label** | Total jam kerja produksi di workshop untuk pesanan tersebut. |

**Aturan pembentukan label** (sesuai referensi *label-strategy* dari `tabular-ml-baseline`):
1. `production_hours_total` adalah pengukuran objektif, **bukan** skor yang dirakit dari fitur input.
2. Jam kerja dihasilkan oleh fungsi fisiologis nyata: `jam = base_product * material * finishing * panel * quantity * revision * assembly * noise`.
3. Noise lognormal (`σ = 0.20`) memastikan model tidak pernah mencapai akurasi sempurna (ada *irreducible error*).
4. Kelas dibuat dari **tertil** (`pd.qcut`) agar seimbang:
   - `Rendah`: jam kerja terendah 33,3%.
   - `Sedang`: tertengah 33,3%.
   - `Tinggi`: tertinggi 33,3%.

## 3. Daftar Kolom

| No | Kolom | Tipe | Peran | Keterangan |
|---|---|---|---|---|
| 1 | `order_id` | string | ID | Pengenal unik pesanan, format `AF-YYYY-XXXXX`. |
| 2 | `order_date` | date | metadata | Tanggal pesanan masuk. |
| 3 | `customer_segment` | kategori | fitur | Segmen pelanggan: `Rumah Tangga`, `Kantor`, `Hotel`, `Restaurant`, `Institusi`. |
| 4 | `product_category` | kategori | fitur | Kategori produk: `Meja`, `Kursi`, `Lemari`, `Rak`, `Tempat Tidur`, `Komponen Custom`. Sengaja diberi sedikit whitespace sebagai latihan pembersihan. |
| 5 | `product_type` | kategori | fitur | Tipe spesifik, e.g. `Meja Makan`, `Lemari Pakaian`, `Set Kamar`. |
| 6 | `material_type` | kategori | fitur | Jenis kayu: `Jati Belanda`, `Jati Mas`, `Trembesi`, `Mahogany`, `Sono`, `Multiple/Engel`. Ada nilai missing & whitespace. |
| 7 | `is_custom` | boolean | fitur | `True` jika pesanan custom. |
| 8 | `finishing_level` | kategori | fitur | Natural, Cat, Kalis/Lapis, Ukiran/Ornamen. Ada missing. |
| 9 | `length_cm` | float | fitur | Panjang produk (cm). Ada missing. |
| 10 | `width_cm` | float | fitur | Lebar produk (cm). |
| 11 | `height_cm` | float | fitur | Tinggi produk (cm). |
| 12 | `panel_count` | integer | fitur | Perkiraan jumlah panel/papan yang dipotong — salah satu driver utama kompleksitas. |
| 13 | `quantity` | integer | fitur | Jumlah unit. |
| 14 | `design_revision` | integer | fitur | Jumlah revisi desain (0–5). Ada missing. |
| 15 | `assembly_service_requested` | boolean | fitur | Apakah pelanggan meminta jasa perakitan. |
| 16 | `delivery_deadline_days` | integer | fitur | Sisa hari saat order masuk sampai tenggat (3–60). Ada missing. |
| 17 | `production_hours_total` | float | **label proxy** | Total jam kerja. **Dilarang** dipakai sebagai fitur saat memprediksi `complexity_class`. |
| 18 | `delivery_days_actual` | integer | post-outcome | Lama pengiriman aktual. Catatan pasca-kejadian, **bukan fitur**. |
| 19 | `is_late` | boolean | post-outcome | Apakah terlambat. Catatan pasca-kejadian, **bukan fitur**. |
| 20 | `complexity_class` | kategori | **target** | `Rendah`, `Sedang`, `Tinggi`. |

## 4. Kolom yang Dilarang sebagai Fitur (Anti-Leakage)

Saat memodelkan `complexity_class`, **drop** kolom berikut:

| Kolom | Alasan |
|---|---|
| `production_hours_total` | Proxy yang menentukan label; fitur ini = jawabannya. |
| `delivery_days_actual` | Terjadi setelah produksi selesai (post-outcome). |
| `is_late` | Terjadi setelah pengiriman (post-outcome). |
| `order_id` | Identifier unik, bukan sinyal. |
| `order_date` | Bisa diekstrak musim, tetapi sebagai ID/tanggal mentah tidak dipakai. |

## 5. Kotoran Realistis yang Disengaja

| Masalah | Frekuensi |
|---|---|
| Missing `finishing_level` | ~3,5% |
| Missing `length_cm` | ~2,0% |
| Missing `design_revision` | ~2,0% |
| Missing `delivery_deadline_days` | ~4,0% |
| Missing `material_type` | ~1,5% |
| Whitespace trailing pada `product_category` / `material_type` | ~1,5% per kolom |

Tujuannya: melatih *preprocessing* (imputasi + strip) di dalam `Pipeline` / `ColumnTransformer`.

## 6. Hasil Baseline (dibuktikan di `scripts/baseline_complexity_model.py`)

Pipeline: imputasi median/most-frequent → scaling → one-hot → model.
Split: 80/20 stratified sebelum preprocessing; 5-fold CV di train set.

### Klasifikasi `complexity_class`

| Model | CV Accuracy | CV F1-macro | CV ROC-AUC (OvR) | Test Accuracy | Test F1-macro | Test ROC-AUC (OvR) |
|---|---|---|---|---|---|---|
| Dummy (mayoritas) | 0,333 | 0,167 | 0,500 | 0,333 | 0,167 | 0,500 |
| Logistic Regression | 0,797 | 0,798 | 0,935 | 0,777 | 0,776 | 0,926 |
| Random Forest | 0,743 | 0,743 | 0,902 | 0,753 | 0,747 | 0,886 |

### Regresi `production_hours_total` (signal probe)

| Model | CV R² |
|---|---|
| Dummy | −0,004 |
| Ridge | 0,742 |
| Random Forest | 0,760 |

## 7. Interpretasi & Batasan

- **Ada sinyal prediktif**: AUC ≈ 0,90–0,94 dan R² ≈ 0,74 menunjukkan dataset ini memang belajar — kontras dengan dataset `online_furniture_retailer_cleaned.csv` yang AUC ≈ 0,50.
- **Linear model lebih baik dari RF** karena hubungan jam kerja cukup mulus dan monoton terhadap fitur, sedangkan RF agak over-fragmentasi di batas tertil.
- **`delivery_deadline_days` masuk top fitur RF**, padahal tenggat tidak masuk rumus jam kerja. Ini contoh *feature importance tidak sama dengan kausalitas*: deadline berkorelasi dengan segmen pelanggan, yang juga berkorelasi dengan kuantitas besar.
- **Noise lognormal** menghasilkan error irreducible, sehingga akurasi tidak pernah 100%.
- **Dataset tetap sintetis**; performa di atas merefleksikan proses pembangkitan, bukan bukti pasti model akan secakap itu di data operasional Aneka Furniture.

## 8. Rekomendasi Penggunaan

1. Gunakan dataset ini sebagai **prototype untuk Notebook 03** (ML Classification: split-before-preprocessing, pipeline, imputasi, evaluasi).
2. Bandingkan dengan hasil dataset Kaggle (`online_furniture_retailer_cleaned.csv`) untuk menyimpulkan: *"fitur yang benar-benar relevan perlu didokumentasikan sejak pesanan masuk"*.
3. Saat koleksi data internal Aneka Furniture dimulai, label idealnya dari **jam kerja aktual** yang terekam di workshop, bukan dari estimasi penjual.

---

Dibuat: 4 Desember 2026 | Versi: 1.0 | Status: Dataset sintetis, siap dipakai untuk pembelajaran.
