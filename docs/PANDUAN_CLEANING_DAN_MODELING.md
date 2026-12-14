# Panduan Cleaning & Modeling — Dataset Kompleksitas Pesanan

> Panduan kerja untuk
> `data/order_complexity_dataset.csv`. Angka-angka di dokumen ini adalah **hasil eksekusi
> nyata** (pandas 3.1.1, scikit-learn, seed generator 42), bukan perkiraan.
>
> **Pengingat kejujuran:** dataset ini sintetis,
> dan **bukan** data operasional Aneka Furniture. Sebutkan itu di bagian Gathering notebook.

---

## 0. Aturan main (berlaku untuk kedua notebook)

| Aturan | Alasan |
|---|---|
| File mentah `data/order_complexity_dataset.csv` **tidak pernah ditimpa** | Mentah adalah bukti; hasil bersih ditulis ke file baru |
| **Jangan hapus baris** yang punya missing value | ±135 baris (9%) akan hilang dan menggeser distribusi kelas |
| **Jangan sentuh `production_hours_total`** | Itu proxy label; mengubahnya = mengubah label |
| Outlier jam kerja tinggi (pesanan borongan) **biarkan** | Bukan error, itu segmen Hotel/Institusi |
| Setiap keputusan cleaning dicatat di **cleaning log** | Bagian penilaian capstone + akuntabilitas |

---

## 1. Bagian Cleaning — untuk `notebooks/03_wrangling_complexity.ipynb`

### 1.1 Input / Output

```
Input : data/order_complexity_dataset.csv   (1.500 × 20)
Output: data/order_complexity_cleaned.csv   (1.500 × 21, + row_id)
```

### 1.2 Checklist Assessing (hasil terverifikasi pada file mentah)

| Pemeriksaan | Hasil yang harus kamu temukan |
|---|---|
| Shape | `(1500, 20)` |
| Missing value | `finishing_level` 52 · `delivery_deadline_days` 60 · `length_cm` 30 · `design_revision` 30 · `material_type` 22 |
| Duplikat `order_id` | 0 (unik semua) |
| Inkonsistensi teks | `product_category` **11** nilai unik (harusnya 6 — ada varian ber-spasi) · `material_type` **12** (harusnya 6) |
| Tipe data salah | `order_date` masih string; `design_revision` & `delivery_deadline_days` float karena NaN |
| Rentang wajar | jam kerja 3,5–350; kuantitas 1–20; revisi 0–5 |

### 1.3 Tabel keputusan cleaning (tulis versi ini di cleaning log-mu)

| Kolom | Masalah | Keputusan | Alasan |
|---|---|---|---|
| Semua kolom teks | trailing whitespace | `str.strip()` | Penyebab kategori pecah |
| `finishing_level` (52 NaN) | missing | isi `"Tidak Dicatat"` | Ketiadaan catatan itu informatif; imputasi modus akan memalsukan data |
| `material_type` (22 NaN) | missing | isi `"Tidak Dicatat"` | Alasan sama |
| `length_cm` (30 NaN) | missing | median `154.0` | Numerik kontinu, tidak ada outlier ekstrem |
| `design_revision` (30 NaN) | missing | median `0` | Mayoritas pesanan 0 revisi; median memang 0 |
| `delivery_deadline_days` (60 NaN) | missing | median `27.0` | Numerik; imputasi per-segmen opsional bila mau lebih halus |
| `order_date` | string | `pd.to_datetime` | Perlu tipe tanggal |
| `is_custom`, `assembly_service_requested`, `is_late` | — | pastikan `bool` | Konsistensi dtype |
| Baris | — | tambah `row_id` 1–1500 | Pengenal internal, bukan fitur |

### 1.4 Kode siap pakai (sudah diuji — hasil sesuai tabel di atas)

```python
import pandas as pd
import numpy as np

df = pd.read_csv("data/order_complexity_dataset.csv")
hours_checksum = df["production_hours_total"].sum()   # untuk verifikasi akhir

# 1) rapikan whitespace di semua kolom teks
for c in df.select_dtypes(include=["object", "str"]).columns:
    df[c] = df[c].str.strip()

# 2) imputasi kategorikal: "Tidak Dicatat"
df["finishing_level"] = df["finishing_level"].fillna("Tidak Dicatat")
df["material_type"] = df["material_type"].fillna("Tidak Dicatat")

# 3) imputasi numerik: median
for c in ["length_cm", "design_revision", "delivery_deadline_days"]:
    df[c] = df[c].fillna(df[c].median())

# 4) perbaiki tipe data
df["order_date"] = pd.to_datetime(df["order_date"])
for c in ["is_custom", "assembly_service_requested", "is_late"]:
    df[c] = df[c].astype(bool)

# 5) pengenal internal
df.insert(0, "row_id", range(1, len(df) + 1))
```

### 1.5 Verifikasi akhir (assert — wajib sebelum simpan)

```python
assert df.shape == (1500, 21)
assert df.isna().sum().sum() == 0
assert df["order_id"].is_unique
assert df["product_category"].nunique() == 6
assert df["material_type"].nunique() == 7          # 6 kayu + "Tidak Dicatat"
assert df["finishing_level"].nunique() == 5        # 4 finishing + "Tidak Dicatat"
assert df["complexity_class"].value_counts().tolist() == [500, 500, 500]
assert np.isclose(hours_checksum, df["production_hours_total"].sum())  # label tak tersentuh

df.to_csv("data/order_complexity_cleaned.csv", index=False)
```

Hasil yang diharapkan: **(1500, 21)**, 0 NaN, kategori `product_category` kembali **6**,
kelas tetap **500/500/500**, checksum `production_hours_total` identik.

### 1.6 Data Dictionary

Salin/kembangkan dari [`data/order_complexity_dictionary.md`](../data/order_complexity_dictionary.md)
— kolomnya sama, tambahkan `row_id` dan nilai `"Tidak Dicatat"`.

---

## 2. Bagian Modeling — untuk `notebooks/05_modeling_complexity.ipynb`

### 2.1 Definisi target & fitur

| Peran | Kolom |
|---|---|
| **Target** | `complexity_class` (Rendah / Sedang / Tinggi) |
| **Fitur numerik** | `length_cm`, `width_cm`, `height_cm`, `panel_count`, `quantity`, `design_revision`, `delivery_deadline_days` |
| **Fitur kategorikal** | `customer_segment`, `product_category`, `product_type`, `material_type`, `is_custom`, `finishing_level`, `assembly_service_requested` |
| **DILARANG sebagai fitur** | `production_hours_total` (proxy label!), `delivery_days_actual` & `is_late` (post-outcome), `order_id`, `row_id`, `order_date` |

```python
NUMERIC = ["length_cm", "width_cm", "height_cm", "panel_count",
           "quantity", "design_revision", "delivery_deadline_days"]
CATEGORICAL = ["customer_segment", "product_category", "product_type",
               "material_type", "is_custom", "finishing_level",
               "assembly_service_requested"]
FORBIDDEN = {"production_hours_total", "delivery_days_actual", "is_late",
             "order_id", "row_id", "order_date"}
TARGET = "complexity_class"

assert TARGET not in NUMERIC + CATEGORICAL
assert not (set(NUMERIC + CATEGORICAL) & FORBIDDEN)
```

### 2.2 Split DULU, preprocessing belakangan

```python
from sklearn.model_selection import train_test_split

X = df[NUMERIC + CATEGORICAL]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
```

### 2.3 Pipeline (imputasi di dalam pipeline — tidak ada leakage)

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), NUMERIC),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])

def make_pipe(model):
    return Pipeline([("pre", pre), ("model", model)])
```

### 2.4 Baseline: Dummy dulu, baru model

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro",
           "roc_auc_ovr": "roc_auc_ovr"}
cv = StratifiedKFold(5, shuffle=True, random_state=42)

models = {
    "Dummy (mayoritas)": DummyClassifier(strategy="prior"),
    "Logistic Regression": LogisticRegression(max_iter=3000),
    "Random Forest": RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1),
}
```

### 2.5 Evaluasi hold-out + confusion matrix

```python
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report)

pipe = make_pipe(models["Logistic Regression"])
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
proba = pipe.predict_proba(X_test)

print(accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro"),
      roc_auc_score(y_test, proba, multi_class="ovr"))
labels = ["Rendah", "Sedang", "Tinggi"]
print(confusion_matrix(y_test, pred, labels=labels))
print(classification_report(y_test, pred, digits=3))
```

### 2.6 Angka referensi baseline (hasil run nyata — pembanding, bukan target)

Pipeline: imputasi → scaler → one-hot; split 80/20 stratified; 5-fold CV.

| Model | CV Accuracy | CV ROC-AUC (OvR) | Test Accuracy | Test F1-macro | Test ROC-AUC |
|---|---|---|---|---|---|
| Dummy (mayoritas) | 0,333 | 0,500 | 0,333 | 0,167 | 0,500 |
| Logistic Regression | 0,797 ± 0,013 | 0,935 | 0,777 | 0,776 | 0,926 |
| Random Forest | 0,743 ± 0,016 | 0,902 | 0,753 | 0,747 | 0,886 |

Regresi `production_hours_total` (signal probe): Dummy R² = −0,004 · Ridge 0,742 · RF 0,760.

**Template insight untuk notebook** (sel markdown setelah tabel):

> Model terbaik mencapai akurasi ±0,78 — jauh di atas Dummy 0,333, tetapi tidak
> sempurna karena noise irreducible sengaja disertakan dalam pembangkitan data.
> Angka ini menunjukkan pipeline bekerja pada dataset ini, dan menjadi kontras
> dengan dataset Kaggle yang AUC ≈ 0,50. Performa pada data workshop asli tetap
> harus divalidasi ulang dengan pengukuran jam kerja yang sesungguhnya.

### 2.7 Kesalahan yang SUDAH terbukti terjadi — jangan diulang

| Pitfall | Gejala | Cegah dengan |
|---|---|---|
| Target masuk fitur | Accuracy ≈ 1,000 | `assert TARGET not in features` + baca ulang daftar fitur |
| `production_hours_total` dipakai sebagai fitur | Accuracy ≈ 1,000 (proxy label) | Masuk daftar `FORBIDDEN` |
| Model linear error di data NaN | `ValueError: Input X contains NaN` | Imputasi **di dalam** ColumnTransformer |
| `LogisticRegression` tidak konvergen | `ConvergenceWarning ... 1000 iterations` | `StandardScaler` di pipeline, bukan menaikkan `max_iter` saja |
| Feature importance dibaca sebagai kausalitas | `delivery_deadline_days` masuk top-5 padahal tidak memengaruhi jam kerja | Tulis caveat: korelasi via segmen pelanggan, bukan sebab-akibat |
| RF mengalahkan linear? Tidak selalu | LogReg > RF di dataset ini | Lapor apa adanya; label tertil dari fungsi mulus mendukung model linear |
| Stratify dilupakan di split | Kelas tidak seimbang antar fold | `stratify=y` |

### 2.8 Penyimpanan metrik (opsional tapi disarankan)

Simpan hasil ke `models/baseline_complexity_metrics.json` (contoh struktur ada di
`models/baseline_complexity_metrics.json` dari run `scripts/baseline_complexity_model.py`).

---

## 3. Checklist sebelum lanjut

- [ ] File mentah tidak berubah (bandingkan ukuran/hash sebelum-sesudah)
- [ ] `order_complexity_cleaned.csv` lolos semua assert di 1.5
- [ ] Cleaning log lengkap: masalah → keputusan → alasan → hasil
- [ ] Notebook EDA tidak menaruh `production_hours_total` ke daftar fitur
- [ ] Tabel metrik baseline ada Dummy-nya (floor pembanding)
- [ ] Kesimpulan menyebut batasan data sintetis secara eksplisit
- [ ] `requirements.txt` sudah memuat `scikit-learn`
