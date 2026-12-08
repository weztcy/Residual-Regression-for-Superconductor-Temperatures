# Residual Regression for Superconductor Temperatures

## 1. Tujuan dan Ringkasan Eksekutif

Proyek ini memprediksi suhu kritis superkonduktor ($T_c$, dalam satuan Kelvin / K) dari **81 deskriptor numerik material** menggunakan protokol pemisahan berbasis **grup komposisi unsur** (`train` / `validation` / `test` $\approx$ 70/15/15) sehingga tidak ada kelompok himpunan unsur, formula kimia, maupun vektor fitur identik yang melintasi partisi. Evaluasi ini menguji kemampuan generalisasi **Residual MLP** (blok dense residual dengan `LayerNorm`, `GELU`, dan `Dropout`) terhadap **Plain MLP** serta baseline **Global Median**, **Ridge**, dan **Gradient Boosting (`HistGradientBoostingRegressor`)** ke komposisi material yang benar-benar belum pernah dilihat saat pelatihan.

### Ringkasan Hasil & Model Terpilih

- **Kandidat Neural Terpilih (berdasarkan MAE Validation terendah sesuai protokol):** `Residual MLP` (`ResMLP_MSE_h256_d0.15`, 4 blok residual, `hidden_dim=256`, `dropout=0.15`, loss MSE, 550.657 parameter, berhenti pada epoch terbaik ke-72). Model ini memperoleh **Validation MAE = 7,8533 K** ($R^2 = 0{,}8504$) dan pada **Locked Test Split** ($n = 3.177$ dari 503 grup unsur tak terlihat) mencapai **MAE = 9,4673 K**, **RMSE = 14,4361 K**, **MedAE = 5,1655 K**, dan **$R^2 = 0{,}8173$**.
- **Perbandingan terhadap Baseline:** Pada locked test split, `Residual MLP` terpilih melampaui `Plain MLP` (`MAE = 9,7244 K`), `Ridge` (`MAE = 13,2937 K`), dan `Median Baseline` (`MAE = 27,3142 K`), namun kalah **1,0171 K** di metrik MAE keseluruhan dari baseline pohon keputusan **`Gradient Boosting`** (`MAE = 8,4502 K`, `RMSE = 12,8167 K`, `MedAE = 4,7866 K`, `$R^2 = 0{,}8560$`).
- **Temuan Segmen & Ablasi:** `Residual MLP` terpilih unggul pada segmen suhu rendah `< 10 K` (`MAE = 4,1028 K` vs `4,2838 K` pada GBDT), material berunsur 2–3 (`2,67 K` dan `3,34 K`), serta grup komposisi langka/singleton (`5,90 K` vs `6,77 K` pada GBDT). Sebaliknya, pada keluarga kuprat/multi-unsur beranggota besar (`group_size > 20`) dan rezim suhu tinggi `>= 77 K`, `Gradient Boosting` menggeneralisasi lebih stabil (`13,39 K` vs `15,68 K`). Pada tabel ablasi yang dibekukan, konfigurasi `ResMLP_Huber10_h384_d0.15` sebenarnya mencatat `Test MAE = 8,0282 K` (`R² = 0,8591`), tetapi tidak dipilih sebagai model demo karena protokol pemilihan model dikunci pada `val_mae` (`8,4788 K` vs `7,8533 K`).
- **Model yang Didemokan:** Sesuai syarat Deep Learning, checkpoint **`artifacts/models/residual_mlp_best.pt`** (`ResMLP_MSE_h256_d0.15`) beserta **`artifacts/models/scaler.joblib`** dimuat langsung oleh halaman **Demo** aplikasi Streamlit untuk inferensi tunggal maupun batch CSV, dilengkapi interval konformal 90% ($\pm 20{,}05\text{ K}$) yang dikalibrasi khusus pada partisi validation.

---

## 2. Sumber Data, Audit Integritas, EDA, dan Protokol Split

### 2.1 Sumber dan Lisensi

- **Dataset:** [UCI Superconductivity Data](https://archive.ics.uci.edu/dataset/464/superconductivty%2Bdata), Kam Hamidieh (2018), DOI `10.24432/C53P47`.
- **Lisensi:** CC BY 4.0.
- **Unit Observasi:** Satu entri komposisi material superkonduktor yang dipasangkan per indeks antara `dataset/train.csv` (81 deskriptor numerik + `critical_temp`) dan `dataset/unique_m.csv` (86 kolom stoikiometri unsur `H`–`Rn` + `critical_temp` + `material`).
- **Target & Batasan Penggunaan:** `critical_temp` dalam satuan Kelvin (K). Prediksi merupakan estimasi statistik berbasis deskriptor komposisional dan memerlukan validasi eksperimental terpisah sebelum penggunaan ilmiah.
- **Metrik Utama:** MAE (K), RMSE (K), MedAE (K), dan $R^2$.

### 2.2 Verifikasi SHA-256 dan Audit Korespondensi

| File Sumber | Jumlah Baris | SHA-256 Ekspektasi | SHA-256 Aktual | Status |
|---|---|---|---|---|
| [train.csv](dataset/train.csv) | 21.263 | `4dfb6e3a1f6ffd969e5a5e42f093c4800d1e2a6c8b1e309f8fcd9f23d86952f3` | `4dfb6e3a1f6ffd969e5a5e42f093c4800d1e2a6c8b1e309f8fcd9f23d86952f3` | Cocok |
| [unique_m.csv](dataset/unique_m.csv) | 21.263 | `b68ae6b55ea8581eff8b1ffba073a899db7e2d2f7f3b781bb0802f643f51e5f7` | `b68ae6b55ea8581eff8b1ffba073a899db7e2d2f7f3b781bb0802f643f51e5f7` | Cocok |

Hasil audit korespondensi sebelum penggabungan (tercatat di [data_manifest.json](artifacts/processed/data_manifest.json)):
- **Kesetaraan baris & target per indeks:** `21.263 == 21.263`, selisih maksimum `critical_temp` antar-file = `0,0 K`.
- **Konsistensi jumlah unsur:** `0` ketidakcocokan antara kolom `number_of_elements` di `train.csv` dan jumlah kolom unsur bernilai positif (`> 0`) di `unique_m.csv`.
- **Konsistensi agregat massa atom:** Selisih maksimum absolut `mean_atomic_mass`, `wtd_mean_atomic_mass`, dan `range_atomic_mass` yang dihitung ulang dari stoikiometri `unique_m.csv` terhadap `train.csv` adalah `0,0100` (selisih pembulatan massa atom standar; median selisih `0,0`).
- **Kebersihan nilai:** `0` nilai kosong (`NaN`), `0` nilai non-hingga (`inf`), dan `0` fitur bervariansi nol pada partisi train. Jumlah baris tetap `21.263` dari `raw_loaded` $\rightarrow$ `after_finite_check` $\rightarrow$ `final_split_ready`.

### 2.3 Audit Duplikat, Konflik Suhu, dan Pencegahan Kebocoran

- **Pengelompokan Komposisi (`UnionFind`):** Grup dibentuk dari himpunan unsur aktif (`> 0`) lalu digabungkan bila memiliki `material` identik atau hash 81-fitur identik. Total terbentuk **3.365 grup terhubung**, `15.542` formula unik, dan `15.165` hash fitur unik.
- **Konflik Pengukuran Suhu:** Ditemukan `2.261` formula material berulang (`5.721` baris ekstra) dengan variasi `critical_temp` (median spread `2,50 K`, maksimum `125,0 K` misalnya pada `H2S1` rentang `60,0–185,0 K` akibat perbedaan tekanan/sintesis, `Tl2Ba2Cu1O6` `10,0–117,0 K`, dan `Y1Ba2Cu3O7` `30,3–130,0 K`). Semua pengukuran berulang tersebut **dipertahankan** untuk mencerminkan variasi eksperimental nyata dan **dikunci dalam satu partisi**.
- **Verifikasi Anti-Kebocoran:** Overlap lintas-split untuk `group_id`, `element_set`, `material`, dan `feature_hash` seluruhnya **0**. Kolom `material` hanya dipakai untuk pengelompokan, audit, dan label tampilan; hanya 81 deskriptor numerik yang menjadi input model, dan `StandardScaler` hanya di-fit pada partisi `train`.

### 2.4 Distribusi Target dan Profil Split (70 / 15 / 15)

Statistik target keseluruhan ([eda_summary.json](artifacts/processed/eda_summary.json)): `mean = 34,42 K`, `std = 34,25 K`, `median = 20,00 K`, `min = 0,0002 K`, `max = 185,00 K`, `skewness = 0,8602`.

| Split | Baris (n) | Porsi Baris | Grup Komposisi | Porsi Grup | Formula Unik | Mean $T_c$ (K) | Median $T_c$ (K) | Std $T_c$ (K) | Rentang $T_c$ (K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `train` | 14.822 | 69,71% | 2.417 | 71,83% | 11.092 | 34,79 | 19,80 | 34,89 | 0,001 – 185,0 |
| `val` | 3.264 | 15,35% | 445 | 13,22% | 2.112 | 32,97 | 20,20 | 31,66 | 0,001 – 130,0 |
| `test` | 3.177 | 14,94% | 503 | 14,95% | 2.338 | 34,20 | 20,40 | 33,78 | 0,0002 – 134,0 |

---

## 3. Arsitektur Model, Pelatihan, dan Ablasi

### 3.1 Lingkungan & Konfigurasi Pelatihan

- **Perangkat:** `NVIDIA GeForce RTX 3060 Laptop GPU` (6,0 GB VRAM, `cuda`), CPU 16 thread, Python `3.12.10`, `torch 2.14.1+cu126`, `scikit-learn 1.9.1`, `pandas 3.1.2`, `numpy 2.5.5`, `streamlit 1.68.0`.
- **Seed Deterministik:** `42`.
- **Preprocessing:** `StandardScaler` fit hanya pada `train` (`14.822 × 81`), lalu diterapkan ke `val` dan `test`. Output prediksi di-clamp fisik $\ge 0{,}0\text{ K}$.

### 3.2 Baseline dan Model Neural

1. **Median Baseline (`DummyRegressor`):** `strategy="median"` (durasi `0,002 dtk`).
2. **Ridge (`Ridge`):** `alpha=1.0` dipilih berdasarkan `val_mae` dari `[0.1, 1.0, 10.0, 100.0, 500.0]` (durasi `0,091 dtk`).
3. **Gradient Boosting (`HistGradientBoostingRegressor`):** `loss="squared_error"`, `max_leaf_nodes=31`, `max_iter=500`, `learning_rate=0.05`, `l2_regularization=1.0` dipilih pada `val_mae` (durasi `24,048 dtk`).
4. **Plain MLP (`PlainMLP`):** Proyeksi `81 → hidden_dim` + 4 blok dense sekuensial (`Linear → LayerNorm → GELU → Dropout`) tanpa koneksi residual, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, early stopping berbasis `val_mae` (`patience=22`, `max_epochs=140`, `batch_size=256`).
5. **Residual MLP (`ResidualMLP`):** Proyeksi awal `81 → hidden_dim` + 4 blok residual pre-norm (`x + Linear(Dropout(GELU(Linear(LayerNorm(x)))))` dengan `LayerNorm`, `GELU`, dan `Dropout` di setiap blok) + head `LayerNorm → Linear(hidden_dim, 1)`.

### 3.3 Hasil Ablasi Neural (Validation vs Locked Test)

Sumber: [neural_ablation.csv](artifacts/metrics/neural_ablation.csv) dan [experiment_summary.json](artifacts/metrics/experiment_summary.json).

| Run ID | Arsitektur | Loss | Dim | Blok | Dropout | Best Epoch | Durasi (dtk) | Val MAE (K) | Test MAE (K) | Test RMSE (K) | Test $R^2$ | Terpilih |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `PlainMLP_MSE_h256_d0.15` | PlainMLP | MSE | 256 | 4 | 0,15 | 70/92 | 49,22 | 8,2506 | 9,7244 | 14,4337 | 0,8173 | Plain terbaik |
| `PlainMLP_Huber5_h256_d0.15` | PlainMLP | Huber ($\delta=5$) | 256 | 4 | 0,15 | 71/93 | 46,00 | 8,7993 | 8,5037 | 13,3239 | 0,8444 | — |
| `ResMLP_MSE_h256_d0.15` | ResidualMLP | MSE | 256 | 4 | 0,15 | 72/94 | 70,87 | **7,8533** | 9,4673 | 14,4361 | 0,8173 | **Ya (Demo)** |
| `ResMLP_Huber5_h256_d0.10` | ResidualMLP | Huber ($\delta=5$) | 256 | 4 | 0,10 | 47/69 | 54,74 | 8,8579 | 8,5936 | 13,4031 | 0,8425 | — |
| `ResMLP_Huber5_h256_d0.15` | ResidualMLP | Huber ($\delta=5$) | 256 | 4 | 0,15 | 30/52 | 41,42 | 8,9642 | 8,2924 | 12,6032 | 0,8607 | — |
| `ResMLP_Huber5_h256_d0.25` | ResidualMLP | Huber ($\delta=5$) | 256 | 4 | 0,25 | 48/70 | 57,05 | 8,9731 | 8,2473 | 12,7377 | 0,8577 | — |
| `ResMLP_Huber10_h384_d0.15` | ResidualMLP | Huber ($\delta=10$) | 384 | 4 | 0,15 | 100/122 | 98,73 | 8,4788 | 8,0282 | 12,6779 | 0,8591 | — |

---

## 4. Evaluasi Kuantitatif, Analisis Segmen, dan Contoh Kasus

### 4.1 Tabel Metrik Keseluruhan per Split

Sumber: [metrics_overall.csv](artifacts/metrics/metrics_overall.csv).

| Model | Split | Support (n) | MAE (K) | RMSE (K) | MedAE (K) | $R^2$ | Mean Bias (K) |
|---|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | `train` | 14.822 | 4,0976 | 6,6761 | 2,3069 | 0,9634 | +0,0016 |
| Residual MLP | `train` | 14.822 | 5,6520 | 9,2975 | 3,0914 | 0,9290 | +1,3981 |
| Plain MLP | `train` | 14.822 | 5,9893 | 9,4201 | 3,3998 | 0,9271 | -0,3838 |
| Ridge | `train` | 14.822 | 12,6393 | 17,2526 | 9,1953 | 0,7555 | +0,5693 |
| Median Baseline | `train` | 14.822 | 27,8817 | 37,9751 | 17,0100 | -0,1845 | -14,9881 |
| **Residual MLP** | **`val`** | **3.264** | **7,8533** | **12,2425** | **4,0391** | **0,8504** | +1,9626 |
| Gradient Boosting | `val` | 3.264 | 8,1958 | 12,9524 | 4,3195 | 0,8326 | +3,3769 |
| Plain MLP | `val` | 3.264 | 8,2506 | 12,7923 | 4,5972 | 0,8367 | +1,7031 |
| Ridge | `val` | 3.264 | 13,2520 | 17,8466 | 9,8154 | 0,6821 | +3,1748 |
| Median Baseline | `val` | 3.264 | 26,0060 | 34,2832 | 16,9425 | -0,1731 | -13,1701 |
| **Gradient Boosting** | **`test`** | **3.177** | **8,4502** | **12,8167** | **4,7866** | **0,8560** | **-0,2350** |
| **Residual MLP** | **`test`** | **3.177** | **9,4673** | **14,4361** | **5,1655** | **0,8173** | **-0,9906** |
| Plain MLP | `test` | 3.177 | 9,7244 | 14,4337 | 5,3952 | 0,8173 | -2,1935 |
| Ridge | `test` | 3.177 | 13,2937 | 17,5151 | 10,3109 | 0,7310 | +0,9379 |
| Median Baseline | `test` | 3.177 | 27,3142 | 36,7144 | 17,0100 | -0,1818 | -14,4005 |

### 4.2 Evaluasi Tersegmen pada Locked Test Split

Sumber: [metrics_segmented.csv](artifacts/metrics/metrics_segmented.csv) dan [test_predictions.csv](artifacts/metrics/test_predictions.csv).

| Dimensi Segmen | Nilai Segmen | Support (n) | Ridge MAE (K) | GBDT MAE (K) | Plain MLP MAE (K) | Residual MLP MAE (K) | Residual MLP Bias (K) |
|---|---|---:|---:|---:|---:|---:|---:|
| Rentang Suhu | `< 10 K (Low-Tc)` | 1.152 | 9,6200 | 4,2838 | 4,4298 | **4,1028** | +2,9513 |
| Rentang Suhu | `10–30 K (Conventional)` | 715 | 13,6920 | **8,5701** | 8,8213 | 8,7784 | +0,9584 |
| Rentang Suhu | `30–77 K (Intermediate)` | 742 | 12,5126 | **11,0215** | 12,4086 | 13,7041 | +0,1961 |
| Rentang Suhu | `>= 77 K (High-Tc / LN2)` | 568 | 21,2637 | **13,3905** | 18,0932 | 15,6800 | -12,9894 |
| Jumlah Unsur | `1` unsur | 26 | 4,7552 | **2,1353** | 3,3703 | 3,0494 | +0,4825 |
| Jumlah Unsur | `2` unsur | 442 | 6,7707 | 2,9182 | 2,8082 | **2,6672** | -0,0342 |
| Jumlah Unsur | `3` unsur | 647 | 8,9581 | 3,4590 | 3,6649 | **3,3445** | -0,1470 |
| Jumlah Unsur | `4` unsur | 371 | 12,5822 | **8,0370** | 11,3848 | 10,1518 | +0,3352 |
| Jumlah Unsur | `5` unsur | 1.241 | 15,9583 | **11,7497** | 13,6760 | 13,5999 | -2,2876 |
| Jumlah Unsur | `6` unsur | 248 | 18,4987 | **11,5907** | 12,7172 | 12,2503 | +0,7194 |
| Jumlah Unsur | `7+` unsur | 202 | 21,0989 | **13,9869** | 14,0837 | 14,7218 | -2,5421 |
| Dukungan Grup | `Singleton (1)` | 181 | 13,7613 | 6,7687 | 6,7125 | **5,9015** | -0,7964 |
| Dukungan Grup | `Small (2–5)` | 592 | 10,2761 | 5,6976 | **5,4399** | 5,5363 | +1,4784 |
| Dukungan Grup | `Medium (6–20)` | 1.032 | 12,7414 | **7,4260** | 8,0962 | 7,7148 | -0,2661 |
| Dukungan Grup | `Large (> 20)` | 1.372 | 14,9495 | **10,6301** | 13,1952 | 12,9522 | -2,6266 |

- **Kalibrasi Interval Prediksi Konformal (90%):** Kuantil absolut residual pada `val` adalah $q_{90} = \pm 20{,}0487\text{ K}$ (coverage `val` = `90,04%`). Pada locked `test`, empirical coverage mencapai **`85,14%`** — penurunan ~4,9 poin persentase mencerminkan *distribution shift* antargrup komposisi yang tidak terlihat (non-exchangeability antarkeluarga material baru).

### 4.3 Contoh Sukses & Gagal pada Locked Test Split

- **Contoh Sukses (Residual MLP):**
  - `Bi3Rh1` (`Rh|Bi`, `GRP-0983`, `group_size=10`): Aktual `3,15 K`, Prediksi Residual MLP **`3,1502 K`** (`|error| = 0,0002 K`), GBDT `2,4182 K`.
  - `La1Bi1S0.8Se1.2F0.5O0.5` (`O|F|S|Se|La|Bi`, `GRP-3176`, `group_size=8`): Aktual `3,60 K`, Prediksi Residual MLP **`3,5997 K`** (`|error| = 0,0003 K`), GBDT `6,3470 K`.
  - `Mo8.75Zr91.25` (`Zr|Mo`, `GRP-1557`, `group_size=19`): Aktual `5,00 K`, Prediksi Residual MLP **`4,9992 K`** (`|error| = 0,0008 K`), GBDT `5,2899 K`.
- **Contoh Gagal (Residual MLP):**
  - *Over-prediction terbesar:* `Tl1Sr2Ca1Cu2F0.2O` (`O|F|Ca|Cu|Sr|Tl`, `GRP-0264`, `group_size=4`): Aktual `40,0 K`, Prediksi Residual MLP `125,99 K` (`+85,99 K`; GBDT `73,69 K`).
  - *Under-prediction terbesar:* `Mo0.25Sr2Y1Cu2.75O7` (`O|Cu|Sr|Y|Mo`, `GRP-0229`, `group_size=23`): Aktual `88,0 K` (muncul berulang pada `87,0–88,0 K`), Prediksi Residual MLP `16,41 K` (`-71,59 K`; GBDT `33,69 K`).
- **Keterbatasan & Anggapan:** Deskriptor agregat komposisional tidak memuat parameter struktur kristal, tekanan eksternal, maupun kondisi doping/annealing, sehingga formula dengan stoikiometri mirip/identik tetap bisa memiliki $T_c$ berbeda jauh dan komposisi berunsur baru sulit diekstrapolasi secara penuh.

---

## 5. Grafik Analitis PNG dan QA Tangkapan Layar Streamlit

### 5.1 Grafik Analitis Wajib (`figures/`)

| Grafik PNG | Deskripsi | Dimensi & Metode |
|---|---|---|
| [distribusi-suhu.png](figures/distribusi-suhu.png) | Distribusi & kuantil target $T_c$ (K) per split | `3034×1332 px` (Matplotlib/Seaborn, 200 dpi) |
| [profil-grup.png](figures/profil-grup.png) | Dukungan ukuran grup & jumlah unsur per split | `3034×1331 px` (Matplotlib/Seaborn, 200 dpi) |
| [kurva-training.png](figures/kurva-training.png) | Kurva train/val loss & val MAE (MSE vs Huber, Residual vs Plain) | `3034×1332 px` (Matplotlib/Seaborn, 200 dpi) |
| [prediksi-vs-aktual.png](figures/prediksi-vs-aktual.png) | Scatter aktual vs prediksi Residual MLP + garis $y=x$ & bias residual | `3033×1373 px` (Matplotlib/Seaborn, 200 dpi) |
| [mae-per-segmen.png](figures/mae-per-segmen.png) | Perbandingan MAE Test antarmodel menurut rentang suhu & jumlah unsur | `3134×1373 px` (Matplotlib/Seaborn, 200 dpi) |

### 5.2 Tautan & Tabel QA Tangkapan Layar Streamlit (`streamlit/screenshots/`)

Sumber manifest: [screenshots_manifest.json](streamlit/screenshots/screenshots_manifest.json).

| Rute | Full Page (`streamlit/screenshots/full page/`) | Dimensi Full Page | 16:9 (`streamlit/screenshots/16 9/`) | Dimensi 16:9 | State Halaman | Overflow / Eksepsi | Status QA |
|---|---|---|---|---|---|---|---|
| `/` (Ikhtisar) | [01-ikhtisar-full-page.png](<streamlit/screenshots/full page/01-ikhtisar-full-page.png>) | `2880×3016` | [01-ikhtisar-16-9.png](<streamlit/screenshots/16 9/01-ikhtisar-16-9.png>) | `3840×2160` | Tampilan awal terisi | `False` / `0` | **PASS** |
| `/evaluasi` | [02-evaluasi-full-page.png](<streamlit/screenshots/full page/02-evaluasi-full-page.png>) | `2880×4468` | [02-evaluasi-16-9.png](<streamlit/screenshots/16 9/02-evaluasi-16-9.png>) | `3840×2160` | Tampilan awal terisi | `False` / `0` | **PASS** |
| `/demo` | [03-demo-full-page.png](<streamlit/screenshots/full page/03-demo-full-page.png>) | `2880×2120` | [03-demo-16-9.png](<streamlit/screenshots/16 9/03-demo-16-9.png>) | `3840×2160` | Demo dijalankan (`Cd0.17Tl0.83` $\rightarrow$ `3.58 K`) | `False` / `0` | **PASS** |
| `/galeri-kesalahan` | [04-galeri-kesalahan-full-page.png](<streamlit/screenshots/full page/04-galeri-kesalahan-full-page.png>) | `2880×3038` | [04-galeri-kesalahan-16-9.png](<streamlit/screenshots/16 9/04-galeri-kesalahan-16-9.png>) | `3840×2160` | Tampilan awal terfilter (`>= 10 K`, 10 baris/hal) | `False` / `0` | **PASS** |

*(Catatan: inspeksi visual tahap pertama menemukan pemotongan kolom paling kanan pada tabel ablasi di `/evaluasi`, label kartu grup di `/demo`, dan tinggi tabel di `/galeri-kesalahan`; ketiganya telah diperbaiki lalu ditangkap ulang dan diverifikasi bersih.)*

---

## 6. Panduan Reproduksi End-to-End, Checkpoint, dan Verifikasi

### 6.1 Jalur Checkpoint & Artefak Penting

- Checkpoint Residual MLP terpilih: `artifacts/models/residual_mlp_best.pt`
- Checkpoint Plain MLP pembanding: `artifacts/models/plain_mlp_best.pt`
- Scaler fit pada train: `artifacts/models/scaler.joblib`
- Kalibrasi konformal 90%: `artifacts/models/conformal_calibration.json`
- Skema fitur & contoh demo: `artifacts/processed/feature_schema.json`, `artifacts/processed/demo_examples.json`
- Dependensi dibekukan: [requirements.txt](requirements.txt)

### 6.2 Perintah Reproduksi Teruji (PowerShell / Windows)

```powershell
# 1. Buat virtual environment Python 3.12 dan pasang dependensi
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Smoke run terpisah (dataset kecil di artifacts/smoke/)
.\.venv\Scripts\python.exe -m src.data_prep --smoke
.\.venv\Scripts\python.exe -m src.train_eval --smoke
.\.venv\Scripts\python.exe -m scripts.export_charts --smoke

# 3. Pipeline penuh (audit data, split grup 70/15/15, training baseline & neural, evaluasi)
.\.venv\Scripts\python.exe -m src.data_prep
.\.venv\Scripts\python.exe -m src.train_eval
.\.venv\Scripts\python.exe -m scripts.export_charts

# 4. Uji otomatis (reproduksibilitas split, kecocokan inferensi demo, validasi skema, smoke artifacts)
.\.venv\Scripts\python.exe -m pytest -v

# 5. Jalankan aplikasi Streamlit multipage (tema gelap)
.\.venv\Scripts\python.exe -m streamlit run streamlit/app.py

# 6. Tangkap tangkapan layar full-page otomatis seluruh 4 rute
.\.venv\Scripts\python.exe -m scripts.capture_screenshots --port 8511
```

### 6.3 Hasil Verifikasi Akhir

- **Pytest (`.\.venv\Scripts\python.exe -m pytest -v`):** `4 passed in 8.55s` (`test_split_reproducibility_and_zero_leakage`, `test_inference_matches_saved_test_predictions`, `test_demo_schema_validation_rejects_bad_inputs`, `test_smoke_artifacts_separated_and_valid`).
- **Kecocokan Pipeline Inferensi vs Evaluasi Test:** `checkpoint_reload_max_diff_K = 0.0` (identik hingga presisi mesin).
- **Smoke Run Terpisah:** Tersimpan di `artifacts/smoke/` (`413` baris, 75 grup) tanpa menimpa artefak penuh (`21.263` baris).
- **Navigasi & Pengalaman Aplikasi:** Keempat rute (`/`, `/evaluasi`, `/demo`, `/galeri-kesalahan`) terverifikasi dapat diakses baik via navigasi sidebar dalam satu sesi maupun URL langsung pada sesi baru tanpa eksepsi Streamlit maupun overflow horizontal.
