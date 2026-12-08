# Residual Regression for Superconductor Temperatures

**Kategori proyek** · Deep Learning

Prediksi suhu kritis dalam kelvin dari 81 deskriptor material. Split berbasis komposisi menguji apakah jaringan residual bisa menggeneralisasi ke kelompok komposisi yang tidak pernah dilihat.

## 1. Ruang lingkup dan persiapan

Jalankan proyek ini sampai model terlatih, evaluasi terukur, aplikasi Streamlit berfungsi, seluruh PNG diverifikasi, dan `final_report.md` berisi hasil aktual. Kerjakan dari folder tempat `TASK.md` berada. Gunakan judul bahasa Inggris di atas untuk aplikasi dan laporan, serta Bahasa Indonesia untuk penjelasan pengguna.

- Periksa ruang disk, Python yang kompatibel dengan pustaka, RAM dan ketersediaan GPU. Buat virtual environment dan bekukan versi dependensi yang berhasil dipakai dalam `requirements.txt`. Simpan seed, parameter, perangkat dan versi paket. Pakai profil CPU ringan bila perlu dan laporkan kapasitas pelatihan yang benar-benar digunakan.
- Sediakan jalur Python yang bisa dijalankan ulang dari root untuk persiapan, training/evaluasi, ekspor grafik dan tangkapan layar. Buat smoke run dengan input kecil yang sengaja dipisahkan dari eksperimen penuh. Tangani encoding UTF-8, path Windows dan Linux, seed, kegagalan baca dan format yang tidak valid.
- Perlakukan file dalam `dataset/` sebagai sumber. Verifikasi SHA-256 dalam tabel lalu simpan data olahan, ID/split, catatan duplikat dan mapping label di `artifacts/`. Simpan jumlah data sebelum dan setelah setiap perubahan. Definisikan unit observasi, target atau sasaran generasi, batasan penggunaan serta metrik utama.
- Jalankan EDA sebelum training. Simpan ringkasan ukuran, isi kosong, duplikat, distribusi panjang dan label atau atribut, serta potensi kebocoran dan mismatch lintas split. Gunakan diagnosis test untuk pelaporan setelah protokol dibekukan. Fit preprocessing yang dipelajari hanya pada partisi train yang diizinkan.
- Setelah pelatihan, simpan checkpoint/model, tokenizer atau vectorizer, skema output, log training, tabel metrik dan prediksi evaluasi. Catat konfigurasi final serta cara pemilihan model. Masukkan model terpilih dan preprocessing yang sama ke aplikasi. Jika kandidat utama kalah dari baseline, laporkan hasil keduanya dan jelaskan model yang didemokan.

**Syarat selesai untuk Deep Learning.** Implementasikan dan latih Residual MLP pada dataset lokal. Simpan checkpoint dan bukti kurva pelatihan, evaluasi model neural pada split test yang terkunci, lalu panggil checkpoint tersebut lewat halaman Demo. Tampilkan hasil baseline berdampingan pada halaman Evaluasi.

## 2. Dataset lokal dan sumber

**Superconductivity Data** · CSV dengan deskriptor material numerik · 21.263 entri material dengan 81 deskriptor

| File di `dataset/` | Isi terverifikasi | SHA-256 |
|---|---|---|
| [train.csv](dataset/train.csv) | 21.263 record | `4dfb6e3a1f6ffd969e5a5e42f093c4800d1e2a6c8b1e309f8fcd9f23d86952f3` |
| [unique_m.csv](dataset/unique_m.csv) | 21.263 record | `b68ae6b55ea8581eff8b1ffba073a899db7e2d2f7f3b781bb0802f643f51e5f7` |

- [UCI Superconductivity Data](https://archive.ics.uci.edu/dataset/464/superconductivty%2Bdata), Kam Hamidieh (2018), DOI 10.24432/C53P47. Lisensi CC BY 4.0. Kedua CSV diekstrak dari arsip sumber.

Pemeriksaan awal menemukan 3.365 kombinasi himpunan unsur. Target dan jumlah unsur cocok per indeks pada kedua file saat diperiksa. Lakukan verifikasi deskriptor tambahan sebelum menentukan grup final.

## 3. Protokol proyek dan halaman aplikasi

### Data, fitur, dan eksperimen

1. Baca `train.csv` berisi 81 deskriptor numerik dan `critical_temp` berunit K. Gunakan `unique_m.csv` untuk memeriksa identitas material, jumlah elemen dan kelompok komposisi. Sebelum memasangkan baris, cek panjang dan kesetaraan target per indeks, kesesuaian `number_of_elements` dengan elemen yang positif, dan konsistensi fitur agregat yang dapat dihitung. Jika korespondensi gagal, perbaiki mapping dengan bukti atau dokumentasikan dan gunakan pengelompokan berbasis hash deskriptor tanpa menggabungkan baris secara spekulatif.
2. Bentuk grup dari himpunan kolom unsur dengan jumlah positif, dan cek formula identik/fitur identik agar tidak melintas split. Bentuk split train/validation/test berbasis grup sekitar 70/15/15. Laporkan ukuran baris/grup aktual dan ketidakseimbangan target tiap split. Audit konflik suhu untuk komposisi yang sama dan pertahankan perbedaan pengukuran yang masuk akal sambil menahannya dalam satu partisi. Hindari memasukkan suhu dari file mana pun sebagai fitur. Gunakan formula hanya untuk pengelompokan, label tampilan dan audit; gunakan 81 deskriptor numerik untuk model.
3. Pakai median global, ridge dan gradient boosting sebagai baseline. Latih **Residual MLP** dengan beberapa blok dense residual, LayerNorm, aktivasi GELU dan dropout yang disetel pada validation. Bandingkan dengan MLP tanpa residual. Standardize input pada train. Uji Huber vs MSE pada validation, gunakan early stopping berdasarkan MAE, lalu simpan scaler dan checkpoint. Jika memakai transformasi target, kembalikan output ke kelvin sebelum pengukuran. Simpan seed, learning rate, parameter dan durasi.
4. Laporkan MAE dan RMSE dalam kelvin, median absolute error, dan R². Lakukan pengukuran per kelompok suhu, jumlah unsur dan dukungan grup. Visualisasikan observed vs predicted dan bias residual. Laporkan apakah residual MLP melampaui baseline dan diskusikan komposisi yang tidak terwakili. Bila membuat rentang prediksi, kalibrasikan hanya pada validation dan ukur coverage test. Gunakan hasil sebagai estimasi dataset, dengan validasi eksperimen terpisah untuk penggunaan ilmiah.

### Grafik PNG wajib

- `distribusi-suhu.png` untuk distribusi target dalam kelvin per split.
- `profil-grup.png` untuk ukuran grup dan jumlah unsur per split.
- `kurva-training.png` untuk loss serta MAE validation.
- `prediksi-vs-aktual.png` untuk residual MLP dengan garis identitas.
- `mae-per-segmen.png` untuk perbandingan model berdasarkan rentang suhu atau jumlah unsur.

### Konten tiap halaman Streamlit

- **Ikhtisar** menampilkan ciri material, ukuran split dan distribusi suhu.
- **Evaluasi** menyediakan filter model, rentang suhu dan jumlah unsur, lalu menampilkan skor dan residual.
- **Demo** menerima contoh material tersimpan atau CSV dengan 81 kolom fitur sesuai skema. Validasi kelengkapan, urutan fitur, dan nilai yang tidak hingga. Tampilkan prediksi kelvin serta ekspor hasil untuk batch.
- **Galeri Kesalahan** menampilkan sampel dengan prediksi terlalu tinggi/rendah dan fitur terkait, serta filter kelompok dan error absolut.

## 4. Struktur hasil dan cara menjalankan

Gunakan struktur berikut dari root proyek. Tambahkan modul seperlunya dan dokumentasikan perintah yang benar-benar telah diuji di `final_report.md`.

```text
TASK.md
dataset/                           file sumber yang sudah tersedia
src/                               persiapan, training, evaluasi dan inferensi bersama
scripts/                           utilitas ekspor grafik dan tangkapan layar
artifacts/
  processed/                       data kerja dan manifest split
  models/                          checkpoint serta tokenizer atau pipeline
  metrics/                         tabel hasil, log eksperimen dan prediksi
visualizations/                    grafik analitis PNG
.streamlit/config.toml             konfigurasi tema
app.py                             entry point aplikasi multipage
screenshots/                       tangkapan layar aplikasi PNG
requirements.txt                   versi dependensi yang dapat dipasang ulang
final_report.md                    laporan hasil akhir proyek
```

- Sediakan urutan perintah instalasi, persiapan data, training, evaluasi, ekspor chart, jalankan aplikasi, dan tangkap layar. Jalankan aplikasi dari root dengan `python -m streamlit run app.py`. Beri pesan yang dapat ditindaklanjuti saat model atau tabel metrik hilang.
- Gunakan metrik yang sudah disimpan untuk halaman evaluasi dan muat checkpoint lokal untuk demo interaktif. Gunakan caching untuk model atau data besar. Validasi input kosong, terlalu panjang dan format salah. Tetapkan batas yang eksplisit, pertahankan status form secara wajar, dan tampilkan label serta satuan metrik. Uji bahwa filter dan unduhan menghasilkan data yang sesuai.
- Tetapkan `[theme]` dengan `base = "dark"` pada `.streamlit/config.toml`. Terapkan tema gelap pula pada chart, legenda, tabel dan input. Gunakan navigasi jelas, kontras teks yang terbaca, layout tanpa overflow horizontal, dan halaman demonstrasi yang langsung dapat digunakan. Uji seluruh rute dari sesi baru serta navigasi antarhalaman. Gunakan empat halaman yang ditetapkan pada bagian 3.

## 5. Ekspor PNG dan tangkapan layar full page

1. Ekspor **semua grafik wajib** ke `visualizations/` sebagai PNG asli dari skrip grafik, misalnya dengan Matplotlib atau Plotly + Kaleido. Simpan ukuran dan metode ekspor. Gunakan resolusi minimal 1.600 px lebar atau sekitar 200 dpi untuk grafik berukuran wajar. Periksa judul, label sumbu, tick, legenda, anotasi, margin dan kontras pada file akhir.
2. Jalankan Streamlit lokal, buka navigasi, dan inventarisasi semua rute yang bisa diakses. Gunakan Playwright Chromium atau alat browser yang mendukung full-page dengan viewport desktop awal **1.440 × 1.000 CSS px** dan scale **2×**. Gunakan keadaan visual yang bisa direproduksi. Buka panel yang mengandung konten utama. Untuk Demo, isi contoh aman, jalankan inferensi dan tunggu hasil muncul.
3. Untuk setiap rute, catat URL, judul, konten akhir halaman dan widget yang harus terlihat. Tunggu heading/rute, font, grafik dan data siap, lalu periksa spinner, error dan console. Scroll kontainer halaman sampai bawah bila diperlukan untuk memicu konten lazy-load, kemudian kembalikan posisi scroll ke atas sebelum menangkap.
4. Simpan satu full-page PNG per halaman, misalnya `screenshots/01-ikhtisar-full-page.png`, `02-evaluasi-full-page.png`, `03-demo-full-page.png`, dan `04-galeri-kesalahan-full-page.png`. Tangkap juga tiap rute tambahan bila dibuat. Gunakan `full_page=True` jika seluruh dokumen benar-benar bisa ditangkap. Periksa scroll container Streamlit dengan membandingkan `scrollHeight` dan `clientHeight`; bila konten berada pada scroller internal, sesuaikan tinggi viewport ke tinggi konten pada lebar tetap atau perluas scroller saat capture tanpa mengubah susunan UI. Untuk halaman yang melebihi batas browser, gunakan penjahitan tile yang tervalidasi sebagai PNG utuh, dengan top/bottom dan sidebar konsisten.
5. Verifikasi setiap gambar baik dalam tampilan keseluruhan maupun zoom 100%. Pastikan judul, navigasi, konten pertama dan terakhir, chart, legenda, serta bagian bawah halaman terlihat. Periksa tidak ada label, kartu, tabel atau panel yang terpotong, tile berulang, scroll horizontal, area kosong akibat salah ukuran, atau overlap. Gunakan wrapping/paginasi yang jelas untuk tabel dalam UI dan pastikan area preview utuh. Betulkan layout atau capture lalu tangkap ulang bila perlu. Catat dimensi piksel, rute, state, metode, dan status QA setiap PNG dalam laporan.

[Rujukan tema Streamlit](https://docs.streamlit.io/develop/concepts/configuration/theming) · [Rujukan screenshot Playwright](https://playwright.dev/docs/screenshots).

## 6. Laporan dan verifikasi akhir

Isi `final_report.md` dengan hasil yang dapat diperiksa:

1. Judul, tujuan, ringkasan hasil dan model terpilih berdasarkan metrik aktual.
2. Sumber dan lisensi, ukuran data asli dan hasil audit, skema, distribusi, aturan cleaning, protokol split dan pencegahan leakage.
3. Baseline, arsitektur, fitur/tokenizer, parameter, seed, perangkat, durasi, dan metode pemilihan. Untuk SSL, tambahkan anggaran label, aturan karantina label, penerimaan pseudo-label dan ablasinya.
4. Tabel metrik dengan split, support atau denominator, variasi yang relevan, serta interpretasi perbandingan. Tautkan prediksi tersimpan, contoh sukses dan gagal, keterbatasan dan anggapan. Gunakan angka yang bersumber dari file metrik.
5. Tautan relatif ke masing-masing grafik PNG dan semua screenshot halaman. Sertakan tabel QA tangkapan layar, langkah menjalankan demo, setup environment, perintah reproduksi end-to-end, dan jalur checkpoint.
6. Uji eksekusi dari environment bersih sejauh layak. Jalankan smoke test loader dan inferensi, pastikan pemisahan data bertahan saat diulang, cocokkan output demo dengan pipeline inferensi untuk contoh yang sama, lalu buka tiap rute dan PNG. Periksa tautan relatif dan isi laporan sebelum menandai selesai. Jika ada kegagalan, perbaiki dan ulangi pemeriksaannya. Catat batasan teknis yang masih tersisa dengan langkah yang sudah dicoba.
