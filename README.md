# Klasifikasi Suara Lingkungan Perkotaan Berbasis Fitur MFCC

Perbandingan **Gaussian Naïve Bayes** dan **K-Nearest Neighbors (K-NN)** pada dataset
**UrbanSound8K**, dengan evaluasi bebas kebocoran data (split per fold vs split acak).

Tugas Besar Kecerdasan Buatan, Teknik Komputer, Telkom University.
Dosen: Dr. Budhi Irawan, S.Si., M.T.

**Anggota:** Deftrian Wicaksana, Yosafat

## Ringkasan

- **Masalah:** mengenali 10 jenis suara kota (klakson, sirine, bor, anjing menggonggong, dll.) dari klip audio.
- **Fitur (32 angka per klip):** MFCC 13 koefisien (rata-rata dan simpangan baku), zero crossing rate, RMS energy, spectral centroid.
- **Model:** Gaussian Naïve Bayes dan K-NN (Euclidean dan Manhattan).
- **Skenario:** 4 skenario (2 model x fitur MFCC saja / semua fitur) x 2 cara membagi data.
- **Inti temuan yang diuji:** akurasi pada split acak cenderung lebih tinggi daripada split per fold, karena potongan dari rekaman yang sama bisa muncul di data latih dan uji.

## Dataset

UrbanSound8K: 8.732 klip (maksimal 4 detik), 10 kelas, 10 fold bawaan. Lisensi CC BY-NC.
Dataset **tidak** disertakan di repositori ini karena berukuran sekitar 7 GB.

Cara memperoleh: unduh dari situs resmi UrbanSound8K, Kaggle, atau Hugging Face, lalu ekstrak sehingga strukturnya:

```
data/raw/UrbanSound8K/
    metadata/UrbanSound8K.csv
    audio/fold1/ ... audio/fold10/
```

Jika file besar sulit diunduh, pakai subset: `python src/extract_features.py --max-per-fold 100`.

Sitasi dataset:

> J. Salamon, C. Jacoby, and J. P. Bello, "A Dataset and Taxonomy for Urban Sound Research,"
> 22nd ACM International Conference on Multimedia (ACM-MM'14), Orlando, FL, USA, Nov. 2014.

## Cara menjalankan

Python 3.10 atau lebih baru. Di VS Code, buka folder ini, lalu di terminal:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Urutan perintah:

```bash
python src/explore_data.py        # 1. eksplorasi metadata (jumlah klip per kelas per fold)
python src/extract_features.py    # 2. ekstraksi fitur -> data/processed/features.csv (lama; bisa dilanjutkan jika terhenti)
python src/train_eval.py          # 3. latih, tuning, evaluasi 4 skenario x 2 split -> reports/
```

Uji cepat tanpa dataset asli (data sintetis, hasilnya TIDAK untuk laporan):

```bash
python tests/make_synthetic_urbansound.py
python src/extract_features.py --root data/synthetic/UrbanSound8K --out data/processed/features_synthetic.csv
python src/train_eval.py --features data/processed/features_synthetic.csv --out reports_synthetic
```

## Pembagian data

| Cara | Latih | Validasi | Uji |
| --- | --- | --- | --- |
| Per fold (utama) | fold 1-7 (~70%) | fold 10 (~10%) | fold 8-9 (~20%) |
| Acak (pembanding) | 70% | 10% | 20% (stratified) |

Standardisasi (z-score) dihitung hanya dari data latih. Parameter dipilih dari akurasi data validasi,
lalu model dinilai satu kali pada data uji.

## Keluaran (folder `reports/`)

- `hasil_skenario.csv`: akurasi, precision, recall, F1 (macro), MAE, MSE per skenario dan split
- `log_tuning.csv`: akurasi validasi untuk semua kandidat parameter
- `laporan_kelas_*.txt`: precision/recall/F1 per kelas
- `prediksi_*.csv`: prediksi tiap klip uji (untuk analisis kesalahan)
- `figures/`: confusion matrix, grafik k vs akurasi, perbandingan split fold vs acak

Catatan: MAE dan MSE dihitung pada ID kelas dan hanya pelengkap, karena kelas suara tidak berurutan.

## Struktur

```
src/config.py            pengaturan (parameter fitur, fold, kandidat parameter)
src/features.py          ekstraksi 32 fitur dari satu klip
src/explore_data.py      eksplorasi metadata
src/extract_features.py  ekstraksi seluruh klip -> CSV
src/splits.py            split per fold dan split acak
src/train_eval.py        Gaussian NB dan K-NN, tuning, evaluasi, grafik
tests/make_synthetic_urbansound.py   data sintetis untuk uji cepat
```

## Kontribusi anggota

_Isi saat laporan: pembagian tugas Deftrian dan Yosafat._

## Hasil

_Isi tabel dari `reports/hasil_skenario.csv` setelah eksperimen dengan dataset asli._
