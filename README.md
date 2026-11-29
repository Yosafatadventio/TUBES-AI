# Klasifikasi Suara Lingkungan Perkotaan Berbasis Fitur MFCC

**Perbandingan Gaussian Naïve Bayes dan K-NN dengan Evaluasi Bebas Kebocoran Data pada UrbanSound8K**

Tugas Besar Kecerdasan Buatan, Teknik Komputer, Telkom University.
Dosen: Dr. Budhi Irawan, S.Si., M.T.

**Anggota:** Deftrian Wicaksana, Yosafat Adventio

[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yosafatadventio/TUBES-AI/blob/main/notebooks/hasil_akhir.ipynb)

## Ringkasan

- **Masalah:** mengenali 10 jenis suara kota (klakson, sirine, bor, anjing menggonggong, dll.) dari klip audio.
- **Fitur (32 angka per klip):** MFCC 13 koefisien (rata-rata dan simpangan baku), zero crossing rate, RMS energy, spectral centroid.
- **Model:** Gaussian Naïve Bayes dan K-NN (jarak Euclidean dan Manhattan).
- **Skenario:** 4 skenario (2 model × fitur MFCC saja / semua fitur) × 2 cara membagi data.
- **Inti temuan:** akurasi K-NN pada split acak jauh lebih tinggi daripada split per fold, karena potongan dari rekaman yang sama bisa muncul di data latih dan data uji (kebocoran data).

## Hasil utama (data uji)

| Skenario | Model | Fitur | Split per fold: akurasi / F1 macro | Split acak: akurasi / F1 macro |
| --- | --- | --- | --- | --- |
| S1 | Gaussian NB | MFCC | 0,479 / 0,475 | 0,493 / 0,478 |
| S2 | Gaussian NB | semua | 0,504 / 0,496 | 0,500 / 0,493 |
| S3 | K-NN | MFCC | 0,537 / 0,545 | 0,910 / 0,905 |
| S4 | K-NN | semua | 0,544 / 0,550 | 0,912 / 0,907 |

Angka berasal dari satu pembagian tetap (data uji fold 8–9, 1.622 klip), sehingga tidak langsung sebanding
dengan penelitian yang memakai 10-fold cross-validation. Detail lengkap ada di `reports/hasil_skenario.csv`.

Hasil bisa dilihat dan dijalankan ulang di Colab lewat tombol di atas
(`notebooks/hasil_akhir.ipynb`).

## Dataset

UrbanSound8K: 8.732 klip (maksimal 4 detik), 10 kelas, 10 fold bawaan, lisensi
[CC BY-NC](https://creativecommons.org/licenses/by-nc/4.0/).
Sumber resmi: https://zenodo.org/record/1203745 (sekitar 6 GB).

Dataset audio **tidak** disertakan di repositori ini karena ukurannya. Yang disertakan adalah
`data/processed/features.csv` (8.732 baris × 32 fitur, sekitar 5,5 MB), hasil olahan dari dataset tersebut
untuk penggunaan non-komersial dan akademik dengan atribusi di bawah. Dengan file ini, langkah 3 di bawah
bisa dijalankan tanpa mengunduh dataset.

Untuk mengekstrak ulang fitur dari audio, unduh dataset lalu ekstrak sehingga strukturnya:

```
data/raw/UrbanSound8K/
    metadata/UrbanSound8K.csv
    audio/fold1/ ... audio/fold10/
```

Jika file besar sulit diunduh, pakai subset: `python src/extract_features.py --max-per-fold 100`.

Sitasi dataset:

> J. Salamon, C. Jacoby, and J. P. Bello, "A Dataset and Taxonomy for Urban Sound Research,"
> 22nd ACM International Conference on Multimedia (ACM-MM'14), Orlando, FL, USA, Nov. 2014.
> doi: 10.1145/2647868.2655045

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
python src/explore_data.py          # 1. eksplorasi metadata (jumlah klip per kelas per fold)
python src/extract_features.py      # 2. ekstraksi fitur -> data/processed/features.csv (lama; bisa dilanjutkan jika terhenti)
python src/train_eval.py            # 3. latih, tuning, evaluasi 4 skenario x 2 split -> reports/
python src/analisis_kesalahan.py    # 4. analisis pasangan kelas yang sering tertukar
```

Langkah 1 dan 2 hanya perlu dijalankan jika ingin mengekstrak ulang dari audio. Dengan `features.csv` yang sudah
ada di repositori, mulai dari langkah 3.

Uji cepat tanpa dataset asli (data sintetis, hasilnya TIDAK untuk laporan):

```bash
python tests/make_synthetic_urbansound.py
python src/extract_features.py --root data/synthetic/UrbanSound8K --out data/processed/features_synthetic.csv
python src/train_eval.py --features data/processed/features_synthetic.csv --out reports_synthetic
```

## Pembagian data

| Cara | Latih | Validasi | Uji |
| --- | --- | --- | --- |
| Per fold (utama) | fold 1–7 (~70%) | fold 10 (~10%) | fold 8–9 (~20%) |
| Acak (pembanding) | 70% | 10% | 20% (stratified) |

Standardisasi (z-score) dihitung hanya dari data latih. Parameter dipilih dari akurasi data validasi,
lalu model dinilai satu kali pada data uji.

## Keluaran (folder `reports/`)

- `hasil_skenario.csv`: akurasi, precision, recall, F1 (macro), MAE, MSE per skenario dan split
- `log_tuning.csv`: akurasi validasi untuk semua kandidat parameter
- `laporan_kelas_*.txt`: precision, recall, F1 per kelas
- `prediksi_*.csv`: prediksi tiap klip uji
- `analisis_kesalahan.csv` dan `.txt`: perbandingan fitur pada pasangan kelas yang sering tertukar
- `figures/`: confusion matrix, grafik k vs akurasi, perbandingan split fold vs acak, sebaran fitur pasangan kelas

Catatan: MAE dan MSE dihitung pada ID kelas dan hanya pelengkap, karena kelas suara tidak berurutan.

## Struktur

```
src/config.py                pengaturan (parameter fitur, fold, kandidat parameter)
src/features.py              ekstraksi 32 fitur dari satu klip
src/explore_data.py          eksplorasi metadata
src/extract_features.py      ekstraksi seluruh klip -> CSV
src/splits.py                split per fold dan split acak
src/train_eval.py            Gaussian NB dan K-NN, tuning, evaluasi, grafik
src/analisis_kesalahan.py    analisis pasangan kelas yang sering tertukar
notebooks/hasil_akhir.ipynb  notebook untuk melihat hasil akhir (Colab)
tests/make_synthetic_urbansound.py   data sintetis untuk uji cepat
```

## Kontribusi anggota

_Diisi bersama oleh Deftrian dan Yosafat sesuai pekerjaan masing-masing (sama dengan bagian kontribusi di laporan)._
