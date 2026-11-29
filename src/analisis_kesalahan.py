"""Analisis kesalahan: kenapa pasangan kelas tertentu sering tertukar?

Langkah:
    1. Ambil prediksi data uji (split per fold) dari train_eval.py untuk model terbaik
       tiap algoritma (S1 = Gaussian NB, S3 = K-NN, keduanya fitur MFCC).
    2. Cari pasangan kelas yang paling sering tertukar (dihitung dua arah: A->B + B->A).
    3. Untuk tiap pasangan, bandingkan rata-rata fitur antar kedua kelas.
       Ukuran bedanya: d = |rata-rata A - rata-rata B| / simpangan baku gabungan.
       d kecil (< 0,5) berarti sebaran fitur kedua kelas banyak yang tumpang tindih,
       sehingga model sulit membedakannya.

Contoh:
    python src/analisis_kesalahan.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FEATURES_CSV, REPORTS, FIGURES, CLASS_NAMES

TAGS = {"Gaussian NB": "S1_fold", "K-NN": "S3_fold"}
# Fitur yang mudah dijelaskan secara fisik
FITUR = {
    "centroid_mean": "spectral centroid rata-rata (Hz): seberapa 'tinggi' warna suara",
    "zcr_mean": "ZCR rata-rata: seberapa sering sinyal melewati nol (kasar/berdesis)",
    "rms_mean": "RMS rata-rata: kekerasan suara",
    "rms_std": "RMS simpangan baku: seberapa berubah-ubah kekerasannya (denyut)",
    "centroid_std": "centroid simpangan baku: seberapa berubah warna suaranya",
    "mfcc1_mean": "MFCC-1 rata-rata: energi keseluruhan pada skala mel",
}


def pasangan_teratas(n):
    """Pasangan kelas tak berarah dengan jumlah salah tukar terbanyak, per model."""
    hasil = {}
    for model, tag in TAGS.items():
        p = pd.read_csv(REPORTS / f"prediksi_{tag}.csv")
        salah = p[p["classID"] != p["prediksi"]]
        cnt = {}
        for a, b in zip(salah["classID"], salah["prediksi"]):
            key = tuple(sorted((int(a), int(b))))
            cnt[key] = cnt.get(key, 0) + 1
        hasil[model] = sorted(cnt.items(), key=lambda kv: -kv[1])[:n]
    return hasil


def cohen_d(x, y):
    sp = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return abs(x.mean() - y.mean()) / sp if sp > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=FEATURES_CSV)
    ap.add_argument("--top", type=int, default=5, help="jumlah pasangan teratas per model")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    top = pasangan_teratas(args.top)

    # Gabungkan pasangan dari kedua model, simpan model mana yang memunculkannya
    daftar = {}
    for model, items in top.items():
        for pair, n in items:
            daftar.setdefault(pair, {})[model] = n

    baris, teks = [], []
    teks.append("ANALISIS KESALAHAN (data uji split per fold)\n")
    for model, items in top.items():
        teks.append(f"Pasangan kelas paling sering tertukar, {model}:")
        for (a, b), n in items:
            teks.append(f"  {CLASS_NAMES[a]} <-> {CLASS_NAMES[b]}: {n} kesalahan")
        teks.append("")

    teks.append("Perbandingan fitur per pasangan (seluruh 8.732 klip).")
    teks.append("d = selisih rata-rata / simpangan baku gabungan; d < 0,5 = banyak tumpang tindih.\n")
    for (a, b), sumber in daftar.items():
        da, db = df[df["classID"] == a], df[df["classID"] == b]
        teks.append(f"{CLASS_NAMES[a]} vs {CLASS_NAMES[b]}  (muncul di: {', '.join(sumber)})")
        for f, ket in FITUR.items():
            d = cohen_d(da[f], db[f])
            baris.append({"kelas_a": CLASS_NAMES[a], "kelas_b": CLASS_NAMES[b], "fitur": f,
                          "rata2_a": da[f].mean(), "rata2_b": db[f].mean(), "d": d})
            teks.append(f"  {f:14s} {da[f].mean():9.3f} vs {db[f].mean():9.3f}   d = {d:.2f}")
        teks.append("")

    tabel = pd.DataFrame(baris)
    tabel.to_csv(REPORTS / "analisis_kesalahan.csv", index=False)
    (REPORTS / "analisis_kesalahan.txt").write_text("\n".join(teks), encoding="utf-8")
    print("\n".join(teks))

    # Gambar: boxplot 4 fitur untuk tiap pasangan
    pairs = list(daftar)
    fitur_plot = ["centroid_mean", "zcr_mean", "rms_mean", "rms_std"]
    fig, axes = plt.subplots(len(pairs), len(fitur_plot), figsize=(11, 2.3 * len(pairs)))
    for i, (a, b) in enumerate(pairs):
        for j, f in enumerate(fitur_plot):
            ax = axes[i, j]
            ax.boxplot([df.loc[df["classID"] == a, f], df.loc[df["classID"] == b, f]],
                       showfliers=False)
            ax.set_xticks([1, 2], [CLASS_NAMES[a], CLASS_NAMES[b]], fontsize=6, rotation=15)
            ax.tick_params(axis="y", labelsize=7)
            if i == 0:
                ax.set_title(f, fontsize=9)
    fig.suptitle("Sebaran fitur pada pasangan kelas yang sering tertukar", fontsize=11)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "analisis_kesalahan.png", dpi=150)
    plt.close(fig)
    print(f"Tersimpan: {REPORTS/'analisis_kesalahan.csv'}, .txt, dan figures/analisis_kesalahan.png")


if __name__ == "__main__":
    main()
