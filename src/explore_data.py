"""Eksplorasi metadata UrbanSound8K (belum perlu membaca audio).

Menghasilkan tabel jumlah klip per kelas per fold dan grafik distribusi kelas.

Contoh:
    python src/explore_data.py
    python src/explore_data.py --root D:/dataset/UrbanSound8K
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_RAW, REPORTS, FIGURES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_RAW, help="folder UrbanSound8K")
    args = ap.parse_args()

    meta_path = args.root / "metadata" / "UrbanSound8K.csv"
    if not meta_path.exists():
        raise SystemExit(f"Metadata tidak ditemukan: {meta_path}\n"
                         "Pastikan dataset sudah diekstrak ke data/raw/UrbanSound8K/ "
                         "atau pakai --root.")
    meta = pd.read_csv(meta_path)
    meta["durasi_detik"] = meta["end"] - meta["start"]

    print(f"Jumlah klip   : {len(meta)}")
    print(f"Jumlah kelas  : {meta['class'].nunique()}")
    print(f"Durasi (detik): min {meta['durasi_detik'].min():.2f}, "
          f"rata-rata {meta['durasi_detik'].mean():.2f}, maks {meta['durasi_detik'].max():.2f}")

    table = pd.crosstab(meta["class"], meta["fold"])
    table["total"] = table.sum(axis=1)
    print("\nJumlah klip per kelas per fold:")
    print(table.to_string())

    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS / "distribusi_kelas_per_fold.csv")

    counts = meta["class"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot.barh(ax=ax, color="#4c78a8")
    ax.set_xlabel("Jumlah klip")
    ax.set_title("Distribusi kelas UrbanSound8K")
    fig.tight_layout()
    fig.savefig(FIGURES / "distribusi_kelas.png", dpi=150)
    print(f"\nTersimpan: {REPORTS / 'distribusi_kelas_per_fold.csv'} dan {FIGURES / 'distribusi_kelas.png'}")


if __name__ == "__main__":
    main()
