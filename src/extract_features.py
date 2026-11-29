"""Ekstraksi fitur seluruh klip -> data/processed/features.csv

Contoh:
    python src/extract_features.py                       # seluruh dataset
    python src/extract_features.py --max-per-fold 100    # subset (rencana B): 100 klip per fold
    python src/extract_features.py --root D:/dataset/UrbanSound8K

Proses bisa lama. Hasil disimpan berkala, dan kalau dihentikan lalu dijalankan
lagi, klip yang sudah selesai dilewati (resume otomatis).
"""
import argparse
from pathlib import Path

import pandas as pd

from config import DATA_RAW, FEATURES_CSV, RANDOM_STATE
from features import extract_features, feature_names

META_COLS = ["slice_file_name", "fold", "classID", "class"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_RAW, help="folder UrbanSound8K")
    ap.add_argument("--out", type=Path, default=FEATURES_CSV, help="file CSV keluaran")
    ap.add_argument("--max-per-fold", type=int, default=None,
                    help="ambil paling banyak N klip acak per fold (untuk subset)")
    args = ap.parse_args()

    meta_path = args.root / "metadata" / "UrbanSound8K.csv"
    if not meta_path.exists():
        raise SystemExit(f"Metadata tidak ditemukan: {meta_path}")
    meta = pd.read_csv(meta_path)

    if args.max_per_fold:
        meta = pd.concat([g.sample(min(len(g), args.max_per_fold), random_state=RANDOM_STATE)
                          for _, g in meta.groupby("fold")])
        print(f"Mode subset: {len(meta)} klip ({args.max_per_fold} per fold)")

    # Resume: lewati klip yang sudah ada di CSV keluaran
    done = pd.DataFrame()
    if args.out.exists():
        done = pd.read_csv(args.out)
        meta = meta[~meta["slice_file_name"].isin(done["slice_file_name"])]
        print(f"Resume: {len(done)} klip sudah selesai, sisa {len(meta)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows, failed = [], []
    total = len(meta)
    for n, (_, r) in enumerate(meta.iterrows(), start=1):
        path = args.root / "audio" / f"fold{r['fold']}" / r["slice_file_name"]
        try:
            feats = extract_features(path)
        except Exception as e:                       # file rusak / tidak terbaca
            failed.append((r["slice_file_name"], str(e)))
            continue
        rows.append({**{c: r[c] for c in META_COLS}, **feats})
        if n % 200 == 0 or n == total:
            print(f"  {n}/{total} klip diproses")
            _save(done, rows, args.out)

    _save(done, rows, args.out)
    final = pd.read_csv(args.out)
    print(f"\nSelesai. {len(final)} klip tersimpan di {args.out}")
    if failed:
        print(f"{len(failed)} klip gagal dibaca:")
        for name, err in failed[:10]:
            print(f"  - {name}: {err}")


def _save(done, rows, out):
    cols = META_COLS + feature_names()
    new = pd.DataFrame(rows, columns=cols)
    pd.concat([done, new], ignore_index=True).to_csv(out, index=False)


if __name__ == "__main__":
    main()
