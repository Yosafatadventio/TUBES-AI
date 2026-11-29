"""Membuat dataset SINTETIS berstruktur sama dengan UrbanSound8K.

Hanya untuk menguji bahwa seluruh kode berjalan tanpa harus mengunduh 7 GB.
Hasil akurasinya TIDAK boleh dipakai di laporan.

    python tests/make_synthetic_urbansound.py --out data/synthetic/UrbanSound8K
    python src/explore_data.py --root data/synthetic/UrbanSound8K
    python src/extract_features.py --root data/synthetic/UrbanSound8K --out data/processed/features_synthetic.csv
    python src/train_eval.py --features data/processed/features_synthetic.csv --out reports_synthetic
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SR = 22050
CLASSES = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
           "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"]


def make_clip(class_id, rng, seconds=1.5):
    t = np.arange(int(SR * seconds)) / SR
    base = 150 + 280 * class_id                              # tiap kelas: nada dasar berbeda
    tone = np.sin(2 * np.pi * (base * (1 + 0.03 * rng.standard_normal())) * t)
    noise = rng.standard_normal(t.size) * (0.15 + 0.05 * (class_id % 4))
    mod = 1 + 0.5 * np.sin(2 * np.pi * (2 + class_id) * t)   # modulasi amplitudo berbeda
    y = 0.4 * tone * mod + noise
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic/UrbanSound8K"))
    ap.add_argument("--per-class-fold", type=int, default=4)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    (args.out / "metadata").mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in range(1, 11):
        (args.out / "audio" / f"fold{fold}").mkdir(parents=True, exist_ok=True)
        for cid, cname in enumerate(CLASSES):
            for i in range(args.per_class_fold):
                name = f"{100000 + cid * 100 + fold}-{cid}-0-{i}.wav"
                sf.write(args.out / "audio" / f"fold{fold}" / name, make_clip(cid, rng), SR)
                rows.append({"slice_file_name": name, "fsID": 100000 + cid * 100 + fold,
                             "start": 0.0, "end": 1.5, "salience": 1, "fold": fold,
                             "classID": cid, "class": cname})
    pd.DataFrame(rows).to_csv(args.out / "metadata" / "UrbanSound8K.csv", index=False)
    print(f"{len(rows)} klip sintetis dibuat di {args.out}")


if __name__ == "__main__":
    main()
