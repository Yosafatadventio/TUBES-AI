"""Latih dan evaluasi Gaussian Naive Bayes dan K-NN pada 4 skenario x 2 cara split.

Skenario:
    S1 = Gaussian NB + fitur MFCC saja      S3 = K-NN + fitur MFCC saja
    S2 = Gaussian NB + semua fitur          S4 = K-NN + semua fitur

Alur tiap kombinasi (skenario, cara split):
    1. Bagi data -> latih / validasi / uji
    2. Standardisasi (z-score) dihitung HANYA dari data latih
    3. Coba semua kandidat parameter -> pilih yang akurasi validasinya tertinggi
    4. Latih ulang model terbaik pada data latih -> nilai SEKALI pada data uji

Contoh:
    python src/train_eval.py
    python src/train_eval.py --features data/processed/features.csv
"""
import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from config import (FEATURES_CSV, REPORTS, FIGURES, CLASS_NAMES, GNB_VAR_SMOOTHING,
                    KNN_K, KNN_METRICS)
from splits import SPLITS

SCENARIOS = {
    "S1": ("Gaussian NB", "mfcc"),
    "S2": ("Gaussian NB", "semua"),
    "S3": ("K-NN", "mfcc"),
    "S4": ("K-NN", "semua"),
}


def pick_columns(df, feature_set):
    meta = {"slice_file_name", "fold", "classID", "class"}
    cols = [c for c in df.columns if c not in meta]
    if feature_set == "mfcc":
        cols = [c for c in cols if c.startswith("mfcc")]
    return cols


def candidates(model_name):
    """Daftar (parameter, objek model) yang akan dicoba."""
    if model_name == "Gaussian NB":
        return [({"var_smoothing": v}, GaussianNB(var_smoothing=v)) for v in GNB_VAR_SMOOTHING]
    return [({"k": k, "jarak": m}, KNeighborsClassifier(n_neighbors=k, metric=m))
            for k, m in itertools.product(KNN_K, KNN_METRICS)]


def evaluate(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "akurasi": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        # Catatan: kelas suara tidak berurutan, jadi MAE/MSE pada ID kelas
        # hanya pelengkap dan tidak dipakai untuk menarik kesimpulan.
        "mae_id_kelas": mean_absolute_error(y_true, y_pred),
        "mse_id_kelas": mean_squared_error(y_true, y_pred),
    }


def run_one(df, scenario, split_name, out_dir):
    model_name, feature_set = SCENARIOS[scenario]
    cols = pick_columns(df, feature_set)
    train, val, test = SPLITS[split_name](df)

    # Standardisasi: fit hanya pada data latih
    scaler = StandardScaler().fit(train[cols])
    X_tr, X_va, X_te = (scaler.transform(d[cols]) for d in (train, val, test))
    y_tr, y_va, y_te = train["classID"].values, val["classID"].values, test["classID"].values

    # Pilih parameter berdasarkan akurasi validasi
    tuning = []
    for params, model in candidates(model_name):
        model.fit(X_tr, y_tr)
        tuning.append({"skenario": scenario, "split": split_name, **params,
                       "akurasi_validasi": accuracy_score(y_va, model.predict(X_va))})
    tuning_df = pd.DataFrame(tuning)
    best_row = tuning_df.loc[tuning_df["akurasi_validasi"].idxmax()]
    best_params, best_model = next((p, m) for p, m in candidates(model_name)
                                   if all(best_row[k] == v for k, v in p.items()))

    # Latih ulang pada data latih, nilai sekali pada data uji
    best_model.fit(X_tr, y_tr)
    y_pred = best_model.predict(X_te)
    metrics = evaluate(y_te, y_pred)

    # Simpan confusion matrix, laporan per kelas, dan prediksi
    labels = sorted(CLASS_NAMES)
    names = [CLASS_NAMES[i] for i in labels]
    cm = confusion_matrix(y_te, y_pred, labels=labels)
    tag = f"{scenario}_{split_name}"
    _plot_confusion(cm, names, f"{scenario} ({model_name}, {feature_set}) - split {split_name}",
                    out_dir / "figures" / f"cm_{tag}.png")
    report = classification_report(y_te, y_pred, labels=labels, target_names=names,
                                   zero_division=0)
    (out_dir / f"laporan_kelas_{tag}.txt").write_text(report, encoding="utf-8")
    test.assign(prediksi=y_pred).to_csv(out_dir / f"prediksi_{tag}.csv", index=False)

    result = {"skenario": scenario, "model": model_name, "fitur": feature_set,
              "split": split_name, "jumlah_fitur": len(cols),
              "n_latih": len(train), "n_validasi": len(val), "n_uji": len(test),
              "parameter_terpilih": str(best_params), **metrics}
    return result, tuning_df, cm


def _plot_confusion(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(title, fontsize=10)
    thresh = cm.max() / 2 if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_knn_curves(tuning_all, path):
    """Akurasi validasi K-NN terhadap k, per jarak, untuk tiap skenario dan split."""
    knn = tuning_all[tuning_all["skenario"].isin(["S3", "S4"])]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=True)
    for ax, (scen, split) in zip(axes.ravel(), itertools.product(["S3", "S4"], ["fold", "acak"])):
        sub = knn[(knn["skenario"] == scen) & (knn["split"] == split)]
        for jarak, g in sub.groupby("jarak"):
            ax.plot(g["k"], g["akurasi_validasi"], marker="o", label=jarak)
        ax.set_title(f"{scen} - split {split}", fontsize=10)
        ax.set_xlabel("k")
        ax.set_ylabel("Akurasi validasi")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fold_vs_random(summary, path):
    pivot = summary.pivot(index="skenario", columns="split", values="akurasi")
    fig, ax = plt.subplots(figsize=(6, 4))
    pivot[["fold", "acak"]].plot.bar(ax=ax, rot=0, color=["#4c78a8", "#e45756"])
    ax.set_ylabel("Akurasi uji")
    ax.set_title("Split per fold vs split acak")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=FEATURES_CSV)
    ap.add_argument("--out", type=Path, default=REPORTS)
    args = ap.parse_args()

    if not args.features.exists():
        raise SystemExit(f"{args.features} belum ada. Jalankan src/extract_features.py dulu.")
    df = pd.read_csv(args.features)
    if df.isna().any().any():
        n = int(df.isna().any(axis=1).sum())
        print(f"Peringatan: {n} baris punya nilai kosong dan dibuang.")
        df = df.dropna()

    args.out.mkdir(exist_ok=True)
    (args.out / "figures").mkdir(exist_ok=True)
    results, tunings = [], []
    for scenario, split_name in itertools.product(SCENARIOS, SPLITS):
        res, tune, _ = run_one(df, scenario, split_name, args.out)
        results.append(res)
        tunings.append(tune)
        print(f"{scenario} | split {split_name:5s} | {res['model']:11s} | {res['fitur']:5s} | "
              f"akurasi {res['akurasi']:.3f} | F1 macro {res['f1_macro']:.3f} | "
              f"{res['parameter_terpilih']}")

    summary = pd.DataFrame(results)
    tuning_all = pd.concat(tunings, ignore_index=True)
    summary.to_csv(args.out / "hasil_skenario.csv", index=False)
    tuning_all.to_csv(args.out / "log_tuning.csv", index=False)
    plot_knn_curves(tuning_all, args.out / "figures" / "knn_k_vs_akurasi.png")
    plot_fold_vs_random(summary, args.out / "figures" / "fold_vs_acak.png")

    gap = (summary.pivot(index="skenario", columns="split", values="akurasi")
           .assign(selisih=lambda d: d["acak"] - d["fold"]))
    print("\nSelisih akurasi (acak - fold):")
    print(gap.round(3).to_string())
    print(f"\nHasil tersimpan di {args.out}")


if __name__ == "__main__":
    main()
