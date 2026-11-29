"""Ekstraksi fitur dari satu klip audio.

Setiap klip diringkas menjadi 32 angka:
  - MFCC 13 koefisien x (rata-rata, simpangan baku)  = 26 fitur
  - Zero Crossing Rate (rata-rata, simpangan baku)    =  2 fitur
  - RMS energy (rata-rata, simpangan baku)            =  2 fitur
  - Spectral centroid (rata-rata, simpangan baku)     =  2 fitur
"""
import numpy as np
import librosa

from config import SAMPLE_RATE, CLIP_SECONDS, N_MFCC, MIN_SAMPLES


def feature_names():
    """Nama kolom fitur, urut sama dengan hasil extract_features()."""
    names = []
    for i in range(1, N_MFCC + 1):
        names += [f"mfcc{i}_mean", f"mfcc{i}_std"]
    names += ["zcr_mean", "zcr_std", "rms_mean", "rms_std", "centroid_mean", "centroid_std"]
    return names


def extract_features(path):
    """Baca satu file audio lalu kembalikan dict {nama_fitur: nilai}."""
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=CLIP_SECONDS)
    if y.size == 0:
        raise ValueError("klip kosong")
    if y.size < MIN_SAMPLES:                      # klip sangat pendek: tambah nol di akhir
        y = np.pad(y, (0, MIN_SAMPLES - y.size))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)          # (13, frame)
    zcr = librosa.feature.zero_crossing_rate(y)                     # (1, frame)
    rms = librosa.feature.rms(y=y)                                  # (1, frame)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)        # (1, frame)

    feats = {}
    for i in range(N_MFCC):
        feats[f"mfcc{i + 1}_mean"] = float(mfcc[i].mean())
        feats[f"mfcc{i + 1}_std"] = float(mfcc[i].std())
    feats["zcr_mean"], feats["zcr_std"] = float(zcr.mean()), float(zcr.std())
    feats["rms_mean"], feats["rms_std"] = float(rms.mean()), float(rms.std())
    feats["centroid_mean"], feats["centroid_std"] = float(centroid.mean()), float(centroid.std())
    return feats
