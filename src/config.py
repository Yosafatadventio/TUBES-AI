"""Pengaturan terpusat proyek.

Semua angka penting (parameter fitur, pembagian fold, kandidat parameter model)
ada di sini supaya mudah dijelaskan di laporan dan dicari saat presentasi.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "UrbanSound8K"      # folder hasil ekstrak dataset
DATA_PROCESSED = ROOT / "data" / "processed"
FEATURES_CSV = DATA_PROCESSED / "features.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# --- Parameter ekstraksi fitur audio ---
SAMPLE_RATE = 22050      # semua klip diubah ke 22.050 Hz, mono
CLIP_SECONDS = 4         # klip UrbanSound8K berdurasi maksimal 4 detik
N_MFCC = 13              # jumlah koefisien MFCC yang dipakai
MIN_SAMPLES = 2048       # klip yang lebih pendek dari n_fft di-pad dengan nol

# --- Pembagian data ---
RANDOM_STATE = 42
# Pembagian per fold bawaan dataset (ikuti saran pembuat dataset):
TRAIN_FOLDS = [1, 2, 3, 4, 5, 6, 7]   # ~70% latih
TEST_FOLDS = [8, 9]                   # ~20% uji
VAL_FOLDS = [10]                      # ~10% validasi (dipakai untuk memilih parameter)
# Pembagian acak (pembanding untuk menunjukkan kebocoran data):
RANDOM_TEST_SIZE = 0.20
RANDOM_VAL_SIZE = 0.10                # dari total data

# --- Kandidat parameter ---
GNB_VAR_SMOOTHING = [1e-9, 1e-8, 1e-7]
KNN_K = [3, 5, 7, 9, 11, 15, 21]
KNN_METRICS = ["euclidean", "manhattan"]

CLASS_NAMES = {
    0: "air_conditioner",
    1: "car_horn",
    2: "children_playing",
    3: "dog_bark",
    4: "drilling",
    5: "engine_idling",
    6: "gun_shot",
    7: "jackhammer",
    8: "siren",
    9: "street_music",
}
