"""Dua cara membagi data latih / validasi / uji.

1. split_by_fold  : memakai fold bawaan UrbanSound8K (aman dari kebocoran data,
                     karena potongan dari rekaman yang sama selalu satu fold).
2. split_random   : mengacak seluruh klip (pembanding). Potongan dari rekaman
                     yang sama bisa jatuh ke latih dan uji sekaligus, sehingga
                     akurasi cenderung terlihat lebih tinggi dari yang sebenarnya.
"""
from sklearn.model_selection import train_test_split

from config import (TRAIN_FOLDS, TEST_FOLDS, VAL_FOLDS, RANDOM_STATE,
                    RANDOM_TEST_SIZE, RANDOM_VAL_SIZE)


def split_by_fold(df):
    train = df[df["fold"].isin(TRAIN_FOLDS)]
    val = df[df["fold"].isin(VAL_FOLDS)]
    test = df[df["fold"].isin(TEST_FOLDS)]
    return train, val, test


def split_random(df):
    train_val, test = train_test_split(
        df, test_size=RANDOM_TEST_SIZE, stratify=df["classID"], random_state=RANDOM_STATE)
    # val diambil dari sisa data supaya totalnya RANDOM_VAL_SIZE dari seluruh data
    val_share = RANDOM_VAL_SIZE / (1 - RANDOM_TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_share, stratify=train_val["classID"], random_state=RANDOM_STATE)
    return train, val, test


SPLITS = {"fold": split_by_fold, "acak": split_random}
