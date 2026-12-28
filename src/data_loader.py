"""Fungsi untuk memuat, menampilkan ringkasan, dan membersihkan dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Muat dataset CSV smartphone dan tampilkan beberapa baris pertama."""
    if not data_path.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {data_path}")

    df = pd.read_csv(data_path, encoding="utf-8", delimiter=",")
    print(f"Data loaded successfully from: {data_path}")
    print("\nPreview 5 baris pertama:")
    print(df.head().to_string())
    return df


def show_overview(df: pd.DataFrame) -> None:
    """Tampilkan ukuran dataset, tipe data setiap kolom, dan statistik deskriptif."""
    print("\n" + "=" * 60)
    print("RINGKASAN DATASET")
    print("=" * 60)
    print("Dataset shape:", df.shape)
    print("\nColumns and data types:")
    print(df.dtypes)
    print("\nStatistik deskriptif (kolom numerik):")
    print(df.describe().to_string())


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Periksa dan tangani missing values (median untuk numerik, modus untuk kategorikal)."""
    print("\n" + "=" * 60)
    print("PEMERIKSAAN & PEMBERSIHAN MISSING VALUES")
    print("=" * 60)

    df_clean = df.copy()
    missing_values = df_clean.isnull().sum()
    print("Missing values sebelum cleaning:")
    print(missing_values)

    # Kolom numerik -> isi dengan median
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_clean[col].isnull().any():
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"Filled missing values in '{col}' with median: {median_val}")

    # Kolom kategorikal -> isi dengan modus
    categorical_cols = df_clean.select_dtypes(include=["object", "string", "category"]).columns
    for col in categorical_cols:
        if df_clean[col].isnull().any():
            mode_series = df_clean[col].mode()
            if not mode_series.empty:
                mode_val = mode_series.iloc[0]
                df_clean[col] = df_clean[col].fillna(mode_val)
                print(f"Filled missing values in '{col}' with mode: {mode_val}")

    print("\nMissing values setelah cleaning:")
    print(df_clean.isnull().sum())
    return df_clean
