"""Fungsi Exploratory Data Analysis (EDA) dan pembuatan visualisasi."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _finalize_plot(output_path: Path, show_plots: bool) -> None:
    """Simpan grafik ke file PNG dan opsional tampilkan di jendela GUI."""
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Grafik disimpan: {output_path}")
    if show_plots:
        plt.show()
    plt.close()


def plot_correlation_heatmap(
    df: pd.DataFrame, output_dir: Path, show_plots: bool = False
) -> None:
    """Buat correlation heatmap untuk fitur-fitur numerik."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 4:
        print("Not enough numeric columns for a correlation heatmap.")
        return

    plt.figure(figsize=(10, 8))
    corr_matrix = numeric_df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Numeric Features")
    _finalize_plot(output_dir / "correlation_heatmap.png", show_plots)


def plot_eda_visualizations(
    df: pd.DataFrame, output_dir: Path, show_plots: bool = False
) -> None:
    """Buat visualisasi EDA: distribusi harga, jumlah per brand, dan pairplot."""
    print("\n" + "=" * 60)
    print("VISUALISASI EDA")
    print("=" * 60)

    # 1. Distribusi harga smartphone
    plt.figure(figsize=(12, 6))
    sns.histplot(df["price"], kde=True, bins=30)
    plt.title("Distribution of Smartphone Prices")
    plt.xlabel("Price")
    plt.ylabel("Count")
    _finalize_plot(output_dir / "price_distribution.png", show_plots)

    # 2. Jumlah smartphone berdasarkan brand
    plt.figure(figsize=(14, 7))
    sns.countplot(
        data=df,
        x="brand_name",
        order=df["brand_name"].value_counts().index,
    )
    plt.title("Count of Smartphones by Brand")
    plt.xlabel("Brand Name")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    _finalize_plot(output_dir / "brand_count.png", show_plots)

    # 3. Pairplot untuk beberapa fitur numerik utama
    sample_numeric_cols = [
        col
        for col in ["price", "screen_size", "battery_capacity", "ram", "storage"]
        if col in df.columns
    ]
    if len(sample_numeric_cols) >= 2:
        pair_grid = sns.pairplot(df[sample_numeric_cols].dropna())
        pair_grid.fig.suptitle("Pairplot of Selected Numeric Features", y=1.02)
        output_path = output_dir / "pairplot_numeric.png"
        pair_grid.savefig(output_path, dpi=120, bbox_inches="tight")
        print(f"Grafik disimpan: {output_path}")
        if show_plots:
            plt.show()
        plt.close(pair_grid.fig)
