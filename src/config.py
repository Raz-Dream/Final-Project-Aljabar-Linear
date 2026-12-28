"""Konfigurasi path dan setup awal proyek."""

from pathlib import Path
import warnings

import matplotlib
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "smartphones.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def setup_environment(show_plots: bool = False) -> None:
    """Konfigurasi warning, backend matplotlib, gaya plot seaborn, dan folder output."""
    warnings.filterwarnings("ignore")

    if not show_plots:
        # Backend Agg agar grafik langsung disimpan ke file tanpa membuka jendela GUI
        matplotlib.use("Agg", force=True)

    sns.set_theme(style="whitegrid")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
