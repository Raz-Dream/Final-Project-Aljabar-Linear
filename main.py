"""Entry point utama untuk menjalankan seluruh pipeline analisis & prediksi smartphone."""

import argparse

from src.config import DATA_PATH, OUTPUT_DIR, setup_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline analisis dan prediksi harga smartphone."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Tampilkan grafik dalam jendela GUI selain menyimpannya ke folder outputs/.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Lewati pembuatan visualisasi EDA agar proses lebih cepat.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Setup wajib dijalankan sebelum mengimpor modul yang memakai matplotlib.pyplot
    setup_environment(show_plots=args.show)

    from src.data_loader import clean_missing_values, load_dataset, show_overview
    from src.eda import plot_correlation_heatmap, plot_eda_visualizations
    from src.model import train_and_evaluate

    print("Imports and initial setup complete.")

    # 1. Muat dataset & tampilkan ringkasan
    df = load_dataset(DATA_PATH)
    show_overview(df)

    # 2. Bersihkan missing values
    df = clean_missing_values(df)

    # 3. Visualisasi EDA (opsional)
    if not args.skip_eda:
        plot_correlation_heatmap(df, OUTPUT_DIR, show_plots=args.show)
        plot_eda_visualizations(df, OUTPUT_DIR, show_plots=args.show)

    # 4. Pelatihan model & evaluasi
    train_and_evaluate(df, OUTPUT_DIR, show_plots=args.show)

    print("\nSelesai! Semua grafik tersimpan di:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
