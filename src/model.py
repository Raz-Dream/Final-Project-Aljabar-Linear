"""Modul pelatihan model regresi dan evaluasi feature importance."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DEFAULT_FEATURES = [
    "screen_size",
    "battery_capacity",
    "ram",
    "storage",
    "camera_mp",
    "front_camera_mp",
    "refresh_rate",
    "weight",
    "thickness",
    "fast_charging",
    "bluetooth_version",
]


def train_and_evaluate(
    df: pd.DataFrame,
    output_dir: Path,
    target_col: str = "price",
    show_plots: bool = False,
) -> dict[str, float]:
    """Latih RandomForestRegressor, evaluasi MSE & R2, dan simpan grafik permutation importance."""
    print("\n" + "=" * 60)
    print("PREDIKSI HARGA SMARTPHONE (RANDOM FOREST REGRESSOR)")
    print("=" * 60)

    existing_features = [feat for feat in DEFAULT_FEATURES if feat in df.columns]
    if not existing_features:
        raise ValueError("Tidak ada fitur yang cocok di dalam dataset.")
    if target_col not in df.columns:
        raise ValueError(f"Kolom target '{target_col}' tidak ditemukan di dalam dataset.")

    print(f"Fitur yang digunakan ({len(existing_features)}): {existing_features}")

    X = df[existing_features]
    y = df[target_col]

    # Bagi data menjadi training set (80%) dan test set (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Latih model Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # Prediksi dan evaluasi
    y_pred = rf.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R2 Score: {r2:.2f}")

    # Hitung permutation importance
    perm_importance = permutation_importance(
        rf, X_test, y_test, n_repeats=10, random_state=42
    )
    feature_importances = pd.Series(
        perm_importance.importances_mean, index=existing_features
    ).sort_values(ascending=True)

    plt.figure(figsize=(10, 6))
    plt.barh(feature_importances.index, feature_importances.values, color="skyblue")
    plt.xlabel("Permutation Importance")
    plt.title("Feature Importance for Smartphone Price Prediction")
    plt.tight_layout()

    output_path = output_dir / "feature_importance.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Grafik disimpan: {output_path}")
    if show_plots:
        plt.show()
    plt.close()

    return {"mse": float(mse), "r2": float(r2)}
