import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

# Sesuaikan path jika dijalankan di Google Colab
BASE_DIR = "/content/drive/MyDrive/ML" if os.path.exists("/content/drive/MyDrive/ML") else "."
DATA_PATHS = [
    os.path.join(BASE_DIR, "data", "water_potability.csv"),
    os.path.join(BASE_DIR, "data", "water_quality.csv"),
    os.path.join(BASE_DIR, "data", "water_potability-updated.csv"),
]
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

FEATURE_COLS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COL = "Potability"

COLUMN_ALIASES = {
    "Organic Carbon": "Organic_carbon",
    "organic_carbon": "Organic_carbon",
    "ph_value": "ph",
    "potability": "Potability",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=COLUMN_ALIASES)
    return df


def add_domain_features(X):
    """Menambahkan fitur turunan domain SEBELUM imputasi (bebas data leakage)."""
    X_arr = np.array(X, dtype=float)
    # 1. Jumlah nilai kosong per baris (indikator kelengkapan data)
    missing_count = np.isnan(X_arr).sum(axis=1, keepdims=True)
    # 2. Jarak pH dari titik netral 7.0 (tetap NaN jika pH kosong agar ditangani imputer)
    ph_col = X_arr[:, 0:1]
    ph_dist = np.abs(ph_col - 7.0)
    return np.hstack([X_arr, missing_count, ph_dist])


def find_best_threshold(y_true, y_proba):
    """Mencari threshold probabilitas terbaik untuk memaksimalkan F1-Score kelas 1."""
    best_th = 0.50
    best_f1 = -1.0
    for th in np.arange(0.25, 0.66, 0.01):
        preds = (y_proba >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(round(th, 2))
    return best_th, round(float(best_f1), 4)


def load_dataset():
    frames = []
    loaded_files = []
    source_counts = {}

    for path in DATA_PATHS:
        if not os.path.exists(path):
            print(f"[WARN] File tidak ditemukan, dilewati: {path}")
            continue
        fname = os.path.basename(path)
        print(f"[INFO] Memuat dataset dari {path}")
        part = normalize_columns(pd.read_csv(path))
        source_counts[fname] = int(len(part))
        part["source_file"] = fname
        frames.append(part)
        loaded_files.append(fname)

    if not frames:
        raise FileNotFoundError("Tidak ada dataset valid yang berhasil dimuat.")

    raw_rows = sum(len(f) for f in frames)
    df = pd.concat(frames, ignore_index=True)

    for col in FEATURE_COLS + [TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET_COL])

    # Hapus duplikat berbasis pembulatan 4 desimal agar baris nyaris kembar tidak bocor antar split
    dedup_key = df[FEATURE_COLS + [TARGET_COL]].round(4)
    df = df.loc[~dedup_key.duplicated()].copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    print(f"[INFO] Dataset termuat: {loaded_files}")
    print(f"[INFO] Total baris mentah gabungan: {raw_rows}")
    print(f"[INFO] Total baris unik setelah deduplikasi (round 4): {len(df)}")
    print("\n=== RINGKASAN DATASET & MISSING VALUES ===")
    print(df[FEATURE_COLS + [TARGET_COL]].info())
    print("\nJumlah Nilai Kosong per Kolom:")
    print(df[FEATURE_COLS + [TARGET_COL]].isna().sum())

    df.attrs["loaded_files"] = loaded_files
    df.attrs["source_counts"] = source_counts
    df.attrs["raw_rows"] = raw_rows
    return df


def run_eda(df):
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(
        x=TARGET_COL,
        hue=TARGET_COL,
        data=df,
        palette=["#e74c3c", "#2ecc71"],
        legend=False,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["0: Tidak Memenuhi", "1: Memenuhi Kriteria"])
    plt.title("EDA 1: Distribusi Kelas Kondisi Kualitas Air")
    plt.xlabel("Status Kelas")
    plt.ylabel("Jumlah Sampel")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "eda_1_distribusi_target.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(9, 7))
    corr = df[FEATURE_COLS + [TARGET_COL]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("EDA 2: Matriks Korelasi Linear Antarvariabel")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "eda_2_korelasi_fitur.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(
        x=TARGET_COL,
        y="ph",
        hue=TARGET_COL,
        data=df,
        ax=axes[0],
        palette=["#e74c3c", "#2ecc71"],
        legend=False,
    )
    axes[0].set_title("Distribusi pH berdasarkan Kelas")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Tidak Memenuhi (0)", "Memenuhi (1)"])

    sns.boxplot(
        x=TARGET_COL,
        y="Turbidity",
        hue=TARGET_COL,
        data=df,
        ax=axes[1],
        palette=["#e74c3c", "#2ecc71"],
        legend=False,
    )
    axes[1].set_title("Distribusi Turbidity berdasarkan Kelas")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Tidak Memenuhi (0)", "Memenuhi (1)"])

    plt.suptitle("EDA 3: Sebaran Parameter Fisik-Kimia per Kelas")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "eda_3_boxplot_parameter.png"), dpi=150)
    plt.close()
    print(f"[INFO] 3 Visualisasi EDA berhasil disimpan di {OUTPUTS_DIR}")


def train_and_evaluate(df):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # Split data latih & uji SEBELUM preprocessing berparameter
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Baseline (Kelas Mayoritas)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
        "Random Forest (Revisi)": Pipeline([
            ("domain_feat", FunctionTransformer(add_domain_features)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=300,
                max_depth=14,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "Gradient Boosting (Revisi)": Pipeline([
            ("domain_feat", FunctionTransformer(add_domain_features)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=42,
            )),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    print("\n=== HASIL PERBANDINGAN MODEL (CV & DATA UJI) ===")
    for name, pipe in candidates.items():
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred_default = (y_prob >= 0.50).astype(int)

        results.append({
            "Model": name,
            "CV F1-Score": round(float(cv_f1), 4),
            "Test Accuracy": round(float(accuracy_score(y_test, y_pred_default)), 4),
            "Test F1-Score": round(float(f1_score(y_test, y_pred_default, zero_division=0)), 4),
            "Test ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    ml_only = results_df[results_df["Model"] != "Baseline (Kelas Mayoritas)"]
    best_model_name = ml_only.sort_values(by="Test ROC-AUC", ascending=False).iloc[0]["Model"]
    best_pipeline = candidates[best_model_name]

    # Kalibrasi threshold pada data latih via cross_val_predict (tanpa menyentuh data uji)
    oof_proba = cross_val_predict(best_pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    best_threshold, cv_f1_tuned = find_best_threshold(y_train, oof_proba)

    y_prob_test = best_pipeline.predict_proba(X_test)[:, 1]
    y_pred_tuned = (y_prob_test >= best_threshold).astype(int)

    print(f"\n=== MODEL TERPILIH: {best_model_name} ===")
    print(f"Threshold Optimal (dari CV data latih): {best_threshold:.2f} (CV F1: {cv_f1_tuned})")
    print(
        f"Test (th={best_threshold:.2f}) -> Precision(1): {precision_score(y_test, y_pred_tuned, zero_division=0):.4f} | "
        f"Recall(1): {recall_score(y_test, y_pred_tuned, zero_division=0):.4f} | "
        f"F1(1): {f1_score(y_test, y_pred_tuned, zero_division=0):.4f}"
    )
    print("\nClassification Report (Threshold Optimal):")
    print(classification_report(y_test, y_pred_tuned))

    cm = confusion_matrix(y_test, y_pred_tuned)
    print("Confusion Matrix (Threshold Optimal):")
    print(cm)

    wrong_mask = (y_pred_tuned != y_test.values)
    print(f"\n=== ANALISIS KESALAHAN ({wrong_mask.sum()} dari {len(y_test)} sampel uji salah) ===")
    if wrong_mask.sum() > 0:
        print("Rata-rata nilai fitur pada sampel yang salah diprediksi:")
        print(X_test.loc[wrong_mask, FEATURE_COLS].mean().round(2))

    # Ambil feature importances untuk 9 fitur asli
    all_importances = best_pipeline.named_steps["model"].feature_importances_
    importances = {
        col: float(all_importances[i])
        for i, col in enumerate(FEATURE_COLS)
    }

    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, "water_model.joblib"))
    metadata = {
        "best_model_name": best_model_name,
        "best_threshold": best_threshold,
        "loaded_datasets": df.attrs.get("loaded_files", []),
        "source_row_counts": df.attrs.get("source_counts", {}),
        "raw_rows_combined": int(df.attrs.get("raw_rows", len(df))),
        "unique_rows_after_dedup": int(len(df)),
        "feature_cols": FEATURE_COLS,
        "train_medians": X_train.median().to_dict(),
        "train_stds": X_train.std().replace(0, 1).to_dict(),
        "feature_importances": importances,
        "metrics_table": results,
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[SUKSES] Model dan metadata tersimpan di {MODELS_DIR}")


if __name__ == "__main__":
    dataset = load_dataset()
    run_eda(dataset)
    train_and_evaluate(dataset)