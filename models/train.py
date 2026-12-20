import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

# Direktori utama proyek di Google Drive
BASE_DIR = "/content/drive/MyDrive/ML"
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(DATA_DIR, exist_ok=True)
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


def load_or_generate_dataset():
    csv_path = os.path.join(DATA_DIR, "water_potability.csv")
    if os.path.exists(csv_path):
        print(f"[INFO] Memuat dataset dari {csv_path}")
        return pd.read_csv(csv_path)

    print(f"[PERINGATAN] File {csv_path} belum ditemukan. Membuat data simulasi...")
    rng = np.random.default_rng(42)
    n = 1000
    df = pd.DataFrame({
        "ph": rng.normal(7.08, 1.5, n),
        "Hardness": rng.normal(196, 32, n),
        "Solids": rng.normal(22000, 8500, n),
        "Chloramines": rng.normal(7.1, 1.5, n),
        "Sulfate": rng.normal(333, 41, n),
        "Conductivity": rng.normal(426, 80, n),
        "Organic_carbon": rng.normal(14.3, 3.3, n),
        "Trihalomethanes": rng.normal(66.4, 16, n),
        "Turbidity": rng.normal(3.96, 0.78, n),
    })
    score = (
        ((df["ph"] >= 6.5) & (df["ph"] <= 8.5)).astype(float) * 1.2
        + (df["Turbidity"] < 4.5).astype(float) * 0.8
        + (df["Solids"] < 25000).astype(float) * 0.7
        - (np.abs(df["Chloramines"] - 7.0) > 2.5).astype(float) * 0.9
        + rng.normal(0, 0.6, n)
    )
    df[TARGET_COL] = (score > 1.5).astype(int)
    for col in ["ph", "Sulfate", "Trihalomethanes"]:
        mask = rng.random(n) < 0.1
        df.loc[mask, col] = np.nan
    return df


def run_eda(df):
    print("\n=== RINGKASAN DATASET & MISSING VALUES ===")
    print(df.info())
    print("\nJumlah Nilai Kosong per Kolom:\n", df.isnull().sum())

    # 1. Distribusi Kelas Target (bebas warning Seaborn v0.14+)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(
        x=TARGET_COL,
        hue=TARGET_COL,
        data=df,
        palette=["#e74c3c", "#2ecc71"],
        legend=False,
        ax=ax,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["0: Tidak Memenuhi", "1: Memenuhi Kriteria"])
    ax.set_title("EDA 1: Distribusi Kelas Kondisi Kualitas Air")
    ax.set_xlabel("Status Kelas")
    ax.set_ylabel("Jumlah Sampel")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "eda_1_distribusi_target.png"), dpi=150)
    plt.close(fig)

    # 2. Matriks Korelasi Linear
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df[FEATURE_COLS + [TARGET_COL]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("EDA 2: Matriks Korelasi Linear Antarvariabel")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "eda_2_korelasi_fitur.png"), dpi=150)
    plt.close(fig)

    # 3. Boxplot Parameter Kunci per Kelas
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

    fig.suptitle("EDA 3: Sebaran Parameter Fisik-Kimia per Kelas")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "eda_3_boxplot_parameter.png"), dpi=150)
    plt.close(fig)
    print(f"[INFO] 3 Visualisasi EDA berhasil disimpan di {OUTPUTS_DIR}")


def train_and_evaluate(df):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # Split data latih & uji sebelum preprocessing berparameter
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Baseline (Kelas Mayoritas)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GradientBoostingClassifier(
                n_estimators=150,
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
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        results.append({
            "Model": name,
            "CV F1-Score": round(cv_f1, 4),
            "Test Accuracy": round(acc, 4),
            "Test F1-Score": round(f1, 4),
            "Test ROC-AUC": round(auc, 4),
        })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    ml_only = results_df[results_df["Model"] != "Baseline (Kelas Mayoritas)"]
    best_model_name = ml_only.sort_values(by="Test F1-Score", ascending=False).iloc[0]["Model"]
    best_pipeline = candidates[best_model_name]

    print(f"\n=== MODEL TERPILIH: {best_model_name} ===")
    y_pred_best = best_pipeline.predict(X_test)
    print("\nClassification Report:\n", classification_report(y_test, y_pred_best))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_best))

    # Analisis Kesalahan
    error_df = X_test.copy()
    error_df["Aktual"] = y_test.values
    error_df["Prediksi"] = y_pred_best
    salah = error_df[error_df["Aktual"] != error_df["Prediksi"]]
    print(f"\n=== ANALISIS KESALAHAN ({len(salah)} dari {len(X_test)} sampel uji salah) ===")
    if not salah.empty:
        print("Rata-rata nilai fitur pada sampel yang salah diprediksi:")
        print(salah[FEATURE_COLS].mean().round(2))

    train_medians = X_train.median().to_dict()
    train_stds = X_train.std().replace(0, 1).to_dict()
    importances = dict(zip(FEATURE_COLS, best_pipeline.named_steps["model"].feature_importances_))

    model_path = os.path.join(MODELS_DIR, "water_model.joblib")
    meta_path = os.path.join(MODELS_DIR, "metadata.json")

    joblib.dump(best_pipeline, model_path)
    metadata = {
        "best_model_name": best_model_name,
        "feature_cols": FEATURE_COLS,
        "train_medians": train_medians,
        "train_stds": train_stds,
        "feature_importances": importances,
        "metrics_table": results,
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[SUKSES] Model dan metadata tersimpan di {MODELS_DIR}")


if __name__ == "__main__":
    dataset = load_or_generate_dataset()
    run_eda(dataset)
    train_and_evaluate(dataset)