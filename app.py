import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="TirtaCerdas - Skrining Kualitas Air",
    page_icon="💧",
    layout="wide",
)


# Harus ada saat memuat pipeline joblib dari train.py revisi
def add_domain_features(X):
    """Menambahkan fitur turunan domain SEBELUM imputasi (bebas data leakage)."""
    X_arr = np.array(X, dtype=float)
    missing_count = np.isnan(X_arr).sum(axis=1, keepdims=True)
    ph_col = X_arr[:, 0:1]
    ph_dist = np.abs(ph_col - 7.0)
    return np.hstack([X_arr, missing_count, ph_dist])


# Batas referensi standar parameter air (untuk interpretasi & rekomendasi awal)
REFERENCE_RANGES = {
    "ph": (6.5, 8.5, "pH", ""),
    "Hardness": (50.0, 300.0, "Kesadahan (Hardness)", "mg/L"),
    "Solids": (0.0, 25000.0, "Total Padatan Terlarut (TDS)", "ppm"),
    "Chloramines": (0.0, 8.0, "Kloramin", "ppm"),
    "Sulfate": (0.0, 400.0, "Sulfat", "mg/L"),
    "Conductivity": (0.0, 600.0, "Konduktivitas", "μS/cm"),
    "Organic_carbon": (0.0, 18.0, "Karbon Organik", "ppm"),
    "Trihalomethanes": (0.0, 80.0, "Trihalomethanes", "μg/L"),
    "Turbidity": (0.0, 4.5, "Kekeruhan (Turbidity)", "NTU"),
}

BASE_DIR = "/content/drive/MyDrive/ML" if os.path.exists("/content/drive/MyDrive/ML") else "."
MODEL_PATH = os.path.join(BASE_DIR, "models", "water_model.joblib")
META_PATH = os.path.join(BASE_DIR, "models", "metadata.json")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def explain_prediction(input_row, meta):
    """Menghitung skor kontribusi pemicu berdasarkan bobot model & deviasi parameter."""
    explanations = []
    for col in meta["feature_cols"]:
        val = float(input_row[col])
        med = float(meta["train_medians"][col])
        std = float(meta["train_stds"][col])
        imp = float(meta["feature_importances"].get(col, 0.0))
        low, high, label, unit = REFERENCE_RANGES[col]

        z_dev = abs(val - med) / std if std > 0 else 0.0
        impact_score = imp * (1.0 + z_dev)

        if val < low:
            status = f"Rendah (batas min {low})"
        elif val > high:
            status = f"Tinggi (batas maks {high})"
        else:
            status = "Dalam rentang acuan"

        explanations.append({
            "Parameter": label,
            "Nilai Input": f"{val:.2f} {unit}".strip(),
            "Status Acuan": status,
            "Skor Pengaruh": round(impact_score, 4),
            "Bobot Model": f"{imp * 100:.1f}%",
        })

    return pd.DataFrame(explanations).sort_values(by="Skor Pengaruh", ascending=False)


def generate_recommendations(input_row):
    """Menghasilkan rekomendasi tindakan awal berdasarkan parameter yang menyimpang."""
    recs = []
    if input_row["ph"] < 6.5:
        recs.append(
            "pH terlalu asam (< 6.5): Pertimbangkan netralisasi menggunakan kapur pertanian/filter kalsit "
            "sebelum pemakaian irigasi atau kolam."
        )
    elif input_row["ph"] > 8.5:
        recs.append("pH terlalu basa (> 8.5): Lakukan aerasi atau penyesuaian pH bertahap.")

    if input_row["Turbidity"] > 4.5:
        recs.append("Kekeruhan tinggi (> 4.5 NTU): Lakukan pengendapan (sedimentasi) atau penyaringan pasir-kerikil.")

    if input_row["Solids"] > 25000:
        recs.append(
            "Total padatan terlarut tinggi (> 25.000 ppm): Disarankan filtrasi membran/RO atau "
            "pengenceran dengan sumber air bersih."
        )

    if input_row["Chloramines"] > 8.0 or input_row["Trihalomethanes"] > 80.0:
        recs.append(
            "Kadar kloramin/trihalomethanes tinggi: Gunakan filtrasi karbon aktif untuk menurunkan residu senyawa kimia."
        )

    if not recs:
        recs.append(
            "Seluruh parameter utama berada dalam rentang acuan awal. Tetap lakukan pemantauan berkala "
            "dan uji laboratorium jika digunakan untuk konsumsi."
        )
    return recs


def main():
    st.title("💧 TirtaCerdas — Klasifikasi & Penjelasan Kondisi Kualitas Air")
    st.caption(
        "Prototipe skrining awal kondisi air berbasis Machine Learning. "
        "⚠️ Disclaimer: Alat ini digunakan untuk skrining awal non-konsumsi (mis. irigasi/perikanan) "
        "dan bukan pengganti sertifikasi kelayakan air minum resmi."
    )

    try:
        model, meta = load_artifacts()
    except FileNotFoundError:
        st.error(
            f"Artefak model belum ditemukan di `{MODEL_PATH}` atau `{META_PATH}`. "
            "Jalankan perintah `python train.py` terlebih dahulu."
        )
        return

    default_th = float(meta.get("best_threshold", 0.50))

    with st.sidebar:
        st.header("Parameter Fisik-Kimia Air")
        st.markdown("Masukkan hasil pengukuran sensor atau alat uji lapangan:")

        preset = st.selectbox(
            "Pilih Skenario Cepat (Opsional)",
            ["Input Manual", "Contoh Air Baik (Normal)", "Contoh Air Keruh & Asam", "Kasus Batas (Edge Case)"],
        )

        defaults = {
            "ph": 7.1, "Hardness": 190.0, "Solids": 18500.0,
            "Chloramines": 6.8, "Sulfate": 320.0, "Conductivity": 410.0,
            "Organic_carbon": 13.5, "Trihalomethanes": 62.0, "Turbidity": 3.4,
        }
        if preset == "Contoh Air Keruh & Asam":
            defaults.update({"ph": 5.2, "Turbidity": 6.4, "Solids": 31000.0, "Chloramines": 9.5})
        elif preset == "Kasus Batas (Edge Case)":
            defaults.update({"ph": 6.55, "Turbidity": 4.45, "Solids": 24800.0, "Chloramines": 7.9})

        inputs = {
            "ph": st.number_input("pH (0 - 14)", 0.0, 14.0, float(defaults["ph"]), step=0.1),
            "Hardness": st.number_input("Hardness (mg/L)", 0.0, 500.0, float(defaults["Hardness"]), step=1.0),
            "Solids": st.number_input("Solids / TDS (ppm)", 0.0, 70000.0, float(defaults["Solids"]), step=100.0),
            "Chloramines": st.number_input("Chloramines (ppm)", 0.0, 20.0, float(defaults["Chloramines"]), step=0.1),
            "Sulfate": st.number_input("Sulfate (mg/L)", 0.0, 600.0, float(defaults["Sulfate"]), step=1.0),
            "Conductivity": st.number_input("Conductivity (μS/cm)", 0.0, 1000.0, float(defaults["Conductivity"]), step=5.0),
            "Organic_carbon": st.number_input("Organic Carbon (ppm)", 0.0, 40.0, float(defaults["Organic_carbon"]), step=0.5),
            "Trihalomethanes": st.number_input("Trihalomethanes (μg/L)", 0.0, 150.0, float(defaults["Trihalomethanes"]), step=1.0),
            "Turbidity": st.number_input("Turbidity (NTU)", 0.0, 10.0, float(defaults["Turbidity"]), step=0.1),
        }

        st.divider()
        threshold = st.slider(
            "Ambang Keputusan (Threshold)",
            min_value=0.25,
            max_value=0.75,
            value=default_th,
            step=0.01,
            help="Ambang probabilitas minimum agar air diklasifikasikan Memenuhi Kriteria Awal.",
        )

        predict_btn = st.button("🔍 Analisis Kondisi Air", type="primary", use_container_width=True)

    tab1, tab2 = st.tabs(["Hasil Prediksi & Penjelasan", "Performa & Evaluasi Model"])

    with tab1:
        if predict_btn or preset != "Input Manual":
            input_df = pd.DataFrame([inputs])[meta["feature_cols"]]
            pred_proba = model.predict_proba(input_df)[0]
            prob_1 = float(pred_proba[1])
            pred_class = int(prob_1 >= threshold)
            confidence = prob_1 * 100 if pred_class == 1 else (1.0 - prob_1) * 100

            exp_df = explain_prediction(inputs, meta)
            top3 = exp_df.head(3)

            col1, col2 = st.columns([1, 1])
            with col1:
                st.subheader("Status Hasil Skrining")
                if pred_class == 1:
                    st.success(f"✅ **MEMENUHI KRITERIA AWAL** (Keyakinan: {confidence:.1f}%)")
                else:
                    st.error(f"⚠️ **TIDAK MEMENUHI KRITERIA / PERLU PENGOLAHAN** (Keyakinan: {confidence:.1f}%)")

                st.caption(
                    f"Probabilitas Memenuhi Kriteria (kelas 1): **{prob_1 * 100:.1f}%** | "
                    f"Ambang aktif: **{threshold:.2f}** (bawaan model: {default_th:.2f})"
                )

                if abs(prob_1 - threshold) <= 0.08:
                    st.warning(
                        "⚠️ **Zona Ambigu / Kasus Batas:** Probabilitas prediksi berada sangat dekat "
                        "dengan ambang keputusan. Disarankan melakukan verifikasi ulang atau uji lanjutan."
                    )

                st.markdown("**3 Faktor Pemicu Utama:**")
                for _, row in top3.iterrows():
                    st.write(f"- **{row['Parameter']}**: {row['Nilai Input']} — *{row['Status Acuan']}*")

            with col2:
                st.subheader("Rekomendasi Tindakan Awal")
                for r in generate_recommendations(inputs):
                    st.info(r)

            st.divider()
            st.subheader("Detail Kontribusi Seluruh Parameter")
            st.write("Tabel berikut mengurutkan parameter berdasarkan tingkat pengaruhnya terhadap hasil klasifikasi sampel ini:")
            st.dataframe(exp_df, use_container_width=True, hide_index=True)
        else:
            st.info("Silakan atur parameter pada panel sebelah kiri lalu klik tombol **Analisis Kondisi Air**.")

    with tab2:
        st.subheader(f"Perbandingan Model (Model Aktif: {meta['best_model_name']})")
        st.dataframe(pd.DataFrame(meta["metrics_table"]), use_container_width=True, hide_index=True)

        loaded_files = meta.get("loaded_datasets", [])
        raw_rows = meta.get("raw_rows_combined")
        unique_rows = meta.get("unique_rows_after_dedup")

        c1, c2, c3 = st.columns(3)
        c1.metric("Threshold Optimal (CV)", f"{default_th:.2f}")
        c2.metric("Baris Mentah Gabungan", f"{raw_rows:,}" if raw_rows is not None else "-")
        c3.metric("Baris Unik (Deduplikasi)", f"{unique_rows:,}" if unique_rows is not None else "-")

        if loaded_files:
            st.caption(f"Dataset termuat: **{', '.join(loaded_files)}**")

        st.caption(
            "Evaluasi dilakukan dengan pembagian 80% data latih dan 20% data uji (stratified) "
            "tanpa kebocoran data preprocessing, setelah deduplikasi lintas sumber."
        )

        eda_files = [
            ("eda_1_distribusi_target.png", "Distribusi Kelas"),
            ("eda_2_korelasi_fitur.png", "Korelasi Fitur"),
            ("eda_3_boxplot_parameter.png", "Boxplot Parameter"),
        ]
        existing_eda = [
            (os.path.join(OUTPUTS_DIR, fname), caption)
            for fname, caption in eda_files
            if os.path.exists(os.path.join(OUTPUTS_DIR, fname))
        ]
        if existing_eda:
            st.divider()
            st.subheader("Visualisasi EDA")
            cols = st.columns(len(existing_eda))
            for col, (fpath, caption) in zip(cols, existing_eda):
                col.image(fpath, caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()