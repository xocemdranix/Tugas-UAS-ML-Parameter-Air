import os
import json
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = "/content/drive/MyDrive/ML"
MODELS_DIR = os.path.join(BASE_DIR, "models")

st.set_page_config(
    page_title="Skrining Kualitas Air - ML",
    page_icon="💧",
    layout="wide",
)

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

PRESET_VALUES = {
    "Contoh Air Baik (Normal)": {
        "ph": 7.1, "Hardness": 190.0, "Solids": 18500.0,
        "Chloramines": 6.8, "Sulfate": 320.0, "Conductivity": 410.0,
        "Organic_carbon": 13.5, "Trihalomethanes": 62.0, "Turbidity": 3.4,
    },
    "Contoh Air Keruh & Asam": {
        "ph": 5.2, "Hardness": 190.0, "Solids": 31000.0,
        "Chloramines": 9.5, "Sulfate": 320.0, "Conductivity": 410.0,
        "Organic_carbon": 13.5, "Trihalomethanes": 62.0, "Turbidity": 6.4,
    },
    "Kasus Batas (Edge Case)": {
        "ph": 6.55, "Hardness": 190.0, "Solids": 24800.0,
        "Chloramines": 7.9, "Sulfate": 320.0, "Conductivity": 410.0,
        "Organic_carbon": 13.5, "Trihalomethanes": 62.0, "Turbidity": 4.45,
    },
}


@st.cache_resource
def load_artifacts():
    model_path = os.path.join(MODELS_DIR, "water_model.joblib")
    meta_path = os.path.join(MODELS_DIR, "metadata.json")
    model = joblib.load(model_path)
    with open(meta_path, "r") as f:
        meta = json.load(f)
    return model, meta


def init_inputs():
    default_base = PRESET_VALUES["Contoh Air Baik (Normal)"]
    for k, v in default_base.items():
        if f"inp_{k}" not in st.session_state:
            st.session_state[f"inp_{k}"] = float(v)
    if "last_preset" not in st.session_state:
        st.session_state["last_preset"] = "Input Manual"
    if "has_predicted" not in st.session_state:
        st.session_state["has_predicted"] = False


def apply_preset(preset_name):
    if preset_name in PRESET_VALUES and preset_name != st.session_state["last_preset"]:
        for k, v in PRESET_VALUES[preset_name].items():
            st.session_state[f"inp_{k}"] = float(v)
        st.session_state["has_predicted"] = True
    st.session_state["last_preset"] = preset_name


def explain_prediction(input_row, meta):
    n_cols = max(len(meta["feature_cols"]), 1)
    importances = meta.get("feature_importances") or {
        col: 1.0 / n_cols for col in meta["feature_cols"]
    }
    explanations = []
    for col in meta["feature_cols"]:
        val = input_row[col]
        med = meta["train_medians"][col]
        std = meta["train_stds"][col] or 1.0
        imp = importances.get(col, 1.0 / n_cols)
        low, high, label, unit = REFERENCE_RANGES[col]

        z_dev = abs(val - med) / std
        impact_score = imp * (1 + z_dev)

        if val < low:
            status = f"Rendah ({val:.2f} {unit}, batas minimal {low})"
        elif val > high:
            status = f"Tinggi ({val:.2f} {unit}, batas maksimal {high})"
        else:
            status = f"Dalam rentang acuan ({val:.2f} {unit})"

        explanations.append({
            "Parameter": label,
            "Nilai Input": f"{val:.2f} {unit}".strip(),
            "Status Acuan": status,
            "Skor Pengaruh": round(impact_score, 4),
            "Bobot Model": f"{imp * 100:.1f}%",
        })

    return pd.DataFrame(explanations).sort_values(by="Skor Pengaruh", ascending=False)


def generate_recommendations(input_row):
    recs = []
    if input_row["ph"] < 6.5:
        recs.append("pH terlalu asam (kurang dari 6.5): Pertimbangkan netralisasi menggunakan kapur pertanian/filter kalsit sebelum pemakaian irigasi atau kolam.")
    elif input_row["ph"] > 8.5:
        recs.append("pH terlalu basa (lebih dari 8.5): Lakukan aerasi atau penyesuaian pH bertahap.")

    if input_row["Turbidity"] > 4.5:
        recs.append("Kekeruhan tinggi (lebih dari 4.5 NTU): Lakukan pengendapan (sedimentasi) atau penyaringan pasir-kerikil.")

    if input_row["Solids"] > 25000:
        recs.append("Total padatan terlarut tinggi: Disarankan filtrasi membran/RO atau pengenceran dengan sumber air bersih.")

    if input_row["Chloramines"] > 8.0 or input_row["Trihalomethanes"] > 80.0:
        recs.append("Kadar kloramin/trihalomethanes tinggi: Gunakan filtrasi karbon aktif untuk menurunkan residu senyawa kimia.")

    if not recs:
        recs.append("Seluruh parameter utama berada dalam rentang acuan awal. Tetap lakukan pemantauan berkala dan uji laboratorium jika digunakan untuk konsumsi.")
    return recs


def main():
    st.title("💧 Sistem Klasifikasi & Penjelasan Kondisi Kualitas Air")
    st.caption(
        "Prototipe skrining awal kondisi air berbasis Machine Learning. "
        "⚠️ Disclaimer: Alat ini digunakan untuk skrining awal non-konsumsi (mis. irigasi/perikanan) dan bukan pengganti sertifikasi kelayakan minum resmi."
    )

    try:
        model, meta = load_artifacts()
    except FileNotFoundError:
        st.error(f"Model belum ditemukan di {MODELS_DIR}. Jalankan train.py terlebih dahulu.")
        return

    init_inputs()

    with st.sidebar:
        st.header("Parameter Fisik-Kimia Air")
        st.markdown("Masukkan hasil pengukuran sensor atau alat uji lapangan:")

        preset = st.selectbox(
            "Pilih Skenario Cepat (Opsional)",
            ["Input Manual", "Contoh Air Baik (Normal)", "Contoh Air Keruh & Asam", "Kasus Batas (Edge Case)"],
        )
        apply_preset(preset)

        inputs = {
            "ph": st.number_input("pH (0 - 14)", 0.0, 14.0, step=0.1, key="inp_ph"),
            "Hardness": st.number_input("Hardness (mg/L)", 0.0, 500.0, step=1.0, key="inp_Hardness"),
            "Solids": st.number_input("Solids / TDS (ppm)", 0.0, 70000.0, step=100.0, key="inp_Solids"),
            "Chloramines": st.number_input("Chloramines (ppm)", 0.0, 20.0, step=0.1, key="inp_Chloramines"),
            "Sulfate": st.number_input("Sulfate (mg/L)", 0.0, 600.0, step=1.0, key="inp_Sulfate"),
            "Conductivity": st.number_input("Conductivity (μS/cm)", 0.0, 1000.0, step=5.0, key="inp_Conductivity"),
            "Organic_carbon": st.number_input("Organic Carbon (ppm)", 0.0, 40.0, step=0.5, key="inp_Organic_carbon"),
            "Trihalomethanes": st.number_input("Trihalomethanes (μg/L)", 0.0, 150.0, step=1.0, key="inp_Trihalomethanes"),
            "Turbidity": st.number_input("Turbidity (NTU)", 0.0, 10.0, step=0.1, key="inp_Turbidity"),
        }

        if st.button("🔍 Analisis Kondisi Air", type="primary", use_container_width=True):
            st.session_state["has_predicted"] = True

    tab1, tab2 = st.tabs(["Hasil Prediksi & Penjelasan", "Performa & Evaluasi Model"])

    with tab1:
        if st.session_state["has_predicted"]:
            input_df = pd.DataFrame([inputs])[meta["feature_cols"]]
            pred_class = int(model.predict(input_df)[0])
            pred_proba = model.predict_proba(input_df)[0]
            confidence = pred_proba[pred_class] * 100

            col1, col2 = st.columns([1, 1])
            with col1:
                st.subheader("Status Hasil Skrining")
                if pred_class == 1:
                    st.success(f"✅ **MEMENUHI KRITERIA AWAL** (Keyakinan Model: {confidence:.1f}%)")
                else:
                    st.error(f"⚠️ **TIDAK MEMENUHI KRITERIA / PERLU PENGOLAHAN** (Keyakinan Model: {confidence:.1f}%)")

                if 45.0 <= pred_proba[1] * 100 <= 60.0:
                    st.warning("Catatan: Prediksi berada di area batas (ambang keraguan). Disarankan verifikasi ulang.")

            with col2:
                st.subheader("Rekomendasi Tindakan Awal")
                for r in generate_recommendations(inputs):
                    st.info(r)

            st.divider()
            st.subheader("Penjelasan Faktor Pemicu Utama (Kontribusi Parameter)")
            st.write("Tabel berikut mengurutkan parameter berdasarkan tingkat pengaruhnya terhadap hasil klasifikasi sampel ini:")
            exp_df = explain_prediction(inputs, meta)
            st.dataframe(exp_df, use_container_width=True, hide_index=True)
        else:
            st.info("Silakan atur parameter pada panel sebelah kiri lalu klik tombol **Analisis Kondisi Air**.")

    with tab2:
        st.subheader(f"Perbandingan Model (Model Aktif: {meta['best_model_name']})")
        st.dataframe(pd.DataFrame(meta["metrics_table"]), use_container_width=True, hide_index=True)
        st.caption("Evaluasi dilakukan menggunakan pembagian 80% data latih dan 20% data uji (stratified) tanpa kebocoran data preprocessing.")


if __name__ == "__main__":
    main()