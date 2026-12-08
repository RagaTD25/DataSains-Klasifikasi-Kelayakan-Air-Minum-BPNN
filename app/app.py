import json
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Kelayakan Air Minum (BPNN)",
    page_icon="💧",
    layout="wide",
)

DEFAULT_FEATURES = [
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

# Nilai awal (median) dan rentang wajar berdasarkan statistik dataset Kaggle Water Potability
FEATURE_SPECS = {
    "ph": {"label": "pH (skala 0–14)", "default": 7.0255, "min": 0.0, "max": 14.0, "step": 0.01, "format": "%.4f"},
    "Hardness": {"label": "Hardness / Kesadahan (mg/L)", "default": 197.0285, "min": 0.0, "max": 500.0, "step": 0.1, "format": "%.4f"},
    "Solids": {"label": "Solids / TDS (mg/L atau ppm)", "default": 21119.7950, "min": 0.0, "max": 80000.0, "step": 1.0, "format": "%.4f"},
    "Chloramines": {"label": "Chloramines (mg/L)", "default": 7.1473, "min": 0.0, "max": 20.0, "step": 0.01, "format": "%.4f"},
    "Sulfate": {"label": "Sulfate / Sulfat (mg/L)", "default": 333.0735, "min": 0.0, "max": 600.0, "step": 0.1, "format": "%.4f"},
    "Conductivity": {"label": "Conductivity / Daya Hantar Listrik (µS/cm)", "default": 421.9953, "min": 0.0, "max": 1000.0, "step": 0.1, "format": "%.4f"},
    "Organic_carbon": {"label": "Organic Carbon / TOC (mg/L)", "default": 14.1869, "min": 0.0, "max": 40.0, "step": 0.01, "format": "%.4f"},
    "Trihalomethanes": {"label": "Trihalomethanes (µg/L)", "default": 66.6978, "min": 0.0, "max": 200.0, "step": 0.1, "format": "%.4f"},
    "Turbidity": {"label": "Turbidity / Kekeruhan (NTU)", "default": 3.9586, "min": 0.0, "max": 15.0, "step": 0.01, "format": "%.4f"},
}


# ---------------------------------------------------------------------------
# Lokasi folder proyek
# ---------------------------------------------------------------------------
def resolve_project_dir() -> Path:
    """Cari folder proyek yang berisi sub-folder `model/`."""
    env_dir = os.environ.get("PROJECT_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)

    # Lokal: app.py di DataSains_Proyek3/ atau DataSains_Proyek3/app/
    here = Path(__file__).resolve().parent
    if (here / "model").exists():
        return here
    if (here.parent / "model").exists():
        return here.parent

    # Google Colab / Drive
    colab_dir = Path("/content/drive/MyDrive/DataSains_Proyek3")
    if colab_dir.exists():
        return colab_dir

    return here.parent


# ---------------------------------------------------------------------------
# Muat artefak
# ---------------------------------------------------------------------------
def safe_joblib_load(path: Path):
    """Muat file joblib tanpa menghentikan aplikasi jika gagal."""
    if not path.exists():
        return None, None
    try:
        with warnings.catch_warnings():
            # Abaikan peringatan perbedaan versi scikit-learn
            warnings.simplefilter("ignore")
            return joblib.load(path), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


@st.cache_resource
def load_artifacts(project_dir: Path):
    model_dir = project_dir / "model"
    config_path = model_dir / "config.json"
    imputer_path = model_dir / "imputer.joblib"
    scaler_path = model_dir / "scaler.joblib"
    keras_path = model_dir / "bpnn_best.keras"

    errors = []

    config = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    imputer, err = safe_joblib_load(imputer_path)
    if err:
        errors.append(f"imputer.joblib: {err}")
    scaler, err = safe_joblib_load(scaler_path)
    if err:
        errors.append(f"scaler.joblib: {err}")

    model = None
    if keras_path.exists():
        try:
            from tensorflow import keras

            model = keras.models.load_model(keras_path)
        except Exception as e:  # noqa: BLE001
            errors.append(f"bpnn_best.keras: {type(e).__name__}: {e}")

    status = {
        "config": config_path.exists(),
        "imputer": imputer is not None,
        "scaler": scaler is not None,
        "model": model is not None,
        "project_dir": str(project_dir),
        "errors": errors,
    }
    return config, imputer, scaler, model, status


# ---------------------------------------------------------------------------
# Preprocessing (numpy murni, kebal terhadap beda versi scikit-learn)
# ---------------------------------------------------------------------------
def apply_imputer(arr: np.ndarray, imputer) -> np.ndarray:
    """Setara SimpleImputer.transform() memakai nilai `statistics_` tersimpan."""
    stats = np.asarray(imputer.statistics_, dtype=float)
    return np.where(np.isnan(arr), stats, arr)


def apply_scaler(arr: np.ndarray, scaler) -> np.ndarray:
    """Setara StandardScaler.transform() memakai `mean_` dan `scale_` tersimpan."""
    mean = getattr(scaler, "mean_", None)
    scale = getattr(scaler, "scale_", None)
    out = arr.astype(float).copy()
    if mean is not None:
        out = out - np.asarray(mean, dtype=float)
    if scale is not None:
        out = out / np.asarray(scale, dtype=float)
    return out


# ---------------------------------------------------------------------------
# Aplikasi utama
# ---------------------------------------------------------------------------
def main():
    project_dir = resolve_project_dir()
    config, imputer, scaler, model, status = load_artifacts(project_dir)

    features = config.get("features", DEFAULT_FEATURES)
    threshold = float(config.get("threshold", 0.5))
    model_name = config.get("model", "BPNN Terbaik")
    arsitektur = config.get("arsitektur", "-")
    seed_val = config.get("seed", 42)

    # Sidebar
    with st.sidebar:
        st.header("Informasi Model")
        st.write(f"**Direktori:** `{status['project_dir']}`")
        st.write(f"**Model Terpilih:** {model_name}")
        st.write(f"**Arsitektur Hidden:** `{arsitektur}`")
        st.write(f"**Threshold Klasifikasi:** `{threshold:.4f}`")
        st.write(f"**Random Seed:** `{seed_val}`")
        st.markdown("---")
        st.subheader("Pipeline Preprocessing")
        st.caption(
            "Split 70% train / 15% val / 15% test (stratified) → "
            "Imputer median (fit train) → StandardScaler (fit train) → "
            "SMOTE (train saja) → BPNN."
        )
        st.markdown("---")
        st.subheader("Status Artefak")
        st.write(f"- `bpnn_best.keras`: {'Tersedia' if status['model'] else 'Belum ada / gagal dimuat'}")
        st.write(f"- `imputer.joblib`: {'Tersedia' if status['imputer'] else 'Belum ada / gagal dimuat'}")
        st.write(f"- `scaler.joblib`: {'Tersedia' if status['scaler'] else 'Belum ada / gagal dimuat'}")
        st.write(f"- `config.json`: {'Tersedia' if status['config'] else 'Belum ada'}")
        if status["errors"]:
            with st.expander("Detail error pemuatan"):
                for e in status["errors"]:
                    st.code(e)

    st.title("💧 Aplikasi Klasifikasi Kelayakan Air Minum (BPNN)")
    st.write(
        "Masukkan nilai 9 parameter fisikokimia air di bawah ini untuk memperkirakan "
        "kelayakan air minum (`Potability`: **1 = Layak**, **0 = Tidak Layak**) menggunakan "
        "model Backpropagation Neural Network (BPNN)."
    )

    st.warning(
        "**Peringatan Penting:** Hasil prediksi aplikasi ini bersifat edukatif/pendukung "
        "analisis data dan **bukan pengganti uji laboratorium resmi** maupun verifikasi "
        "terhadap standar baku mutu air minum yang berlaku."
    )

    # Form input
    with st.form("form_prediksi_air"):
        st.subheader("Input 9 Fitur Fisikokimia")
        cols = st.columns(3)

        input_values = {}
        for idx, feat in enumerate(features):
            spec = FEATURE_SPECS.get(
                feat,
                {"label": feat, "default": 0.0, "min": -1e9, "max": 1e9, "step": 0.01, "format": "%.4f"},
            )
            with cols[idx % 3]:
                input_values[feat] = st.number_input(
                    label=spec["label"],
                    min_value=float(spec["min"]),
                    max_value=float(spec["max"]),
                    value=float(spec["default"]),
                    step=float(spec["step"]),
                    format=spec["format"],
                    key=f"input_{feat}",
                )

        submitted = st.form_submit_button("Prediksi Kelayakan Air", type="primary")

    if not submitted:
        return

    if model is None or imputer is None or scaler is None:
        st.error(
            "Artefak model belum lengkap atau gagal dimuat dari folder `model/` "
            "(`bpnn_best.keras`, `imputer.joblib`, `scaler.joblib`). "
            "Lihat panel **Detail error pemuatan** di sidebar."
        )
        return

    try:
        df_input = pd.DataFrame([[input_values[f] for f in features]], columns=features)
        arr = df_input.to_numpy(dtype=float)

        X_imp = apply_imputer(arr, imputer)
        X_scaled = apply_scaler(X_imp, scaler)

        prob = float(model.predict(X_scaled, verbose=0).ravel()[0])
    except Exception as e:  # noqa: BLE001
        st.error(f"Terjadi kesalahan saat memproses prediksi: {type(e).__name__}: {e}")
        return

    pred_label = int(prob >= threshold)

    st.markdown("---")
    st.subheader("Hasil Prediksi")

    m_col1, m_col2, m_col3 = st.columns(3)
    if pred_label == 1:
        m_col1.success("**Status: LAYAK MINUM (Kelas 1)**")
    else:
        m_col1.error("**Status: TIDAK LAYAK MINUM (Kelas 0)**")

    m_col2.metric("Probabilitas Layak (Kelas 1)", f"{prob:.4f} ({prob * 100:.2f}%)")
    m_col3.metric("Threshold Aktif", f"{threshold:.4f}")

    st.progress(min(max(prob, 0.0), 1.0))

    with st.expander("Lihat Ringkasan Input yang Diproses"):
        st.write("**Input asli**")
        st.dataframe(df_input)
        st.write("**Setelah imputasi + scaling (masukan ke BPNN)**")
        st.dataframe(pd.DataFrame(X_scaled, columns=features))


if __name__ == "__main__":
    main()
