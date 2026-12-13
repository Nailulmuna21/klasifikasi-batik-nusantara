import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.densenet import preprocess_input

st.set_page_config(
    page_title="Klasifikasi Motif Batik Nusantara",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS - Clean & Modern Light Mode
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #FEF3C7 100%);
        border: 1px solid #FDE68A;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 800;
        color: #1E293B;
        margin: 0;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #475569;
        margin-top: 0.4rem;
    }
    .result-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .motif-badge {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        border: 1px solid #FCD34D;
        margin-bottom: 0.5rem;
    }
    .pred-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.2rem 0;
    }
    .info-label {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-top: 0.9rem;
        margin-bottom: 0.2rem;
    }
    .info-text {
        font-size: 0.98rem;
        color: #1E293B;
        line-height: 1.55;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_CLASS_NAMES = ["abstrak", "burung", "flora", "geometris", "parang"]

BATIK_INFO = {
    "abstrak": {
        "nama": "Batik Abstrak / Kontemporer",
        "daerah": "Pekalongan, Cirebon, & Sentra Batik Modern Nusantara",
        "filosofi": (
            "Melambangkan kebebasan berekspresi, kreativitas tanpa batas, serta "
            "perpaduan harmonis antara nilai tradisi dan seni modern Indonesia."
        ),
    },
    "burung": {
        "nama": "Batik Motif Burung (Peksi / Hong)",
        "daerah": "Pekalongan, Lasem, Cirebon, & Yogyakarta",
        "filosofi": (
            "Menyiratkan makna kebebasan, kebahagiaan, keanggunan, serta simbol "
            "hubungan harmonis antara alam dunia dan nilai spiritualitas."
        ),
    },
    "flora": {
        "nama": "Batik Motif Flora (Buketan / Sulur)",
        "daerah": "Pekalongan, Surakarta (Solo), Yogyakarta, & Garut",
        "filosofi": (
            "Melambangkan kesuburan, pertumbuhan, keindahan alam, serta harapan "
            "akan kehidupan yang makmur, sejuk, dan penuh berkah."
        ),
    },
    "geometris": {
        "nama": "Batik Motif Geometris (Kawung / Ceplok)",
        "daerah": "Yogyakarta, Surakarta (Solo), & Pekalongan",
        "filosofi": (
            "Mencerminkan keteraturan hidup, keseimbangan alam semesta, keadilan, "
            "kebijaksanaan, serta pengendalian diri manusia."
        ),
    },
    "parang": {
        "nama": "Batik Motif Parang",
        "daerah": "Keraton Yogyakarta & Surakarta (Solo)",
        "filosofi": (
            "Melambangkan semangat pantang menyerah bagaikan ombak samudra, "
            "keteguhan hati, kewibawaan, dan kesinambungan perjuangan hidup."
        ),
    },
}

MODEL_PATH = os.path.join("models", "best_batik_densenet121.h5")
CLASS_INDICES_PATH = os.path.join("models", "class_indices.json")


def load_class_names():
    for path in [CLASS_INDICES_PATH, "class_indices.json"]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            return [mapping[str(i)] for i in range(len(mapping))]
    return DEFAULT_CLASS_NAMES


CLASS_NAMES = load_class_names()


@st.cache_resource
def load_batik_model():
    candidate_paths = [
        MODEL_PATH,
        "best_batik_densenet121.h5",
        os.path.join("models", "model_batik_densenet121.h5"),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return tf.keras.models.load_model(path, compile=False), path
    return None, None


def get_sample_image_path(cls_name: str):
    for base_dir in ["examples", os.path.join("dataset_split", "val"), "dataset", "Batik"]:
        cls_dir = os.path.join(base_dir, cls_name)
        if os.path.isdir(cls_dir):
            files = sorted(
                [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
            )
            if files:
                return os.path.join(cls_dir, files[-1])
    return None


def predict_image(model, img: Image.Image):
    # Resolusi 224x224 & TTA 4-Arah identik dengan evaluasi di Colab
    img_rgb = img.convert("RGB").resize((224, 224))
    arr = np.array(img_rgb, dtype=np.float32)
    tta_batch = np.array(
        [
            arr,
            np.fliplr(arr),
            np.flipud(arr),
            np.rot90(arr),
        ],
        dtype=np.float32,
    )
    tta_batch = preprocess_input(tta_batch)
    probs = model.predict(tta_batch, verbose=0)
    return np.mean(probs, axis=0)


# Sidebar
with st.sidebar:
    st.markdown("### Tentang Aplikasi")
    st.write(
        "Aplikasi ini menggunakan **Transfer Learning CNN (DenseNet121)** "
        "dengan Test-Time Augmentation (TTA 4-Arah) untuk mengklasifikasikan 5 motif batik Indonesia."
    )
    st.markdown("**Performa Model (Validasi):**")
    st.success("Akurasi Rata-Rata: 98.33% (Semua Kelas ≥ 90%)")
    st.markdown("**Kelas Motif yang Didukung:**")
    for cls in CLASS_NAMES:
        st.markdown(f"- **{cls.capitalize()}** — {BATIK_INFO[cls]['nama']}")
    st.divider()
    st.caption("Tugas Besar Pengolahan Citra • DenseNet121")

# Header
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Klasifikasi Motif Batik Nusantara</div>
        <div class="hero-subtitle">
            Unggah citra kain batik, ambil foto melalui kamera, atau uji cepat dengan 5 sampel kelas
            untuk mengetahui jenis motif, tingkat keyakinan model, daerah asal, dan filosofinya.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

model, loaded_model_path = load_batik_model()
if model is None:
    st.error(
        f"Model tidak ditemukan di `{MODEL_PATH}`. "
        "Pastikan file `best_batik_densenet121.h5` dan `class_indices.json` sudah disalin ke dalam folder `models/`."
    )
    st.stop()

# Quick test buttons
st.subheader("Uji Cepat Sampel Tiap Kelas")
btn_cols = st.columns(len(CLASS_NAMES))
for idx, cls in enumerate(CLASS_NAMES):
    if btn_cols[idx].button(f"Sampel {cls.capitalize()}", use_container_width=True):
        sample_path = get_sample_image_path(cls)
        if sample_path:
            st.session_state["active_source"] = "sample"
            st.session_state["sample_path"] = sample_path
            st.session_state["sample_true_class"] = cls
        else:
            st.warning(f"Folder sampel untuk `{cls}` belum tersedia di `examples/{cls}/`.")

st.markdown("---")

# Input section: Upload or Camera
tab_upload, tab_camera = st.tabs(["Upload Gambar Batik", "Ambil Foto via Kamera"])

with tab_upload:
    uploaded_file = st.file_uploader(
        "Pilih file gambar batik (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="uploader_batik",
    )
    if uploaded_file is not None:
        st.session_state["active_source"] = "upload"

with tab_camera:
    camera_file = st.camera_input("Ambil foto motif batik", key="camera_batik")
    if camera_file is not None:
        st.session_state["active_source"] = "camera"

# Determine active image
active_image = None
active_caption = ""
source = st.session_state.get("active_source")

if source == "upload" and uploaded_file is not None:
    active_image = Image.open(uploaded_file)
    active_caption = f"File diunggah: {uploaded_file.name}"
elif source == "camera" and camera_file is not None:
    active_image = Image.open(camera_file)
    active_caption = "Foto dari kamera"
elif source == "sample" and st.session_state.get("sample_path"):
    spath = st.session_state["sample_path"]
    if os.path.exists(spath):
        active_image = Image.open(spath)
        true_cls = st.session_state.get("sample_true_class", "")
        active_caption = f"Sampel uji cepat — Kelas asli: {true_cls.capitalize()} ({os.path.basename(spath)})"

# Prediction & Visualization
if active_image is not None:
    probs = predict_image(model, active_image)
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0
    info = BATIK_INFO[pred_class]

    col_img, col_res = st.columns([1, 1.3], gap="large")

    with col_img:
        st.image(active_image, caption=active_caption, use_container_width=True)

    with col_res:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="motif-badge">Hasil Prediksi Model</div>
                <div class="pred-title">{info['nama']}</div>
                <p style="font-size:1.1rem; font-weight:700; color:#B45309; margin:0.2rem 0 0.6rem 0;">
                    Confidence: {confidence:.2f}%
                </p>
                <div class="info-label">Daerah Asal</div>
                <p class="info-text">{info['daerah']}</p>
                <div class="info-label">Filosofi Motif</div>
                <p class="info-text">{info['filosofi']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Distribusi Probabilitas 5 Kelas Motif Batik")
    df_probs = pd.DataFrame(
        {
            "Kelas Motif": [c.capitalize() for c in CLASS_NAMES],
            "Probabilitas (%)": [round(float(p) * 100, 2) for p in probs],
        }
    ).sort_values("Probabilitas (%)", ascending=False, ignore_index=True)

    chart_col, table_col = st.columns([1.4, 1], gap="large")

    with chart_col:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        df_plot = df_probs.sort_values("Probabilitas (%)", ascending=True)
        colors = [
            "#D97706" if row == pred_class.capitalize() else "#94A3B8"
            for row in df_plot["Kelas Motif"]
        ]
        bars = ax.barh(df_plot["Kelas Motif"], df_plot["Probabilitas (%)"], color=colors, height=0.55)
        ax.set_xlim(0, 110)
        ax.set_xlabel("Confidence (%)", fontsize=10, color="#334155")
        ax.set_title("Probabilitas Prediksi per Kelas", fontsize=11, fontweight="bold", color="#0F172A")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.2f}%",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#1E293B",
            )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with table_col:
        st.dataframe(
            df_probs.style.format({"Probabilitas (%)": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True,
        )
else:
    st.info(
        "Pilih salah satu tombol **Uji Cepat Sampel** di atas, unggah gambar, "
        "atau ambil foto melalui kamera untuk memulai klasifikasi."
    )