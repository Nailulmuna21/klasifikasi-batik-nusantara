import base64
import io
import json
import os

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Canting · Klasifikasi Motif Batik",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Foto tampilan: ganti file di folder assets/ dengan nama yang sama.
ASSET_DIR = os.path.join(BASE_DIR, "assets")

DEFAULT_CLASS_NAMES = ["abstrak", "burung", "flora", "geometris", "parang"]

BATIK_INFO = {
    "abstrak": {
        "pendek": "Abstrak",
        "nama": "Batik Abstrak / Kontemporer",
        "daerah": "Pekalongan, Cirebon, & Sentra Batik Modern Nusantara",
        "filosofi": (
            "Melambangkan kebebasan berekspresi, kreativitas tanpa batas, serta "
            "perpaduan harmonis antara nilai tradisi dan seni modern Indonesia."
        ),
    },
    "burung": {
        "pendek": "Burung",
        "nama": "Batik Motif Burung (Peksi / Hong)",
        "daerah": "Pekalongan, Lasem, Cirebon, & Yogyakarta",
        "filosofi": (
            "Menyiratkan makna kebebasan, kebahagiaan, keanggunan, serta simbol "
            "hubungan harmonis antara alam dunia dan nilai spiritualitas."
        ),
    },
    "flora": {
        "pendek": "Flora",
        "nama": "Batik Motif Flora (Buketan / Sulur)",
        "daerah": "Pekalongan, Surakarta (Solo), Yogyakarta, & Garut",
        "filosofi": (
            "Melambangkan kesuburan, pertumbuhan, keindahan alam, serta harapan "
            "akan kehidupan yang makmur, sejuk, dan penuh berkah."
        ),
    },
    "geometris": {
        "pendek": "Geometris",
        "nama": "Batik Motif Geometris (Kawung / Ceplok)",
        "daerah": "Yogyakarta, Surakarta (Solo), & Pekalongan",
        "filosofi": (
            "Mencerminkan keteraturan hidup, keseimbangan alam semesta, keadilan, "
            "kebijaksanaan, serta pengendalian diri manusia."
        ),
    },
    "parang": {
        "pendek": "Parang",
        "nama": "Batik Motif Parang",
        "daerah": "Keraton Yogyakarta & Surakarta (Solo)",
        "filosofi": (
            "Melambangkan semangat pantang menyerah bagaikan ombak samudra, "
            "keteguhan hati, kewibawaan, dan kesinambungan perjuangan hidup."
        ),
    },
}

# Hasil validasi dari confusion matrix di output/confusion_matrix.png
# (kelas, total foto, foto validasi, ditebak benar). Perbarui jika model dilatih ulang.
EVALUASI = [
    ("Burung", 60, 12, 12),
    ("Abstrak", 60, 12, 12),
    ("Flora", 60, 12, 11),
    ("Geometris", 60, 12, 12),
    ("Parang", 60, 12, 12),
]
BATAS_RAGU = 60.0  # di bawah nilai ini hasil ditandai "Belum yakin"

MODEL_PATH = os.path.join("models", "best_batik_densenet121.h5")
CLASS_INDICES_PATH = os.path.join("models", "class_indices.json")


# ---------------------------------------------------------------- Model
def load_class_names():
    for path in [CLASS_INDICES_PATH, "class_indices.json"]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            return [mapping[str(i)] for i in range(len(mapping))]
    return DEFAULT_CLASS_NAMES


CLASS_NAMES = load_class_names()


@st.cache_resource(show_spinner=False)
def load_batik_model():
    import tensorflow as tf

    candidate_paths = [
        MODEL_PATH,
        "best_batik_densenet121.h5",
        os.path.join("models", "model_batik_densenet121.h5"),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return tf.keras.models.load_model(path, compile=False)
    return None


def predict_image(model, img, on_step):
    """TTA 4 arah, sama dengan evaluasi di Colab, diproses satu per satu."""
    from tensorflow.keras.applications.densenet import preprocess_input

    arr = np.array(img.convert("RGB").resize((224, 224)), dtype=np.float32)
    views = [arr, np.fliplr(arr), np.flipud(arr), np.rot90(arr)]
    probs = []
    for i, view in enumerate(views):
        on_step(i)
        batch = preprocess_input(np.array([view], dtype=np.float32))
        probs.append(model.predict(batch, verbose=0)[0])
    return np.mean(probs, axis=0)


# ---------------------------------------------------------------- Tampilan
def html(markup):
    # Baris dirapatkan agar tidak dibaca sebagai blok kode oleh markdown.
    st.markdown(
        "".join(line.strip() for line in markup.splitlines()),
        unsafe_allow_html=True,
    )


def to_uri(img, max_side=1200):
    im = img.convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def asset_path(name):
    for ext in ("jpg", "jpeg", "png", "webp"):
        path = os.path.join(ASSET_DIR, f"{name}.{ext}")
        if os.path.exists(path):
            return path
    return None


@st.cache_data(show_spinner=False)
def _file_uri(path, mtime):
    return to_uri(ImageOps.exif_transpose(Image.open(path)))


def asset_uri(name):
    path = asset_path(name)
    return _file_uri(path, os.path.getmtime(path)) if path else ""


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Gloock&family=Hanken+Grotesk:wght@400;500;700&display=swap');
.stApp{background:#0A0908;color:#E9E2D3}
.stApp, .stApp p, .stApp button, .stApp label, .stApp td, .stApp th{font-family:'Hanken Grotesk',sans-serif}
header[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stDecoration"]{display:none}
.block-container{max-width:1320px;padding:1.2rem 2rem 4rem}
.stApp h1,.stApp h2,.stApp h3,.gl{font-family:'Gloock',serif!important;font-weight:400!important;color:#E9E2D3;letter-spacing:0;padding:0}
.stApp [data-testid="stHeaderActionElements"]{display:none}
.stApp h1.hero{font-size:clamp(46px,5.6vw,76px);line-height:1.04;margin:2.2rem 0 1.4rem}
.stApp h1.page{font-size:clamp(36px,4.4vw,58px);line-height:1.1;margin:1rem 0 1.2rem}
.stApp h2.sec{font-size:32px;margin:2.6rem 0 1rem}
.lead{font-size:19px;line-height:1.65;color:#B8AF9F;max-width:34em}
.muted{color:#9C9383;font-size:14px}
.brand{font-family:'Gloock',serif;font-size:26px;line-height:44px}
.rule{border-top:1px solid #2B2723;margin:.2rem 0 1rem}
[data-testid="stPageLink"] a{min-height:44px;border-radius:0;border-bottom:2px solid transparent;background:transparent!important}
[data-testid="stPageLink"] a p{color:#E9E2D3;font-size:15px}
[data-testid="stPageLink"] a:hover p{color:#E4C474}
.st-key-nav_on a{border-bottom-color:#C9A24B!important}
.st-key-nav_on a p{color:#D9B45C!important}
.stButton button{min-height:48px;border-radius:2px;border:1px solid #5A5144;background:transparent;color:#E9E2D3;transition:background-color .18s,border-color .18s}
.stButton button:hover{border-color:#C9A24B;color:#E4C474}
.stButton button[kind="primary"]{background:#C9A24B;border-color:#C9A24B;color:#0A0908}
.stButton button[kind="primary"] p{font-weight:700;color:#0A0908}
.stButton button[kind="primary"]:hover{background:#E4C474}
.stButton button:focus-visible{outline:2px solid #E4C474;outline-offset:3px}
.frame{border:1px solid #3A342C;padding:14px}
.frame img{display:block;width:100%;aspect-ratio:1;object-fit:cover}
.frame.cover img{aspect-ratio:4/5}
[data-testid="stFileUploaderDropzone"]{background:#1A1816;border:1px dashed #6B5F48;border-radius:2px;padding:22px}
[data-testid="stFileUploaderDropzone"]:hover{border-color:#C9A24B}
.thumb{overflow:hidden;height:240px}
.thumb img{width:100%;height:100%;object-fit:cover;transition:transform .35s}
.thumb:hover img{transform:scale(1.07)}
.scanbox{position:relative;overflow:hidden;border:1px solid #3A342C;aspect-ratio:1}
.scanbox img{width:100%;height:100%;object-fit:cover;filter:brightness(.7)}
.scanline{position:absolute;left:0;right:0;border-top:3px dotted #F0D58C;animation:scan 1.6s ease-in-out infinite alternate}
@keyframes scan{from{top:4%}to{top:94%}}
.step{display:flex;gap:18px;align-items:center;font-size:18px;padding:11px 0;color:#9C9383}
.step i{width:14px;height:14px;border-radius:50%;border:2px solid #5A5144;flex:none}
.step.done{color:#E9E2D3}.step.done i{background:#C9A24B;border-color:#C9A24B}
.step.now{color:#E4C474;font-weight:700}.step.now i{border-color:#E4C474;box-shadow:inset 0 0 0 3px #0A0908;background:#E4C474}
.stApp h1.result{font-size:clamp(54px,7vw,100px);line-height:1;color:#E4C474}
.stApp h1.unsure{font-size:clamp(44px,5vw,66px);line-height:1.05;border-top:4px solid #8A4F2D;padding-top:18px}
.row{display:grid;grid-template-columns:100px minmax(0,1fr) 68px;gap:14px;align-items:center;min-height:38px;color:#B8AF9F}
.row .track{height:16px;background:#1A1816}
.row .fill{display:block;height:100%;background:#7D7466;transform-origin:left;animation:grow .9s cubic-bezier(.2,.7,.2,1) both}
.row.top{color:#E9E2D3;font-weight:700}.row.top .fill{background:#C9A24B}
.row .val{text-align:right}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
.tbl{overflow-x:auto}.tbl table{width:100%;border-collapse:collapse;font-size:17px}
.tbl th,.tbl td{padding:13px 8px;border:0;border-bottom:1px solid #2B2723;text-align:right;background:transparent}
.tbl th:first-child,.tbl td:first-child{text-align:left}
.tbl th{color:#9C9383;font-weight:500}
.note{border-top:4px solid #3F5874;padding-top:14px;line-height:1.6}
@media (prefers-reduced-motion:reduce){.scanline,.row .fill{animation:none}.scanline{top:50%}.thumb img{transition:none}}
@media (max-width:640px){
.block-container{padding:1rem 1rem 3rem}.thumb{height:300px}
.st-key-navbar [data-testid="stHorizontalBlock"]{flex-direction:row;flex-wrap:wrap;gap:0 1.1rem}
.st-key-navbar [data-testid="stColumn"]{min-width:0!important;width:auto!important;flex:0 0 auto!important}
.st-key-navbar [data-testid="stColumn"]:first-child{flex-basis:100%!important}
.st-key-navbar [data-testid="stColumn"]:nth-child(2){display:none}
}
"""


def navbar(pages, current):
    with st.container(key="navbar"):
        brand, _, a, b, c = st.columns([2.2, 3, 1.1, 1.1, 1.3], vertical_alignment="center")
    with brand:
        html('<div class="brand">Canting</div>')
    for col, key, label in [
        (a, "home", "Identifikasi"),
        (b, "motif", "Lima motif"),
        (c, "about", "Tentang model"),
    ]:
        with col, st.container(key="nav_on" if current == key else f"nav_{key}"):
            st.page_link(pages[key], label=label)
    html('<div class="rule"></div>')


# ---------------------------------------------------------------- Alur
def reset():
    for key in ("source", "sample", "result"):
        st.session_state.pop(key, None)
    st.session_state["round"] = st.session_state.get("round", 0) + 1


def pick_sample(cls):
    reset()
    st.session_state["source"] = "sample"
    st.session_state["sample"] = cls


def render_input():
    rnd = st.session_state.get("round", 0)
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        html(
            '<h1 class="hero">Kain ini bermotif apa?</h1>'
            '<p class="lead">Unggah foto batik. Model AI membaca polanya, menunjukkan seberapa '
            "yakin ia, lalu menceritakan asal dan makna motifnya.</p>"
        )
        mode = st.segmented_control(
            "Sumber foto",
            ["Unggah file", "Kamera"],
            default="Unggah file",
            key=f"mode_{rnd}",
            label_visibility="collapsed",
        )
        if mode == "Kamera":
            data = st.camera_input("Ambil foto motif batik", key=f"cam_{rnd}")
            st.caption("Jika kamera tidak muncul, izinkan akses kamera di browser.")
        else:
            data = st.file_uploader(
                "Seret foto ke sini atau pilih file",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"up_{rnd}",
            )
            st.caption("JPG, PNG, atau WEBP. Paling akurat jika motif memenuhi bingkai.")

    with right:
        hero = asset_uri("hero")
        if hero:
            html(f'<div class="frame cover"><img src="{hero}" alt="Contoh kain batik"></div>')

    if data is not None:
        st.session_state["source"] = "file"
        return data

    html('<h2 class="sec">Belum punya foto? Coba salah satu kain ini</h2>')
    for col, cls in zip(st.columns(len(CLASS_NAMES)), CLASS_NAMES):
        with col:
            uri = asset_uri(cls)
            if uri:
                focus = "18% center" if cls == "burung" else "center"
                html(f'<div class="thumb"><img src="{uri}" alt="Sampel {cls}" style="object-position:{focus}"></div>')
            st.button(
                BATIK_INFO[cls]["pendek"],
                key=f"s_{cls}",
                on_click=pick_sample,
                args=(cls,),
                disabled=not uri,
                width="stretch",
            )
    return None


def classify(raw_img, is_sample):
    """Tampilkan proses, jalankan model, simpan hasil di session."""
    holder = st.empty()
    shown = to_uri(ImageOps.exif_transpose(raw_img))
    labels = ["Posisi asli", "Cermin mendatar", "Cermin tegak", "Diputar 90°"]

    def draw(now):
        steps = "".join(
            f'<div class="step {"done" if i < now else "now" if i == now else ""}"><i></i>{t}</div>'
            for i, t in enumerate(labels)
        )
        with holder.container():
            a, b = st.columns([1, 1], gap="large")
            with a:
                html(f'<div class="scanbox"><img src="{shown}" alt="Foto yang dianalisis"><div class="scanline"></div></div>')
            with b:
                html(
                    '<h1 class="page">Sedang membaca pola kain</h1>'
                    f'<p class="lead">Foto dilihat dari empat arah, lalu hasilnya dirata-rata.</p>{steps}'
                )

    draw(-1)
    model = load_batik_model()
    if model is None:
        holder.empty()
        st.error(
            f"Model tidak ditemukan di `{MODEL_PATH}`. Salin `best_batik_densenet121.h5` "
            "dan `class_indices.json` ke folder `models/`."
        )
        st.button("Kembali", on_click=reset)
        return
    probs = predict_image(model, raw_img, draw)
    holder.empty()
    st.session_state["result"] = {
        "probs": [float(p) * 100 for p in probs],
        "image": shown,
        "sample": is_sample,
    }
    st.rerun()


def render_result(res):
    order = sorted(range(len(CLASS_NAMES)), key=lambda i: res["probs"][i], reverse=True)
    best, second = order[0], order[1]
    info = BATIK_INFO[CLASS_NAMES[best]]
    conf = res["probs"][best]

    def pct(v):
        return f"{v:.1f}".replace(".", ",") + "%"

    _, action = st.columns([4, 1])
    with action:
        st.button("Periksa kain lain", type="primary", on_click=reset, width="stretch")

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        note = "Foto sampel" if res["sample"] else "Foto kamu"
        html(f'<div class="frame"><img src="{res["image"]}" alt="{note}"></div><p class="muted">{note}</p>')

    with right:
        if conf < BATAS_RAGU:
            other = BATIK_INFO[CLASS_NAMES[second]]["pendek"]
            html(
                '<h1 class="unsure">Belum yakin</h1>'
                f'<p class="lead">Mungkin {info["pendek"].lower()} ({pct(conf)}) atau '
                f'{other.lower()} ({pct(res["probs"][second])}). Coba foto lebih dekat '
                "dengan cahaya yang cukup.</p>"
            )
        else:
            level = "sangat yakin" if conf >= 85 else "cukup yakin"
            html(
                f'<h1 class="result">{info["pendek"]}</h1>'
                f'<p style="font-size:20px">{info["nama"]}. Model <strong>{level}</strong>, {pct(conf)}.</p>'
            )

        bars = "".join(
            f'<div class="row {"top" if i == best else ""}">'
            f'<span>{BATIK_INFO[CLASS_NAMES[i]]["pendek"]}</span>'
            f'<span class="track"><span class="fill" style="width:{res["probs"][i]:.2f}%"></span></span>'
            f'<span class="val">{pct(res["probs"][i])}</span></div>'
            for i in order
        )
        html(f'<div class="rule"></div><p><strong>Perbandingan antar motif</strong></p>{bars}')

        if conf >= BATAS_RAGU:
            html(
                '<h2 class="sec">Makna motif</h2>'
                f'<p style="font-size:19px;line-height:1.7">{info["filosofi"]}</p>'
                '<h2 class="sec">Daerah asal</h2>'
                f'<p style="font-size:19px">{info["daerah"]}</p>'
            )


# ---------------------------------------------------------------- Halaman
def page_home():
    navbar(PAGES, "home")
    if "result" in st.session_state:
        render_result(st.session_state["result"])
        return

    holder = st.empty()
    is_sample = st.session_state.get("source") == "sample"
    if is_sample:
        data = asset_path(st.session_state["sample"])
    else:
        with holder.container():
            data = render_input()
    if data is None:
        return

    holder.empty()
    try:
        img = Image.open(data)
        img.load()
    except Exception:
        st.error("File tidak terbaca. Gunakan foto berformat JPG, PNG, atau WEBP.")
        st.button("Pilih foto lain", on_click=reset)
        return
    with holder.container():
        classify(img, is_sample)


def page_motif():
    navbar(PAGES, "motif")
    html('<h1 class="page">Lima motif yang dikenali</h1>')
    left, right = st.columns([1, 2], gap="large")
    with left:
        current = st.session_state.get("motif", CLASS_NAMES[-1])
        for cls in CLASS_NAMES:
            st.button(
                BATIK_INFO[cls]["pendek"],
                key=f"m_{cls}",
                type="primary" if cls == current else "secondary",
                on_click=st.session_state.__setitem__,
                args=("motif", cls),
                width="stretch",
            )
    with right:
        info = BATIK_INFO[current]
        uri = asset_uri(current)
        if uri:
            html(f'<img src="{uri}" alt="{info["nama"]}" style="width:100%;height:520px;object-fit:cover">')
        html(
            f'<h2 class="sec">{info["nama"]}</h2>'
            f'<p style="font-size:20px;line-height:1.7">{info["filosofi"]}</p>'
            f'<p class="lead">Daerah asal: {info["daerah"]}</p>'
        )


def page_about():
    navbar(PAGES, "about")
    total = sum(r[2] for r in EVALUASI)
    benar = sum(r[3] for r in EVALUASI)

    def pct(a, b):
        return f"{100 * a / b:.1f}".replace(".", ",") + "%"

    html(
        '<h1 class="page">Seberapa bisa model ini dipercaya?</h1>'
        f'<p class="lead">Pada {total} foto validasi, {benar} ditebak benar ({pct(benar, total)}). '
        "Jumlah foto ujinya kecil, jadi anggap hasilnya sebagai petunjuk awal, bukan kepastian.</p>"
    )
    rows = "".join(
        f"<tr><td>{n}</td><td>{t}</td><td>{v}</td><td>{b}</td><td>{pct(b, v)}</td></tr>"
        for n, t, v, b in EVALUASI
    )
    html(
        '<h2 class="sec">Ketepatan per motif</h2><div class="tbl"><table><thead><tr>'
        "<th>Motif</th><th>Total foto</th><th>Foto validasi</th><th>Ditebak benar</th><th>Ketepatan</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></div>"
    )
    a, b, c = st.columns(3, gap="large")
    for col, title, text in [
        (a, "Cara kerja", "Model memakai transfer learning CNN. Setiap foto diperiksa dari empat arah, lalu hasilnya dirata-rata."),
        (b, "Batasannya", "Hanya mengenal lima motif. Foto di luar kelima motif itu, bahkan yang bukan batik, tetap akan diberi salah satu label."),
        (c, "Proyek", "Tugas besar Pengolahan Citra. Dataset berisi 300 foto kain dan pakaian batik."),
    ]:
        with col:
            html(f'<h2 class="sec">{title}</h2><p style="line-height:1.7">{text}</p>')


PAGES = {
    "home": st.Page(page_home, title="Identifikasi", default=True),
    "motif": st.Page(page_motif, title="Lima motif", url_path="motif"),
    "about": st.Page(page_about, title="Tentang model", url_path="tentang"),
}

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
st.navigation(list(PAGES.values()), position="hidden").run()
