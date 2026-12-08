"""
Klasifikasi Ekspresi Wajah Menggunakan FaceNet dengan Pendekatan
Transfer Learning dan Explainable AI (XAI).

Final Project Kelompok 3 — Kelas 2023F
D4 Manajemen Informatika, Fakultas Vokasi, Universitas Negeri Surabaya

Pipeline (sesuai notebook Final_Project_Kelompok_3_2023F.ipynb):
    MTCNN (deteksi wajah) -> crop 224x224 RGB -> standarisasi FaceNet [-1, 1]
    -> FaceNet InceptionResnetV1 (pretrained VGGFace2, fine-tuning RAF-DB)
    -> 6-View Test-Time Augmentation (opsional)
    -> Explainable AI: Grad-CAM, Grad-CAM++, dan LIME (opsional)

Jalankan:
    streamlit run app.py
"""

import hashlib
import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
# Konfigurasi dasar
# ----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", MODEL_DIR / "best_facenet_vggface2_rafdb.pth"))
# File model best_facenet_vggface2_rafdb.pth di Google Drive kelompok.
DRIVE_FILE_ID = os.environ.get("DRIVE_FILE_ID", "1tq5LWvrJYHNAeYXqLWLfu2keoq9ALsvI")

IMG_SIZE = 224
DISPLAY_NAMES = ["Surprise", "Fear", "Disgust", "Happy", "Sad", "Angry", "Neutral"]
DISPLAY_ID = {
    "Surprise": "Terkejut",
    "Fear": "Takut",
    "Disgust": "Jijik",
    "Happy": "Senang",
    "Sad": "Sedih",
    "Angry": "Marah",
    "Neutral": "Netral",
}
EMOJI = {
    "Surprise": "😲",
    "Fear": "😨",
    "Disgust": "🤢",
    "Happy": "😊",
    "Sad": "😢",
    "Angry": "😠",
    "Neutral": "😐",
}
CLASS_COLORS = {
    "Surprise": "#7C3AED",
    "Fear": "#334155",
    "Disgust": "#15803D",
    "Happy": "#F59E0B",
    "Sad": "#2563EB",
    "Angry": "#DC2626",
    "Neutral": "#64748B",
}

# Hasil evaluasi resmi dari notebook (test set RAF-DB, 3.068 gambar).
METRICS = {
    "best_val_acc": 86.73,      # epoch 21 (EMA)
    "acc_single": 88.04,
    "acc_tta": 88.59,
    "macro_f1_tta": 82.51,
    "weighted_f1_tta": 88.43,
}
CLASS_REPORT = pd.DataFrame(
    {
        "Emosi": DISPLAY_NAMES,
        "Precision": [0.8902, 0.8036, 0.7538, 0.9450, 0.8448, 0.8500, 0.8512],
        "Recall": [0.8875, 0.6081, 0.6125, 0.9561, 0.8766, 0.8395, 0.8750],
        "F1-Score": [0.8889, 0.6923, 0.6759, 0.9505, 0.8604, 0.8447, 0.8629],
        "Support (Test)": [329, 74, 160, 1185, 478, 162, 680],
    }
)
DATASET_DIST = pd.DataFrame(
    {
        "Kode": ["1", "2", "3", "4", "5", "6", "7"],
        "Emosi": DISPLAY_NAMES,
        "Train": [1290, 281, 717, 4772, 1982, 705, 2524],
        "Test": [329, 74, 160, 1185, 478, 162, 680],
    }
)
DATASET_DIST["Total"] = DATASET_DIST["Train"] + DATASET_DIST["Test"]

ANGGOTA = [
    ("Mada Permata", "23091397179"),
    ("Putrawin Adha Muzakki", "23091397181"),
    ("Zaidan Mudzaky Juan Kusuma", "23091397194"),
    ("Ardli Kafi Murobby", "23091397196"),
    ("Samuel Alfredo Silla", "23091397209"),
]

st.set_page_config(
    page_title="Klasifikasi Ekspresi Wajah — FaceNet + XAI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Tampilan (CSS)
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px; }
      .hero {
        background: linear-gradient(120deg, #0B1F4A 0%, #1D4ED8 58%, #0EA5E9 100%);
        color: #fff; border-radius: 20px; padding: 28px 32px; margin-bottom: 18px;
        box-shadow: 0 12px 32px rgba(29, 78, 216, .28);
      }
      .hero .kicker { font-size: .78rem; letter-spacing: .14em; font-weight: 700;
                      text-transform: uppercase; opacity: .85; }
      .hero h1 { font-size: 1.85rem; line-height: 1.25; margin: .45rem 0 .5rem; color: #fff; }
      .hero p { margin: 0; opacity: .93; font-size: .98rem; max-width: 880px; }
      .hero .badges { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }
      .hero .badge { background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.35);
                     padding: 4px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600; }
      .pred-card {
        border-radius: 18px; padding: 22px 24px; color: #fff; text-align: center;
        box-shadow: 0 10px 26px rgba(15, 23, 42, .22); margin-bottom: 14px;
      }
      .pred-card .emoji { font-size: 3.2rem; line-height: 1.1; }
      .pred-card .label { font-size: 1.9rem; font-weight: 800; line-height: 1.15; }
      .pred-card .sub { opacity: .92; font-size: .95rem; }
      .pred-card .conf { font-size: 1.25rem; font-weight: 700; margin-top: 6px; }
      .prob-row { display: grid; grid-template-columns: 118px 1fr 58px; gap: 10px;
                  align-items: center; margin: 7px 0; font-size: .92rem; }
      .prob-track { background: #E2E8F0; border-radius: 999px; height: 14px; overflow: hidden; }
      .prob-fill { height: 100%; border-radius: 999px; }
      .prob-name { font-weight: 600; }
      .prob-val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
      .step-card { border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 16px;
                   height: 100%; background: #F8FAFC; }
      .step-card b { color: #1D4ED8; }
      .small-note { color: #64748B; font-size: .86rem; }
      div[data-testid="stMetric"] { background: #F8FAFC; border: 1px solid #E2E8F0;
                                   border-radius: 14px; padding: 12px 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Model: unduh (bila perlu) + muat sekali saja (cache)
# ----------------------------------------------------------------------------
def ensure_model_file() -> Path:
    """Pastikan file checkpoint tersedia; unduh dari Google Drive bila belum ada."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "Paket `gdown` belum terpasang. Jalankan `pip install -r requirements.txt`, "
            "atau letakkan file model secara manual di folder `model/`."
        ) from exc
    with st.spinner("Mengunduh model FaceNet dari Google Drive (±94 MB, hanya sekali)…"):
        gdown.download(id=DRIVE_FILE_ID, output=str(MODEL_PATH), quiet=False)
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        raise RuntimeError(
            "Unduhan model gagal. Periksa koneksi internet dan pastikan file Drive "
            "dibagikan sebagai “Siapa saja yang memiliki link”, atau unggah file "
            ".pth secara manual lewat sidebar."
        )
    return MODEL_PATH


@st.cache_resource(show_spinner="Memuat model FaceNet (InceptionResnetV1)…")
def load_model(model_path_str: str, mtime: float):
    """Muat checkpoint. `mtime` ikut jadi kunci cache agar model manual baru ikut termuat."""
    import torch
    from facenet_pytorch import InceptionResnetV1, MTCNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # weights_only=True: checkpoint hanya berisi tensor + metadata sederhana,
    # jadi tidak perlu menjalankan kode pickle apa pun saat memuat model.
    ckpt = torch.load(model_path_str, map_location=device, weights_only=True)
    display_names = list(ckpt.get("display_names", DISPLAY_NAMES))
    model = InceptionResnetV1(
        pretrained=None,
        classify=True,
        num_classes=len(display_names),
        dropout_prob=float(ckpt.get("dropout_prob", 0.40)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    try:
        mtcnn = MTCNN(keep_all=True, min_face_size=40, device=device)
    except Exception:
        mtcnn = None

    meta = {
        "architecture": ckpt.get("architecture", "FaceNet (InceptionResnetV1)"),
        "pretrained": str(ckpt.get("pretrained", "vggface2")).upper(),
        "epoch": ckpt.get("epoch", "-"),
        "source": ckpt.get("source", "-"),
        "best_val_acc": ckpt.get("best_val_acc"),
        "display_names": display_names,
        "device": str(device),
    }
    return model, mtcnn, device, meta


def get_model():
    path = ensure_model_file()
    return load_model(str(path), path.stat().st_mtime)


# ----------------------------------------------------------------------------
# Preprocessing & inferensi (identik dengan notebook)
# ----------------------------------------------------------------------------
def preprocess(face_rgb: np.ndarray):
    """Resize 224x224 (bicubic) -> tensor [0,1] -> standarisasi FaceNet [-1,1]."""
    import torch
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE),
                              interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    return transform(Image.fromarray(face_rgb))


def predict_probs(model, device, input_tensor, use_tta: bool) -> np.ndarray:
    """Probabilitas 7 emosi; TTA = 6 view (original, flip, 92% zoom, 86% zoom + flip)."""
    import torch
    import torch.nn.functional as F

    batch = input_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        if not use_tta:
            return F.softmax(model(batch), dim=1)[0].cpu().numpy()
        h, w = batch.shape[2], batch.shape[3]
        m1, m2 = int(h * 0.04), int(h * 0.07)
        zoom1 = F.interpolate(batch[:, :, m1:h - m1, m1:w - m1], size=(h, w),
                              mode="bilinear", align_corners=False)
        zoom2 = F.interpolate(batch[:, :, m2:h - m2, m2:w - m2], size=(h, w),
                              mode="bilinear", align_corners=False)
        views = [batch, torch.flip(batch, dims=[3]),
                 zoom1, torch.flip(zoom1, dims=[3]),
                 zoom2, torch.flip(zoom2, dims=[3])]
        probs = sum(F.softmax(model(v), dim=1) for v in views) / len(views)
        return probs[0].cpu().numpy()


def detect_faces(mtcnn, image_rgb: np.ndarray):
    """Deteksi semua wajah: MTCNN utama, Haar Cascade sebagai cadangan."""
    h, w = image_rgb.shape[:2]
    boxes = []
    if mtcnn is not None:
        try:
            found, probs = mtcnn.detect(Image.fromarray(image_rgb))
            if found is not None and probs is not None:
                for box, prob in zip(found, probs):
                    if prob is not None and prob >= 0.85:
                        x1, y1, x2, y2 = [int(round(v)) for v in box]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if (x2 - x1) >= 20 and (y2 - y1) >= 20:
                            boxes.append((x1, y1, x2, y2))
        except Exception:
            boxes = []
    if not boxes:
        try:
            import cv2

            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            gray = cv2.equalizeHist(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY))
            for x, y, fw, fh in cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)):
                boxes.append((int(x), int(y), int(x + fw), int(y + fh)))
        except Exception:
            pass
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes


def gradcam_overlays(model, device, input_tensor, face_rgb, target_idx, want_pp: bool):
    """Grad-CAM (dan Grad-CAM++) pada layer block8, sama seperti notebook."""
    import cv2
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    face_float = (cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE),
                             interpolation=cv2.INTER_CUBIC) / 255.0).astype(np.float32)
    batch = input_tensor.unsqueeze(0).to(device)
    targets = [ClassifierOutputTarget(int(target_idx))]
    target_layers = [model.block8]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        cam_map = cam(input_tensor=batch, targets=targets)[0]
    overlay = show_cam_on_image(face_float, cam_map, use_rgb=True)

    overlay_pp = None
    if want_pp:
        with GradCAMPlusPlus(model=model, target_layers=target_layers) as cam_pp:
            cam_pp_map = cam_pp(input_tensor=batch, targets=targets)[0]
        overlay_pp = show_cam_on_image(face_float, cam_pp_map, use_rgb=True)
    return overlay, overlay_pp


def lime_overlays(model, device, face_rgb, num_samples: int):
    """LIME superpixels: fitur pendukung (positif) dan positif+negatif."""
    import cv2
    import torch
    import torch.nn.functional as F
    from lime import lime_image
    from skimage.segmentation import mark_boundaries

    face_224 = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)

    def batch_predict(images_np):
        probs = []
        with torch.no_grad():
            for start in range(0, len(images_np), 32):
                batch = torch.stack(
                    [preprocess(im.astype(np.uint8)) for im in images_np[start:start + 32]]
                ).to(device)
                probs.append(F.softmax(model(batch), dim=1).cpu().numpy())
        return np.vstack(probs)

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        face_224, batch_predict, top_labels=1, hide_color=0,
        num_samples=int(num_samples), random_seed=42,
    )
    top_label = int(explanation.top_labels[0])
    temp_pos, mask_pos = explanation.get_image_and_mask(
        top_label, positive_only=True, num_features=5, hide_rest=False)
    temp_both, mask_both = explanation.get_image_and_mask(
        top_label, positive_only=False, num_features=6, hide_rest=False)
    img_pos = (mark_boundaries(temp_pos / 255.0, mask_pos) * 255).astype(np.uint8)
    img_both = (mark_boundaries(temp_both / 255.0, mask_both) * 255).astype(np.uint8)
    return img_pos, img_both, top_label


def annotate(image_rgb, faces):
    """Gambar kotak + label emosi pada gambar asli."""
    img = Image.fromarray(image_rgb.copy())
    draw = ImageDraw.Draw(img)
    h, w = image_rgb.shape[:2]
    thickness = max(2, int(min(h, w) / 180))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=max(16, int(min(h, w) / 28)))
    except Exception:
        font = ImageFont.load_default()
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face["box_padded"]
        color = (29, 78, 216) if i == 0 else (16, 185, 129)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
        label = f"{face['label']}: {face['confidence']:.1f}%"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(th + 10, y1 - 6)
        draw.rectangle([x1, ty - th - 10, x1 + tw + 14, ty + 2], fill=color)
        draw.text((x1 + 7, ty - th - 5), label, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def analyze(image_rgb, settings):
    """Pipeline lengkap: deteksi -> prediksi tiap wajah -> Grad-CAM wajah terpilih."""
    model, mtcnn, device, meta = get_model()
    names = meta["display_names"]
    h, w = image_rgb.shape[:2]
    started = time.time()

    boxes = detect_faces(mtcnn, image_rgb) if settings["detect"] else []
    detected = len(boxes) > 0
    if not detected:
        boxes = [(0, 0, w, h)]  # foto close-up: proses gambar penuh

    faces = []
    for x1, y1, x2, y2 in boxes:
        pad_x = int((x2 - x1) * settings["padding"])
        pad_y = int((y2 - y1) * settings["padding"])
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = image_rgb[cy1:cy2, cx1:cx2]
        tensor = preprocess(crop)
        probs = predict_probs(model, device, tensor, settings["tta"])
        pred = int(np.argmax(probs))
        faces.append(
            {
                "box": (x1, y1, x2, y2),
                "box_padded": (cx1, cy1, cx2, cy2),
                "crop": crop,
                "tensor": tensor,
                "probs": probs,
                "pred_idx": pred,
                "label": names[pred],
                "confidence": float(probs[pred] * 100),
            }
        )

    return {
        "faces": faces,
        "detected": detected,
        "annotated": annotate(image_rgb, faces),
        "names": names,
        "meta": meta,
        "elapsed": time.time() - started,
    }


def png_bytes(array_rgb) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array_rgb).save(buf, format="PNG")
    return buf.getvalue()


def prob_bars(names, probs, pred_idx):
    rows = []
    for i in np.argsort(probs)[::-1]:
        name = names[i]
        pct = float(probs[i] * 100)
        color = CLASS_COLORS.get(name, "#1D4ED8") if i == pred_idx else "#94A3B8"
        rows.append(
            f'<div class="prob-row"><span class="prob-name">{EMOJI.get(name, "")} '
            f'{name}</span><div class="prob-track"><div class="prob-fill" '
            f'style="width:{max(pct, 0.6):.1f}%;background:{color}"></div></div>'
            f'<span class="prob-val">{pct:.1f}%</span></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    use_detect = st.toggle("Deteksi wajah (MTCNN)", value=True,
                           help="Matikan bila foto sudah close-up wajah penuh.")
    use_tta = st.toggle("6-View Test-Time Augmentation", value=True,
                        help="Rata-rata 6 view (original, flip, zoom 92% & 86%). "
                             "Di notebook menaikkan akurasi 88,04% → 88,59%.")
    use_gradcam = st.toggle("Grad-CAM", value=True)
    use_gradcam_pp = st.toggle("Grad-CAM++", value=True, disabled=not use_gradcam)
    padding = st.slider("Padding crop wajah", 0.0, 0.30, 0.10, 0.05,
                        format="%.2f", help="Ruang tambahan di sekitar kotak wajah.")
    lime_samples = st.slider("Sampel LIME", 200, 1000, 400, 100,
                             help="Makin banyak makin stabil, tapi makin lama.")

    st.divider()
    st.subheader("🧠 Model")
    if MODEL_PATH.exists():
        st.success(f"Model tersedia lokal ({MODEL_PATH.stat().st_size / 1e6:.0f} MB)")
    else:
        st.info("Model belum ada lokal — akan diunduh otomatis dari Google Drive "
                "saat analisis pertama.")
    manual = st.file_uploader("…atau unggah file model (.pth) manual", type=["pth"])
    if manual is not None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_PATH.write_bytes(manual.getbuffer())
        st.success("Model manual tersimpan. Silakan analisis gambar.")
    st.caption("FaceNet InceptionResnetV1 · pretrained VGGFace2 · "
               "fine-tuning RAF-DB · input 224×224 RGB")

    st.divider()
    st.subheader("👥 Kelompok 3 — 2023F")
    for nama, nim in ANGGOTA:
        st.markdown(f"- {nama}  \n  <span class='small-note'>{nim}</span>",
                    unsafe_allow_html=True)
    st.caption("D4 Manajemen Informatika · Fakultas Vokasi · "
               "Universitas Negeri Surabaya")

settings = {
    "detect": use_detect,
    "tta": use_tta,
    "gradcam": use_gradcam,
    "gradcam_pp": use_gradcam_pp and use_gradcam,
    "padding": float(padding),
}

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="kicker">Final Project · Explainable AI (XAI) · Kelompok 3 — 2023F</div>
      <h1>Klasifikasi Ekspresi Wajah Menggunakan FaceNet dengan Pendekatan
          Transfer Learning dan Explainable AI</h1>
      <p>Unggah foto atau ambil dari kamera. Wajah dideteksi dengan MTCNN, ekspresinya
         diklasifikasikan FaceNet (InceptionResnetV1, pretrained VGGFace2) yang di-fine-tune
         pada dataset RAF-DB, lalu alasan keputusan model divisualkan dengan
         Grad-CAM, Grad-CAM++, dan LIME.</p>
      <div class="badges">
        <span class="badge">7 kelas emosi</span>
        <span class="badge">RAF-DB · 15.339 gambar</span>
        <span class="badge">Test Accuracy 88,59% (TTA)</span>
        <span class="badge">Macro F1 82,51%</span>
        <span class="badge">MTCNN + Grad-CAM + LIME</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_prediksi, tab_model, tab_dataset = st.tabs(
    ["🔍 Prediksi & Explainable AI", "🧠 Tentang Model & Evaluasi", "🗂️ Dataset RAF-DB"])

# ----------------------------------------------------------------------------
# Tab 1 — Prediksi
# ----------------------------------------------------------------------------
with tab_prediksi:
    sumber = st.radio("Sumber gambar", ["📁 Unggah gambar", "📷 Kamera"],
                      horizontal=True, label_visibility="collapsed")
    image_bytes = None
    source_name = "gambar"
    if sumber.startswith("📁"):
        uploaded = st.file_uploader(
            "Unggah foto wajah (JPG / PNG) — boleh lebih dari satu wajah",
            type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            source_name = uploaded.name
    else:
        shot = st.camera_input("Ambil foto wajah dari kamera")
        if shot is not None:
            image_bytes = shot.getvalue()
            source_name = "kamera"

    if image_bytes is None:
        st.info("👆 Unggah foto atau ambil dari kamera untuk mulai. "
                "Tips: wajah menghadap kamera, pencahayaan cukup, dan tidak tertutup "
                "masker/kacamata hitam agar deteksi MTCNN dan prediksi lebih akurat.")
        cols = st.columns(7)
        for col, name in zip(cols, DISPLAY_NAMES):
            col.markdown(
                f"<div style='text-align:center;font-size:2rem'>{EMOJI[name]}</div>"
                f"<div style='text-align:center;font-weight:600'>{name}</div>"
                f"<div style='text-align:center' class='small-note'>{DISPLAY_ID[name]}</div>",
                unsafe_allow_html=True)
    else:
        # Hasil di-cache per (gambar + pengaturan) supaya ganti tab / klik LIME
        # tidak mengulang inferensi dari nol.
        cache_key = hashlib.md5(
            image_bytes + repr(sorted(settings.items())).encode()).hexdigest()
        if st.session_state.get("cache_key") != cache_key:
            image_rgb = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
            try:
                with st.spinner("Mendeteksi wajah & menjalankan FaceNet…"):
                    st.session_state["result"] = analyze(image_rgb, settings)
                    st.session_state["image_rgb"] = image_rgb
                    st.session_state["cache_key"] = cache_key
                    st.session_state.pop("lime", None)
            except Exception as exc:  # tampilkan penyebabnya, jangan crash diam-diam
                st.error(f"Analisis gagal: {exc}")
                st.stop()

        result = st.session_state["result"]
        faces, names = result["faces"], result["names"]

        if result["detected"]:
            st.success(f"✅ {len(faces)} wajah terdeteksi via MTCNN · "
                       f"inferensi {result['elapsed']:.1f} detik · "
                       f"device: {result['meta']['device'].upper()}")
        else:
            st.warning("Tidak ada wajah yang terdeteksi MTCNN/Haar — gambar diproses "
                       "penuh sebagai close-up wajah. Bila ini foto grup, coba foto "
                       "yang lebih terang atau wajah lebih besar di frame.")

        if len(faces) > 1:
            pilihan = st.selectbox(
                "Wajah yang ditampilkan detail & XAI-nya (terbesar = Wajah 1)",
                range(len(faces)),
                format_func=lambda i: f"Wajah {i + 1} — {faces[i]['label']} "
                                      f"({faces[i]['confidence']:.1f}%)")
        else:
            pilihan = 0
        face = faces[pilihan]
        label, conf = face["label"], face["confidence"]
        order = np.argsort(face["probs"])[::-1]
        runner_up = names[order[1]]
        margin = conf - float(face["probs"][order[1]] * 100)

        col_img, col_pred = st.columns([1.15, 1])
        with col_img:
            st.image(result["annotated"], caption=f"Hasil deteksi — {source_name}",
                     width="stretch")
        with col_pred:
            st.markdown(
                f"""
                <div class="pred-card" style="background:linear-gradient(135deg,
                     {CLASS_COLORS.get(label, '#1D4ED8')}, #0B1F4A)">
                  <div class="emoji">{EMOJI.get(label, '🙂')}</div>
                  <div class="label">{label}</div>
                  <div class="sub">{DISPLAY_ID.get(label, '')} · Wajah {pilihan + 1}</div>
                  <div class="conf">Confidence {conf:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True)
            st.markdown("**Probabilitas 7 emosi**")
            prob_bars(names, face["probs"], face["pred_idx"])
            if conf >= 80:
                yakin = "sangat yakin"
            elif conf >= 55:
                yakin = "cukup yakin"
            else:
                yakin = "kurang yakin — ekspresi bisa ambigu atau mirip kelas lain"
            st.caption(f"Model {yakin}. Kelas terdekat berikutnya adalah "
                       f"**{runner_up}** ({face['probs'][order[1]] * 100:.1f}%), "
                       f"selisih margin {margin:.1f} poin persen.")

        if len(faces) > 1:
            st.markdown("#### Semua wajah terdeteksi")
            st.dataframe(
                pd.DataFrame([
                    {"Wajah": i + 1, "Prediksi": f["label"],
                     "Arti": DISPLAY_ID.get(f["label"], ""),
                     "Confidence (%)": round(f["confidence"], 1)}
                    for i, f in enumerate(faces)]),
                hide_index=True, width="stretch")

        # ---------------- Explainable AI ----------------
        st.markdown("---")
        st.markdown("### 🔎 Explainable AI — Kenapa model memutuskan begitu?")
        st.caption("Area merah/kuning pada Grad-CAM adalah bagian wajah yang paling "
                   "berpengaruh terhadap keputusan model untuk kelas terprediksi.")

        xai_cols = st.columns(1 + int(settings["gradcam"]) + int(settings["gradcam_pp"]))
        crop_224 = np.asarray(Image.fromarray(face["crop"]).resize((IMG_SIZE, IMG_SIZE)))
        xai_cols[0].image(crop_224, caption="Crop wajah (MTCNN) · 224×224 RGB",
                          width="stretch")

        if settings["gradcam"]:
            cam_key = (cache_key, pilihan)
            if st.session_state.get("cam_key") != cam_key:
                model, _mtcnn, device, _meta = get_model()
                with st.spinner("Menghitung Grad-CAM…"):
                    overlay, overlay_pp = gradcam_overlays(
                        model, device, face["tensor"], face["crop"],
                        face["pred_idx"], settings["gradcam_pp"])
                st.session_state["cam"] = (overlay, overlay_pp)
                st.session_state["cam_key"] = cam_key
            overlay, overlay_pp = st.session_state["cam"]
            xai_cols[1].image(overlay, caption=f"Grad-CAM → {label} ({conf:.1f}%)",
                              width="stretch")
            if settings["gradcam_pp"] and overlay_pp is not None:
                xai_cols[2].image(overlay_pp, caption="Grad-CAM++ · fokus fitur wajah",
                                  width="stretch")
        else:
            overlay = overlay_pp = None
            st.info("Grad-CAM dimatikan di sidebar.")

        st.markdown("#### LIME (Local Interpretable Model-Agnostic Explanations)")
        st.caption("LIME menutupi superpixel secara acak lalu melihat perubahan prediksi, "
                   "sehingga terlihat wilayah wajah yang mendukung (hijau) atau menentang "
                   "(merah) kelas terprediksi. Proses ini lebih lama dari Grad-CAM.")
        if st.button(f"▶️ Hitung LIME ({lime_samples} sampel) untuk Wajah {pilihan + 1}"):
            model, _mtcnn, device, _meta = get_model()
            with st.spinner(f"Menghitung LIME ({lime_samples} sampel)…"):
                st.session_state["lime"] = lime_overlays(
                    model, device, face["crop"], lime_samples)
                st.session_state["lime_for"] = (cache_key, pilihan)
        if st.session_state.get("lime_for") == (cache_key, pilihan) \
                and "lime" in st.session_state:
            img_pos, img_both, lime_label = st.session_state["lime"]
            lc1, lc2 = st.columns(2)
            lc1.image(img_pos, caption=f"LIME top-5 fitur pendukung → {names[lime_label]}",
                      width="stretch")
            lc2.image(img_both, caption="LIME positif (hijau) & negatif (merah)",
                      width="stretch")

        # ---------------- Unduh hasil ----------------
        st.markdown("---")
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Gambar beranotasi (PNG)",
                           png_bytes(result["annotated"]),
                           file_name="hasil_deteksi_emosi.png", mime="image/png")
        if overlay is not None:
            d2.download_button("⬇️ Grad-CAM (PNG)", png_bytes(overlay),
                               file_name="gradcam_emosi.png", mime="image/png")
        prob_df = pd.DataFrame({
            "Emosi": names,
            "Arti": [DISPLAY_ID.get(n, "") for n in names],
            "Probabilitas (%)": np.round(face["probs"] * 100, 2),
        }).sort_values("Probabilitas (%)", ascending=False)
        d3.download_button("⬇️ Probabilitas (CSV)",
                           prob_df.to_csv(index=False).encode(),
                           file_name="probabilitas_emosi.csv", mime="text/csv")

# ----------------------------------------------------------------------------
# Tab 2 — Tentang model & evaluasi
# ----------------------------------------------------------------------------
with tab_model:
    st.markdown("### Arsitektur & pipeline")
    steps = [
        ("1 · Deteksi wajah", "MTCNN (`keep_all=True`, ambang 0,85) menemukan semua "
                              "wajah; Haar Cascade menjadi cadangan."),
        ("2 · Preprocessing", "Crop wajah + padding 10%, resize 224×224 RGB, "
                              "standarisasi FaceNet memetakan piksel [0,1] → [-1,1]."),
        ("3 · Transfer learning", "FaceNet InceptionResnetV1 pretrained VGGFace2 "
                                  "(3,31 juta gambar wajah), di-fine-tune dua tahap "
                                  "pada RAF-DB: head warmup 3 epoch lalu full "
                                  "fine-tuning 22 epoch (Mixup/CutMix, EMA 0,997)."),
        ("4 · Klasifikasi + TTA", "Head klasifikasi 7 emosi; inferensi memakai "
                                  "6-View TTA (original, flip, zoom 92% & 86%)."),
        ("5 · Explainable AI", "Grad-CAM & Grad-CAM++ pada layer `block8`, "
                               "ditambah LIME superpixels sebagai penjelasan lokal."),
    ]
    cols = st.columns(len(steps))
    for col, (title, body) in zip(cols, steps):
        col.markdown(f"<div class='step-card'><b>{title}</b><br>{body}</div>",
                     unsafe_allow_html=True)

    st.markdown("### Hasil evaluasi (test set resmi RAF-DB · 3.068 gambar)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Val Accuracy", f"{METRICS['best_val_acc']:.2f}%",
              help="Epoch 21 (EMA)")
    m2.metric("Test Accuracy (single)", f"{METRICS['acc_single']:.2f}%")
    m3.metric("Test Accuracy (6-View TTA)", f"{METRICS['acc_tta']:.2f}%",
              delta=f"+{METRICS['acc_tta'] - METRICS['acc_single']:.2f}%")
    m4.metric("Macro F1 (TTA)", f"{METRICS['macro_f1_tta']:.2f}%",
              help=f"Weighted F1 {METRICS['weighted_f1_tta']:.2f}%")
    st.dataframe(
        CLASS_REPORT, hide_index=True, width="stretch",
        column_config={
            "Precision": st.column_config.NumberColumn(format="%.4f"),
            "Recall": st.column_config.NumberColumn(format="%.4f"),
            "F1-Score": st.column_config.NumberColumn(format="%.4f"),
        })
    st.caption("Kelas terkuat adalah Happy (F1 0,9505); Fear dan Disgust paling sulit "
               "karena jumlah datanya paling sedikit dan ekspresinya mirip Surprise/Angry. "
               "Angka di atas adalah hasil evaluasi di notebook final project.")
    st.markdown(
        "**Cara membaca XAI:** Grad-CAM menunjukkan wilayah wajah yang paling "
        "mendorong skor kelas terprediksi — idealnya berpusat pada mata, alis, dan mulut. "
        "Grad-CAM++ memberi bobot piksel yang lebih tajam untuk fitur kecil. LIME "
        "melengkapi dari sisi lokal: superpixel hijau mendukung prediksi, merah "
        "menentangnya. Ketiganya adalah penjelasan *post-hoc*, bukan bukti sebab-akibat.")

# ----------------------------------------------------------------------------
# Tab 3 — Dataset
# ----------------------------------------------------------------------------
with tab_dataset:
    st.markdown("### Dataset RAF-DB (Real-world Affective Faces Database)")
    st.markdown("15.339 gambar wajah RGB 100×100 dari dunia nyata, terbagi menjadi "
                "12.271 data train dan 3.068 data test resmi. Training memakai split "
                "stratified 90% train / 10% validation dari data train, sedangkan test "
                "set resmi tetap murni untuk evaluasi akhir.")
    st.dataframe(DATASET_DIST, hide_index=True, width="stretch")
    chart_df = DATASET_DIST.set_index("Emosi")[["Train", "Test"]]
    st.bar_chart(chart_df, color=["#1D4ED8", "#60A5FA"])
    st.caption("Distribusi kelas tidak seimbang — Happy mendominasi (5.957 gambar) "
               "sementara Fear hanya 355 gambar. Ketidakseimbangan ini ikut menjelaskan "
               "recall Fear/Disgust yang lebih rendah pada laporan evaluasi.")
    cols = st.columns(7)
    for col, name in zip(cols, DISPLAY_NAMES):
        total = int(DATASET_DIST.loc[DATASET_DIST["Emosi"] == name, "Total"].iloc[0])
        col.markdown(
            f"<div style='text-align:center;font-size:2rem'>{EMOJI[name]}</div>"
            f"<div style='text-align:center;font-weight:600'>{name}</div>"
            f"<div style='text-align:center' class='small-note'>{total:,} gambar</div>"
            .replace(",", "."),
            unsafe_allow_html=True)

st.markdown("---")
st.caption("Final Project Explainable AI — Kelompok 3 (2023F) · D4 Manajemen Informatika, "
           "Fakultas Vokasi, Universitas Negeri Surabaya · FaceNet (InceptionResnetV1, "
           "VGGFace2) + Transfer Learning + Grad-CAM/Grad-CAM++/LIME pada RAF-DB.")
