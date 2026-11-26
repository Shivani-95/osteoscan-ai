"""
OsteoScan AI — Medical Imaging Intelligence
Streamlit research prototype with DenseNet121 classification and Grad-CAM.
"""

import os
import io
import html
import warnings

import streamlit as st

warnings.filterwarnings("ignore")

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="OsteoScan AI | Medical Imaging Intelligence",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. DEPENDENCY IMPORTS
# ============================================================

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    from PIL import Image, ImageOps
    from torchvision import models, transforms
except ImportError as err:
    st.error(
        f"Missing core dependency: `{getattr(err, 'name', 'unknown')}`. "
        "Run: `pip install -r requirements.txt`"
    )
    st.stop()

PYDICOM_IMPORT_ERROR = None
try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut

    HAS_PYDICOM = True
except Exception as err:
    HAS_PYDICOM = False
    pydicom = None
    apply_modality_lut = None
    apply_voi_lut = None
    PYDICOM_IMPORT_ERROR = f"{type(err).__name__}: {err}"

CV2_IMPORT_ERROR = None
try:
    import cv2

    HAS_CV2 = True
except Exception as err:
    HAS_CV2 = False
    cv2 = None
    CV2_IMPORT_ERROR = f"{type(err).__name__}: {err}"

GRADCAM_IMPORT_ERROR = None
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    HAS_GRADCAM = True
except Exception as err:
    HAS_GRADCAM = False
    GradCAM = None
    show_cam_on_image = None
    GRADCAM_IMPORT_ERROR = f"{type(err).__name__}: {err}"

# ============================================================
# 3. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_lumos_densenet.pth")
CLASS_NAMES = ["Normal", "Osteopenia", "Osteoporosis"]
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_DETAILS = {
    "Normal": {
        "color": "#059669",
        "banner_bg": "#dcfce7",
        "banner_border": "#86efac",
        "description": "Normal bone density research category.",
    },
    "Osteopenia": {
        "color": "#d97706",
        "banner_bg": "#fef3c7",
        "banner_border": "#fcd34d",
        "description": "Low bone density (Osteopenia) research category.",
    },
    "Osteoporosis": {
        "color": "#dc2626",
        "banner_bg": "#fee2e2",
        "banner_border": "#fca5a5",
        "description": "High-risk bone density (Osteoporosis) research category.",
    },
}

# ============================================================
# 4. FOREST / MINT CLINICAL DASHBOARD STYLES
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --bg-main: #edf5f1;
        --card-bg: #ffffff;
        --mint-soft: #e6f4ee;
        --mint-border: #9fd3be;
        --forest-950: #062922;
        --forest-900: #093b30;
        --forest-800: #0d5243;
        --forest-700: #116b57;
        --emerald: #10b981;
        --ink: #0f2922;
        --muted: #4b6b61;
        --line: #cfe3da;
    }

    [data-testid="stDeployButton"] {
        display: none !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    html, .stApp {
        background:
            radial-gradient(circle at 85% 8%, rgba(16, 185, 129, 0.12), transparent 36%),
            var(--bg-main) !important;
        color: var(--ink);
        font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    }

    .block-container {
        max-width: 1320px;
        padding-top: 2.5rem !important;
        padding-bottom: 2.2rem;
    }

    /* Deep Forest Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #093b30 0%, #05241d 100%) !important;
        border-right: 1px solid #135c4b !important;
    }

    section[data-testid="stSidebar"] * {
        color: #e6f4ee;
    }

    .sb-brand-box {
        text-align: center;
        padding: 4px 0 12px;
        border-bottom: 1px solid rgba(159, 211, 190, 0.22);
        margin-bottom: 12px;
    }

    .sb-ring {
        width: 64px;
        height: 64px;
        margin: 0 auto 8px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(16, 185, 129, 0.25), rgba(6, 41, 34, 0.9));
        border: 2px solid #34d399;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 28px;
        box-shadow: 0 0 18px rgba(16, 185, 129, 0.25);
    }

    .sb-title {
        font-size: 20px;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.15;
    }

    .sb-sub {
        font-size: 11px;
        color: #9fd3be;
        margin-top: 3px;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 6px;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] input[type="radio"] {
        accent-color: #10b981 !important;
        tint-color: #10b981 !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 8px 12px;
        margin: 0;
        color: #d1fae5 !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(16, 185, 129, 0.14);
        border-color: rgba(52, 211, 153, 0.35);
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, #10b981, #059669);
        color: #ffffff !important;
        font-weight: 700;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.28);
    }

    .sb-details-card {
        margin-top: 14px;
        padding: 13px 14px;
        border-radius: 12px;
        background: rgba(6, 41, 34, 0.72);
        border: 1px solid rgba(159, 211, 190, 0.28);
    }

    .sb-details-head {
        font-size: 13px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 10px;
        padding-bottom: 6px;
        border-bottom: 1px solid rgba(159, 211, 190, 0.18);
    }

    .sb-line {
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        padding: 5px 0;
    }

    .sb-line span {
        color: #a7f3d0;
    }

    .sb-line strong {
        color: #ffffff;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }

    .sb-tagline-box {
        margin-top: 14px;
        padding: 11px 12px;
        border-radius: 12px;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.32);
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 11px;
        font-weight: 700;
        color: #d1fae5;
        line-height: 1.35;
    }

    /* Top Header Banner */
    .top-hero {
        background: linear-gradient(95deg, #d7efe5 0%, #c4e6d8 48%, #145346 100%);
        border: 1px solid var(--mint-border);
        border-radius: 16px;
        padding: 14px 22px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        box-shadow: 0 4px 14px rgba(9, 59, 48, 0.08);
    }

    .top-hero-left {
        display: flex;
        align-items: center;
        gap: 14px;
    }

    .top-hero-icon {
        width: 50px;
        height: 50px;
        border-radius: 50%;
        background: linear-gradient(135deg, #0d5243, #10b981);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 23px;
        border: 2px solid #ffffff;
        flex-shrink: 0;
    }

    .top-hero-title {
        font-size: 28px;
        font-weight: 800;
        color: #092c24;
        margin: 0;
        line-height: 1.15;
    }

    .top-hero-sub {
        font-size: 13px;
        color: #1f4d41;
        margin: 3px 0 0;
    }

    .ready-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 7px 14px;
        border-radius: 999px;
        background: #ecfdf5;
        border: 1px solid #6ee7b7;
        color: #065f46;
        font-size: 12px;
        font-weight: 800;
        white-space: nowrap;
    }

    .ready-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10b981;
    }

    /* Sectioned Cards with Dark Forest Header Bar */
    .dash-card {
        background: var(--card-bg);
        border: 1px solid var(--line);
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(9, 59, 48, 0.06);
    }

    .dash-card-bar {
        background: linear-gradient(90deg, #093b30 0%, #116b57 100%);
        color: #ffffff;
        padding: 10px 16px;
        font-size: 14px;
        font-weight: 800;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
    }

    .bar-chip {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.35);
        color: #ecfdf5;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        white-space: nowrap;
    }

    .dash-card-body {
        padding: 16px;
    }

    /* Upload Dropzone Card */
    .upload-shell {
        background: linear-gradient(180deg, #effaf5 0%, #e3f4ec 100%);
        border: 1.5px dashed #34a889;
        border-radius: 15px;
        padding: 14px 16px 12px;
        box-shadow: 0 4px 14px rgba(9, 59, 48, 0.06);
    }

    .upload-heading {
        text-align: center;
        font-size: 18px;
        font-weight: 800;
        color: #092c24;
        margin: 2px 0 2px;
    }

    .upload-sub {
        text-align: center;
        font-size: 12px;
        color: var(--muted);
        margin: 0 0 10px;
    }

    .upload-foot-note {
        text-align: center;
        font-size: 11px;
        color: var(--muted);
        margin-top: 8px;
    }

    div[data-testid="stFileUploader"] {
        background: transparent;
        border: none;
        padding: 0;
    }

    div[data-testid="stFileUploader"] section {
        background: #ffffff;
        border: 1px solid #b7dfd0;
        border-radius: 11px;
    }

    /* Predicted Class Highlight Box */
    .pred-banner {
        border-radius: 11px;
        padding: 12px 14px;
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 14px;
    }

    .pred-check {
        width: 34px;
        height: 34px;
        border-radius: 50%;
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
        font-weight: 800;
        flex-shrink: 0;
    }

    .pred-kicker {
        font-size: 11px;
        font-weight: 700;
        color: var(--muted);
    }

    .pred-val {
        font-size: 22px;
        font-weight: 800;
        line-height: 1.15;
    }

    /* Probability Bars */
    .p-row {
        margin-bottom: 10px;
    }

    .p-row:last-of-type {
        margin-bottom: 0;
    }

    .p-label-line {
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        margin-bottom: 4px;
    }

    .p-label-line span:first-child {
        font-weight: 700;
        color: var(--ink);
    }

    .p-label-line span:last-child {
        font-weight: 800;
        color: var(--ink);
        font-variant-numeric: tabular-nums;
    }

    .p-track {
        width: 100%;
        height: 8px;
        border-radius: 999px;
        background: #e2ede8;
        overflow: hidden;
    }

    .p-fill {
        height: 100%;
        border-radius: 999px;
    }

    .top-conf-bar {
        margin-top: 12px;
        padding-top: 10px;
        border-top: 1px solid var(--line);
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 12px;
        font-weight: 700;
        color: var(--ink);
    }

    /* Model Workflow Timeline */
    .wf-step {
        display: flex;
        align-items: flex-start;
        gap: 12px;
        padding: 9px 0;
        border-bottom: 1px solid #eef5f1;
    }

    .wf-step:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }

    .wf-num {
        width: 24px;
        height: 24px;
        border-radius: 50%;
        background: #0d5243;
        color: #ffffff;
        font-size: 11px;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 1px;
    }

    .wf-title {
        font-size: 13px;
        font-weight: 800;
        color: var(--ink);
    }

    .wf-desc {
        font-size: 11px;
        color: var(--muted);
    }

    /* Imaging Results Slot Cards */
    .img-slot-card {
        background: #f8fcfa;
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 12px;
    }

    .img-sub-label {
        font-size: 12px;
        font-weight: 800;
        color: var(--ink);
        margin-bottom: 8px;
    }

    .slot-placeholder {
        height: 120px;
        border-radius: 10px;
        background: #eff7f3;
        border: 1px dashed #b7dfd0;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 12px;
        font-size: 12px;
        color: var(--muted);
    }

    /* Bottom Prototype Strip */
    .proto-strip {
        margin-top: 16px;
        background: linear-gradient(90deg, #d7efe5 0%, #c8e8da 100%);
        border: 1px solid var(--mint-border);
        border-radius: 12px;
        padding: 11px 16px;
        font-size: 12px;
        color: #092c24;
    }

    .stButton > button {
        background: linear-gradient(90deg, #093b30, #116b57);
        color: #ffffff;
        border: none;
        border-radius: 9px;
        font-weight: 700;
        font-size: 12px;
        margin-top: 8px;
    }

    .stButton > button:hover {
        background: #062922;
        color: #ffffff;
    }

    .stImage img {
        border-radius: 10px;
        max-height: 250px;
        width: 100%;
        object-fit: contain;
        background: #f3f9f6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 5. IMAGE TRANSFORM & MODEL LOADER
# ============================================================

transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def safe_torch_load(path: str, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)
    except Exception as err:
        warnings.warn(
            f"weights_only load failed ({type(err).__name__}: {err}). "
            "Falling back to full pickle load; only use trusted checkpoints.",
            RuntimeWarning,
        )
        return torch.load(path, map_location=device, weights_only=False)


@st.cache_resource(show_spinner="Loading DenseNet121 model...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, len(CLASS_NAMES))

    checkpoint = safe_torch_load(MODEL_PATH, DEVICE)
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

    if isinstance(checkpoint, dict) and checkpoint and all(
        k.startswith("module.") for k in checkpoint.keys()
    ):
        checkpoint = {k.replace("module.", "", 1): v for k, v in checkpoint.items()}

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()
    return model


# ============================================================
# 6. IMAGE & DICOM PROCESSING
# ============================================================


def normalize_to_uint8(image_array) -> np.ndarray:
    arr = np.squeeze(np.asarray(image_array))
    if arr.ndim != 2:
        raise ValueError("Expected a 2D grayscale image.")
    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    low = float(np.percentile(arr, 1))
    high = float(np.percentile(arr, 99))
    if high <= low:
        raise ValueError("Invalid image intensity range.")
    arr = np.clip(arr, low, high)
    arr = (arr - low) / (high - low) * 255.0
    return arr.astype(np.uint8)


def looks_like_dicom(file_bytes: bytes, filename: str) -> bool:
    if os.path.splitext(filename)[1].lower() == ".dcm":
        return True
    return len(file_bytes) >= 132 and file_bytes[128:132] == b"DICM"


def process_dicom(file_bytes: bytes) -> np.ndarray:
    if not HAS_PYDICOM:
        raise ValueError("DICOM file detected but `pydicom` is not installed.")

    ds = pydicom.dcmread(io.BytesIO(file_bytes))
    if not hasattr(ds, "PixelData"):
        raise ValueError("DICOM file does not contain pixel data.")

    pixel_array = ds.pixel_array
    if pixel_array.ndim == 4:
        pixel_array = pixel_array[0]
    elif pixel_array.ndim == 3:
        last_dim = pixel_array.shape[-1]
        if last_dim not in (1, 3, 4):
            pixel_array = pixel_array[0]
        elif last_dim == 1:
            pixel_array = pixel_array[:, :, 0]

    try:
        pixel_array = apply_modality_lut(pixel_array, ds)
    except Exception:
        pass

    try:
        if hasattr(ds, "WindowCenter") or hasattr(ds, "VOILUTSequence"):
            pixel_array = apply_voi_lut(pixel_array, ds)
    except Exception:
        pass

    if pixel_array.ndim == 3 and pixel_array.shape[-1] in (3, 4):
        if pixel_array.shape[-1] == 4:
            pixel_array = pixel_array[:, :, :3]
        rgb = np.asarray(pixel_array, dtype=np.float32)
        rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
        low, high = np.percentile(rgb, 1), np.percentile(rgb, 99)
        if high <= low:
            raise ValueError("Invalid RGB DICOM intensity range.")
        rgb = np.clip(rgb, low, high)
        rgb = ((rgb - low) / (high - low) * 255).astype(np.uint8)
        gray = Image.fromarray(rgb).convert("L")
        return normalize_to_uint8(np.array(gray))

    img_array = normalize_to_uint8(pixel_array)
    photometric = getattr(ds, "PhotometricInterpretation", "").upper()
    if photometric == "MONOCHROME1":
        img_array = 255 - img_array
    return img_array


def process_bytes(file_bytes: bytes, filename: str):
    if looks_like_dicom(file_bytes, filename):
        img_array = process_dicom(file_bytes)
    else:
        image = Image.open(io.BytesIO(file_bytes))
        image = ImageOps.exif_transpose(image).convert("L")
        img_array = normalize_to_uint8(np.array(image))

    if img_array is None or img_array.size == 0:
        raise ValueError("Unable to process the uploaded image.")

    return img_array, Image.fromarray(img_array).convert("RGB")


# ============================================================
# 7. INFERENCE & GRAD-CAM
# ============================================================


def predict(model, image_array):
    img_tensor = transform(image_array).unsqueeze(0).to(DEVICE)
    cam_image = None
    cam_error = None

    if HAS_CV2 and HAS_GRADCAM:
        try:
            target_layers = [model.features[-1]]
            with GradCAM(model=model, target_layers=target_layers) as cam:
                grayscale_cam = cam(input_tensor=img_tensor, targets=None)
                outputs = cam.outputs

            probabilities = F.softmax(outputs, dim=1)[0]
            pred_idx = int(torch.argmax(probabilities).item())
            pred_class = CLASS_NAMES[pred_idx]
            confidence = float(probabilities[pred_idx].item())
            all_probs = probabilities.detach().cpu().numpy()

            grayscale_cam = grayscale_cam[0, :]
            rgb = cv2.resize(image_array, (IMAGE_SIZE, IMAGE_SIZE))
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
            cam_image = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)
            return pred_class, confidence, all_probs, cam_image, None
        except Exception as err:
            cam_error = f"{type(err).__name__}: {err}"
    else:
        missing = []
        if not HAS_CV2:
            missing.append("opencv-python-headless")
        if not HAS_GRADCAM:
            missing.append("grad-cam")
        cam_error = f"Grad-CAM unavailable ({', '.join(missing)})."

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]

    pred_idx = int(torch.argmax(probabilities).item())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probabilities[pred_idx].item())
    all_probs = probabilities.detach().cpu().numpy()
    return pred_class, confidence, all_probs, cam_image, cam_error


# ============================================================
# 8. SESSION STATE & HELPERS
# ============================================================

st.session_state.setdefault("upload_widget_version", 0)
st.session_state.setdefault("shared_upload", None)
st.session_state.setdefault("active_page", "AI Analysis")


def build_prob_bars(probs) -> str:
    html_parts = []
    for idx, cls_name in enumerate(CLASS_NAMES):
        pct = float(probs[idx]) * 100.0
        color = CLASS_DETAILS[cls_name]["color"]
        min_w = "min-width:5px;" if pct > 0.01 else ""
        html_parts.append(
            f'<div class="p-row"><div class="p-label-line"><span>{html.escape(cls_name)}</span><span>{pct:.1f}%</span></div><div class="p-track"><div class="p-fill" style="width:{pct:.2f}%;{min_w}background:{color};"></div></div></div>'
        )
    return "".join(html_parts)


def clear_upload() -> None:
    st.session_state["shared_upload"] = None
    st.session_state["upload_widget_version"] += 1


def go_to_analysis() -> None:
    st.session_state["active_page"] = "AI Analysis"


def sync_upload(uploaded_file) -> dict | None:
    if uploaded_file is not None:
        data = {"name": uploaded_file.name, "bytes": uploaded_file.getvalue()}
        st.session_state["shared_upload"] = data
        return data
    return st.session_state.get("shared_upload")


def uploader_key(prefix: str) -> str:
    return f"{prefix}_{st.session_state['upload_widget_version']}"


def render_workflow_card() -> None:
    st.markdown(
        '<div class="dash-card"><div class="dash-card-bar"><span>⚙️ Model Workflow</span></div><div class="dash-card-body"><div class="wf-step"><div class="wf-num">1</div><div><div class="wf-title">Normalize</div><div class="wf-desc">Preprocess and normalize the X-ray image</div></div></div><div class="wf-step"><div class="wf-num">2</div><div><div class="wf-title">Classify</div><div class="wf-desc">Predict bone density class with DenseNet121</div></div></div><div class="wf-step"><div class="wf-num">3</div><div><div class="wf-title">Explain</div><div class="wf-desc">Generate Grad-CAM visual heatmap</div></div></div></div></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 9. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        '<div class="sb-brand-box"><div class="sb-ring">🦴</div><div class="sb-title">OsteoScan AI</div><div class="sb-sub">Medical Imaging Intelligence</div></div>',
        unsafe_allow_html=True,
    )

    active_page = st.radio(
        "Navigation",
        ["AI Analysis", "Imaging Workspace", "Model Information"],
        key="active_page",
        label_visibility="collapsed",
        format_func=lambda v: {
            "AI Analysis": "🏠  AI Analysis",
            "Imaging Workspace": "🩻  Imaging Workspace",
            "Model Information": "ℹ️  Model Information",
        }[v],
    )

    st.markdown(
        f'<div class="sb-details-card"><div class="sb-details-head">💻 Model Details</div><div class="sb-line"><span>Model</span><strong>: DenseNet121</strong></div><div class="sb-line"><span>Input</span><strong>: 224 × 224</strong></div><div class="sb-line"><span>Classes</span><strong>: 3</strong></div><div class="sb-line"><span>Grad-CAM</span><strong>: Enabled</strong></div><div class="sb-line"><span>Device</span><strong>: {html.escape(str(DEVICE).upper())}</strong></div></div><div class="sb-tagline-box"><span>🛡️</span><span>Better Insights.<br/>Healthier Tomorrow.</span></div>',
        unsafe_allow_html=True,
    )

# ============================================================
# 10. TOP BANNER
# ============================================================

weights_ok = os.path.exists(MODEL_PATH)
status_label = "Model Ready" if weights_ok else "Weights Missing"

st.markdown(
    f'<div class="top-hero"><div class="top-hero-left"><div class="top-hero-icon">🦴</div><div><h1 class="top-hero-title">Osteoporosis Analysis</h1><p class="top-hero-sub">Lumbar spine X-ray classification with DenseNet121 and Grad-CAM</p></div></div><div class="ready-pill"><span class="ready-dot"></span><span>{html.escape(status_label)}</span></div></div>',
    unsafe_allow_html=True,
)

# ============================================================
# 11. MODEL INFORMATION PAGE
# ============================================================

if active_page == "Model Information":
    c1, c2, c3 = st.columns(3, gap="medium")
    for col, head, val, sub in [
        (c1, "Architecture", "DenseNet121", "Feature reuse convolutional network"),
        (c2, "Input Size", "224 × 224 × 3", "Normalized grayscale 3-channel tensor"),
        (c3, "Explainability", "Grad-CAM", "Final dense layer gradient attribution"),
    ]:
        with col:
            st.markdown(
                f'<div class="dash-card"><div class="dash-card-bar"><span>{html.escape(head)}</span></div><div class="dash-card-body"><div style="font-size:22px;font-weight:800;margin-bottom:4px;">{html.escape(val)}</div><div class="wf-desc">{html.escape(sub)}</div></div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    k1, k2, k3 = st.columns(3, gap="medium")
    for col, cls_name in zip([k1, k2, k3], CLASS_NAMES):
        det = CLASS_DETAILS[cls_name]
        with col:
            st.markdown(
                f'<div class="dash-card"><div class="dash-card-bar"><span>{html.escape(cls_name)}</span></div><div class="dash-card-body"><div style="font-size:18px;font-weight:800;color:{det["color"]};margin-bottom:4px;">{html.escape(cls_name)}</div><div class="wf-desc">{html.escape(det["description"])}</div></div></div>',
                unsafe_allow_html=True,
            )

# ============================================================
# 12. IMAGING WORKSPACE PAGE
# ============================================================

elif active_page == "Imaging Workspace":
    left_w, right_w = st.columns([1.2, 1], gap="medium")
    with left_w:
        st.markdown(
            '<div class="upload-shell"><div class="upload-heading">Upload Lumbar Spine X-ray</div><p class="upload-sub">Drag and drop DICOM, JPG, or PNG files</p></div>',
            unsafe_allow_html=True,
        )
        raw_up = st.file_uploader(
            "Upload Lumbar Spine X-ray",
            type=["dcm", "jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key=uploader_key("ws_up"),
        )
        active_up = sync_upload(raw_up)
        st.markdown(
            '<div class="upload-foot-note">Supported formats: DICOM, JPG, JPEG, PNG</div>',
            unsafe_allow_html=True,
        )
        if active_up is not None:
            st.button("Clear Uploaded Image", key="btn_clear_ws", on_click=clear_upload, use_container_width=True)

    with right_w:
        render_workflow_card()

    if active_up is not None:
        try:
            img_arr, img_disp = process_bytes(active_up["bytes"], active_up["name"])
            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            p_c, d_c = st.columns([1.1, 1], gap="medium")
            with p_c:
                with st.container(border=True):
                    st.markdown('<div class="img-sub-label">🖼️ Normalized Preview</div>', unsafe_allow_html=True)
                    st.image(img_disp, use_container_width=True)
            with d_c:
                st.markdown(
                    f'<div class="dash-card"><div class="dash-card-bar"><span>📄 File Metadata</span></div><div class="dash-card-body"><div class="sb-line"><span style="color:#4b6b61;">Filename</span><strong style="color:#0f2922;">{html.escape(active_up["name"])}</strong></div><div class="sb-line"><span style="color:#4b6b61;">Dimensions</span><strong style="color:#0f2922;">{img_arr.shape[1]} × {img_arr.shape[0]}</strong></div></div></div>',
                    unsafe_allow_html=True,
                )
                st.button("Continue to AI Analysis →", on_click=go_to_analysis, use_container_width=True)
        except Exception as err:
            st.error(f"Could not preview image: {err}")

# ============================================================
# 13. AI ANALYSIS PAGE (BENTO GRID MATCHING SCREENSHOT)
# ============================================================

else:
    row1_l, row1_r = st.columns([1.05, 1.15], gap="medium")

    with row1_l:
        st.markdown(
            '<div class="upload-shell"><div class="upload-heading">Upload Lumbar Spine X-ray</div><p class="upload-sub">Drag and drop DICOM, JPG, or PNG files</p></div>',
            unsafe_allow_html=True,
        )
        raw_up = st.file_uploader(
            "Upload Lumbar Spine X-ray",
            type=["dcm", "jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key=uploader_key("an_up"),
        )
        active_up = sync_upload(raw_up)
        st.markdown(
            '<div class="upload-foot-note">Supported formats: DICOM, JPG, JPEG, PNG</div>',
            unsafe_allow_html=True,
        )
        if active_up is not None:
            st.button("Clear Uploaded Image", key="btn_clear_an", on_click=clear_upload, use_container_width=True)

    analysis_payload = None
    if active_up is not None:
        try:
            model = load_model()
            img_arr, img_disp = process_bytes(active_up["bytes"], active_up["name"])
            pred_class, conf, probs, cam_img, cam_err = predict(model, img_arr)
            analysis_payload = (img_arr, img_disp, pred_class, conf, probs, cam_img, cam_err)
        except Exception as err:
            st.error(f"Analysis error: {err}")
            active_up = None

    with row1_r:
        if analysis_payload is None:
            st.markdown(
                '<div class="dash-card"><div class="dash-card-bar"><span>📊 Prediction Summary</span><span class="bar-chip">Confidence: --%</span></div><div class="dash-card-body"><div class="pred-banner" style="background:#e6f4ee;border:1px solid #9fd3be;"><div class="pred-check" style="background:#10b981;">✓</div><div><div class="pred-kicker">Predicted Class:</div><div class="pred-val" style="color:#065f46;">Awaiting X-Ray</div></div></div><div class="p-row"><div class="p-label-line"><span>Normal</span><span>--%</span></div><div class="p-track"><div class="p-fill" style="width:0%;background:#059669;"></div></div></div><div class="p-row"><div class="p-label-line"><span>Osteopenia</span><span>--%</span></div><div class="p-track"><div class="p-fill" style="width:0%;background:#d97706;"></div></div></div><div class="p-row"><div class="p-label-line"><span>Osteoporosis</span><span>--%</span></div><div class="p-track"><div class="p-fill" style="width:0%;background:#dc2626;"></div></div></div><div class="top-conf-bar"><span>🛡️ Top Confidence</span><span style="color:#059669;">--%</span></div></div></div>',
                unsafe_allow_html=True,
            )
        else:
            _, _, pred_class, conf, probs, _, _ = analysis_payload
            det = CLASS_DETAILS[pred_class]
            bars_html = build_prob_bars(probs)
            conf_pct = conf * 100.0
            st.markdown(
                f'<div class="dash-card"><div class="dash-card-bar"><span>📊 Prediction Summary</span><span class="bar-chip">Confidence: {conf_pct:.1f}%</span></div><div class="dash-card-body"><div class="pred-banner" style="background:{det["banner_bg"]};border:1px solid {det["banner_border"]};"><div class="pred-check" style="background:{det["color"]};">✓</div><div><div class="pred-kicker">Predicted Class:</div><div class="pred-val" style="color:{det["color"]};">{html.escape(pred_class)}</div></div></div>{bars_html}<div class="top-conf-bar"><span>🛡️ Top Confidence</span><span style="color:{det["color"]};">{conf_pct:.1f}%</span></div></div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    row2_l, row2_r = st.columns([1.25, 0.95], gap="medium")

    with row2_l:
        if analysis_payload is None:
            st.markdown(
                '<div class="dash-card"><div class="dash-card-bar"><span>🖼️ Imaging Results</span></div><div class="dash-card-body"><div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;"><div class="img-slot-card"><div class="img-sub-label">🖼️ Original X-ray</div><div class="slot-placeholder">Upload an X-ray scan to preview.</div></div><div class="img-slot-card"><div class="img-sub-label">🌈 Grad-CAM Heatmap</div><div class="slot-placeholder">Heatmap appears after inference.</div></div></div></div></div>',
                unsafe_allow_html=True,
            )
        else:
            _, img_disp, _, _, _, cam_img, cam_err = analysis_payload
            st.markdown(
                '<div class="dash-card"><div class="dash-card-bar"><span>🖼️ Imaging Results</span></div></div>',
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            v_left, v_right = st.columns(2, gap="medium")
            with v_left:
                with st.container(border=True):
                    st.markdown('<div class="img-sub-label">🖼️ Original X-ray</div>', unsafe_allow_html=True)
                    st.image(img_disp, use_container_width=True)
            with v_right:
                with st.container(border=True):
                    st.markdown('<div class="img-sub-label">🌈 Grad-CAM Heatmap</div>', unsafe_allow_html=True)
                    if cam_img is not None:
                        st.image(cam_img, use_container_width=True)
                    else:
                        st.info("Heatmap unavailable.")
                        if cam_err:
                            st.caption(cam_err)

    with row2_r:
        render_workflow_card()

# ============================================================
# 14. RESEARCH PROTOTYPE DISCLAIMER
# ============================================================

st.markdown(
    '<div class="proto-strip">💡 <strong>Research Prototype:</strong> OsteoScan AI is for research and educational use only. Not intended for clinical diagnosis or medical decision-making.</div>',
    unsafe_allow_html=True,
)