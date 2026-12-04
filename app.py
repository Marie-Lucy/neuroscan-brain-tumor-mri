import io
import random
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from gradcam import generar_gradcam

st.set_page_config(
    page_title="NeuroScan · Estudio MRI",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Iconos SVG vectoriales minimalistas (cero emojis) ---
SVG_MARK = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="url(#nsLogo)" '
    'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<defs><linearGradient id="nsLogo" x1="0" y1="0" x2="24" y2="24">'
    '<stop offset="0%" stop-color="#0EA5E9"/><stop offset="100%" stop-color="#E15B8D"/>'
    '</linearGradient></defs>'
    '<circle cx="12" cy="12" r="9"/>'
    '<path d="M12 3a9 9 0 0 0 0 18"/>'
    '<path d="M8.5 9.5c1.2-1.2 2.3-1.2 3.5 0s2.3 1.2 3.5 0"/>'
    '<path d="M8.5 14.5c1.2-1.2 2.3-1.2 3.5 0s2.3 1.2 3.5 0"/>'
    '</svg>'
)

SVG_INFO = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#64748B" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
    '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
)

SVG_SCAN = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#1688D4" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
    '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
    '<line x1="7" y1="12" x2="17" y2="12"/></svg>'
)

SVG_FOCUS = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#E15B8D" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/></svg>'
)

SVG_BARS = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#1688D4" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/>'
    '<line x1="6" y1="20" x2="6" y2="14"/></svg>'
)

# --- CSS Editorial: Poppins + Playfair Display + Halos pastel animados + Responsive ---
st.markdown(
"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,600;1,400;1,500&family=Poppins:wght@300;400;500;600;700&display=swap');

:root {
    --sky: #1688D4;
    --sky-soft: #E0F2FE;
    --rose: #E15B8D;
    --rose-deep: #B8336A;
    --rose-soft: #FFF0F5;
    --mint: #0F9D7A;
    --mint-soft: #ECFDF5;
    --ink: #111827;
    --body: #475569;
    --muted: #7C8798;
    --line: rgba(15, 23, 42, 0.08);
}

/* Poppins en toda la interfaz (sin afectar iconos Material) */
html, body, .stApp {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink);
}

.stMarkdown, .stMarkdown p, .stCaption, button, label, input, select, textarea {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
}

.serif {
    font-family: 'Playfair Display', Georgia, serif !important;
}

/* Lienzo porcelana con halos ambientales azul cielo + rosa en movimiento lento */
.stApp {
    background: #FCFDFE !important;
    overflow-x: hidden;
}

.stApp::before,
.stApp::after {
    content: "";
    position: fixed;
    border-radius: 50%;
    pointer-events: none;
    z-index: 0;
    filter: blur(55px);
}

.stApp::before {
    width: 540px;
    height: 540px;
    top: -150px;
    left: -130px;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.22) 0%, rgba(56, 189, 248, 0) 70%);
    animation: driftSky 18s ease-in-out infinite alternate;
}

.stApp::after {
    width: 580px;
    height: 580px;
    top: 40px;
    right: -170px;
    background: radial-gradient(circle, rgba(244, 114, 182, 0.22) 0%, rgba(244, 114, 182, 0) 70%);
    animation: driftRose 22s ease-in-out infinite alternate;
}

.stApp > * {
    position: relative;
    z-index: 1;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    padding: 1.2rem 1.5rem 3rem 1.5rem;
    max-width: 1080px;
}

footer, #MainMenu { visibility: hidden; }

/* --- Animaciones refinadas --- */
@keyframes driftSky {
    0%   { transform: translate(0px, 0px) scale(1); }
    100% { transform: translate(45px, 35px) scale(1.08); }
}

@keyframes driftRose {
    0%   { transform: translate(0px, 0px) scale(1); }
    100% { transform: translate(-45px, 50px) scale(1.1); }
}

@keyframes blurReveal {
    0%   { opacity: 0; transform: translateY(14px); filter: blur(4px); }
    100% { opacity: 1; transform: translateY(0); filter: blur(0); }
}

@keyframes growBar {
    from { width: 0%; opacity: 0.4; }
    to   { opacity: 1; }
}

@keyframes drawRing {
    from { stroke-dashoffset: 276.46; }
}

@keyframes pulseDot {
    0%, 100% { transform: scale(1); opacity: 1; }
    50%      { transform: scale(1.5); opacity: 0.45; }
}

@keyframes scanSweep {
    0%   { transform: translateY(-110%); opacity: 0; }
    20%  { opacity: 0.65; }
    80%  { opacity: 0.55; }
    100% { transform: translateY(115%); opacity: 0; }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}

/* --- Encabezado Editorial abierto (estilo revista clínica) --- */
.topbar-brand {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    animation: blurReveal 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.brand-name {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--ink);
}

.brand-sep {
    width: 4px;
    height: 4px;
    border-radius: 50%;
    background: var(--rose);
    display: inline-block;
}

.brand-sub {
    font-size: 0.75rem;
    font-weight: 400;
    color: var(--muted);
    letter-spacing: 0.04em;
}

.editorial-hero {
    padding: 0.65rem 0 1.25rem 0;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid var(--line);
    animation: blurReveal 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.06s both;
}

.callout-row {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.55rem;
}

.callout-text {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--sky);
}

.callout-dash {
    flex: 0 0 46px;
    border-top: 1.5px dashed rgba(225, 91, 141, 0.55);
}

.callout-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    border: 1.5px solid var(--rose);
    background: #FFFFFF;
}

.editorial-title {
    font-size: 2.35rem;
    font-weight: 600;
    line-height: 1.15;
    letter-spacing: -0.025em;
    color: var(--ink);
    margin: 0 0 0.5rem 0;
}

.editorial-title .italic-rose {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-style: italic;
    font-weight: 500;
    color: var(--rose);
}

.editorial-lead {
    font-size: 0.94rem;
    font-weight: 300;
    color: var(--body);
    max-width: 660px;
    line-height: 1.65;
    margin: 0 0 0.85rem 0;
}

.subtle-notice {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.77rem;
    font-weight: 400;
    color: var(--muted);
}

/* --- Pestañas minimalistas con línea inferior --- */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.4rem;
    border-bottom: 1px solid var(--line);
    padding-bottom: 0;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Poppins', sans-serif !important;
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--muted);
    padding: 0.65rem 0.15rem;
    background: transparent !important;
    transition: color 0.2s ease;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--ink);
}

.stTabs [aria-selected="true"] {
    color: var(--ink) !important;
    font-weight: 600;
}

.stTabs [data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, var(--sky), var(--rose)) !important;
    height: 2px !important;
}

/* --- Tarjetas translúcidas refinadas --- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.82);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(15, 23, 42, 0.075) !important;
    border-radius: 20px !important;
    padding: 1.35rem 1.45rem !important;
    box-shadow: 0 10px 34px rgba(15, 23, 42, 0.038);
    animation: blurReveal 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.28s ease,
                border-color 0.28s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 16px 38px rgba(15, 23, 42, 0.06);
    border-color: rgba(225, 91, 141, 0.24) !important;
}

/* Imágenes fluidas con efecto galería */
div[data-testid="stImage"] {
    position: relative;
    overflow: hidden;
    border-radius: 14px;
}

div[data-testid="stImage"] img {
    width: 100% !important;
    max-width: 100% !important;
    height: auto !important;
    border-radius: 14px;
    transition: transform 0.45s cubic-bezier(0.22, 1, 0.36, 1);
}

div[data-testid="stImage"]:hover img {
    transform: scale(1.022);
}

/* Barrido luminoso sutil al cargar el mapa Grad-CAM */
.cam-sweep-bar {
    position: relative;
    height: 2px;
    width: 100%;
    overflow: hidden;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.05);
    margin: 0.4rem 0 0.6rem 0;
}

.cam-sweep-bar::after {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, transparent, var(--sky), var(--rose), transparent);
    animation: sweepH 2.8s cubic-bezier(0.4, 0, 0.2, 1) infinite;
}

@keyframes sweepH {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}

/* --- Botones sobrios con destello sedoso --- */
div.stButton > button,
div.stDownloadButton > button,
div[data-testid="stPopover"] > button {
    position: relative;
    overflow: hidden;
    width: 100%;
    min-height: 44px;
    border-radius: 12px;
    font-weight: 500;
    font-size: 0.86rem;
    letter-spacing: 0.01em;
    border: 1px solid rgba(15, 23, 42, 0.1);
    background: rgba(255, 255, 255, 0.9);
    color: var(--ink);
    transition: all 0.24s cubic-bezier(0.22, 1, 0.36, 1);
}

div.stButton > button:hover,
div[data-testid="stPopover"] > button:hover {
    border-color: rgba(225, 91, 141, 0.45);
    color: var(--rose-deep);
    background: #FFFFFF;
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(225, 91, 141, 0.11);
}

/* Botón principal de descarga: negro tinta sofisticado con brillo sutil */
div.stDownloadButton > button {
    background: var(--ink) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--ink) !important;
    font-weight: 500;
    box-shadow: 0 8px 22px rgba(17, 24, 39, 0.16);
}

div.stDownloadButton > button::after {
    content: "";
    position: absolute;
    top: 0; left: -120%;
    width: 70%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.18), transparent);
    transition: left 0.6s ease;
}

div.stDownloadButton > button:hover::after {
    left: 140%;
}

div.stDownloadButton > button:hover {
    background: #1F2937 !important;
    transform: translateY(-2px);
    box-shadow: 0 12px 26px rgba(17, 24, 39, 0.22);
}

/* --- Cabeceras internas --- */
.micro-label {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.13em;
    color: var(--muted);
    margin-bottom: 0.7rem;
}

/* Bloque diagnóstico con anillo SVG animado */
.diag-flex {
    display: flex;
    align-items: center;
    gap: 1.25rem;
    margin: 0.35rem 0 0.85rem 0;
}

.ring-wrap {
    flex-shrink: 0;
    position: relative;
    width: 104px;
    height: 104px;
}

.ring-svg {
    transform: rotate(-90deg);
    width: 104px;
    height: 104px;
}

.ring-track {
    fill: none;
    stroke: #F1F5F9;
    stroke-width: 7;
}

.ring-progress {
    fill: none;
    stroke-width: 7;
    stroke-linecap: round;
    stroke-dasharray: 276.46;
    animation: drawRing 1.15s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ring-center {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.ring-num {
    font-size: 1.18rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1;
    font-variant-numeric: tabular-nums;
}

.ring-cap {
    font-size: 0.58rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-top: 0.22rem;
}

.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.74rem;
    font-weight: 500;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}

.chip-ok {
    background: var(--mint-soft);
    color: var(--mint);
    border: 1px solid rgba(15, 157, 122, 0.22);
}

.chip-finding {
    background: var(--rose-soft);
    color: var(--rose-deep);
    border: 1px solid rgba(225, 91, 141, 0.25);
}

.pulse-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
    animation: pulseDot 2.4s ease-in-out infinite;
}

.diag-serif {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 2rem;
    font-weight: 600;
    line-height: 1.1;
    color: var(--ink);
    margin: 0 0 0.35rem 0;
}

.diag-copy {
    font-size: 0.86rem;
    font-weight: 300;
    color: var(--body);
    line-height: 1.6;
    margin: 0;
}

/* Barras de probabilidad minimalistas escalonadas */
.prob-item {
    margin-bottom: 0.95rem;
    animation: blurReveal 0.45s ease both;
}

.prob-item:last-child { margin-bottom: 0.1rem; }

.prob-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.85rem;
    margin-bottom: 0.38rem;
}

.prob-val {
    font-variant-numeric: tabular-nums;
    font-size: 0.84rem;
}

.prob-rail {
    width: 100%;
    height: 6px;
    background: #F1F5F9;
    border-radius: 999px;
    overflow: hidden;
}

.prob-bar {
    height: 100%;
    border-radius: 999px;
    animation: growBar 0.85s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* Leyenda Grad-CAM */
.cmap-bar {
    height: 5px;
    border-radius: 999px;
    margin: 0.45rem 0 0.22rem 0;
}

.cmap-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.7rem;
    color: var(--muted);
    margin-bottom: 0.65rem;
}

/* Tarjetas KPI editoriales */
.kpi-editorial {
    background: rgba(255, 255, 255, 0.82);
    backdrop-filter: blur(14px);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 1.15rem 1.25rem;
    animation: blurReveal 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    transition: transform 0.25s ease, border-color 0.25s ease;
}

.kpi-editorial:hover {
    transform: translateY(-2px);
    border-color: rgba(22, 136, 212, 0.3);
}

.kpi-serif {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 1.95rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.15;
    margin-bottom: 0.2rem;
}

.kpi-note {
    font-size: 0.76rem;
    font-weight: 400;
    color: var(--muted);
}

/* --- Optimización para teléfono --- */
@media (max-width: 768px) {
    .block-container {
        padding: 0.7rem 0.85rem 2.2rem 0.85rem !important;
    }
    .editorial-title {
        font-size: 1.62rem;
    }
    .editorial-lead {
        font-size: 0.84rem;
    }
    .diag-flex {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.85rem;
    }
    .ring-wrap, .ring-svg {
        width: 88px;
        height: 88px;
    }
    .diag-serif {
        font-size: 1.62rem;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        padding: 1rem 1.05rem !important;
        border-radius: 16px !important;
    }
    .kpi-editorial {
        margin-bottom: 0.5rem;
    }
    .stApp::before {
        width: 300px; height: 300px;
    }
    .stApp::after {
        width: 320px; height: 320px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

INFO_CLASES = {
    "glioma": {
        "nombre": "Glioma",
        "estado": "Hallazgo tumoral · Requiere valoración médica",
        "es_tumor": True,
        "desc": "Lesión originada en las células gliales del tejido cerebral. En resonancias magnéticas suele presentar contornos irregulares o difusos.",
    },
    "meningioma": {
        "nombre": "Meningioma",
        "estado": "Hallazgo tumoral · Requiere valoración médica",
        "es_tumor": True,
        "desc": "Lesión originada en las meninges que recubren el cerebro. Con frecuencia se observa con bordes bien delimitados.",
    },
    "pituitary": {
        "nombre": "Tumor pituitario",
        "estado": "Hallazgo tumoral · Requiere valoración médica",
        "es_tumor": True,
        "desc": "Lesión ubicada en la glándula pituitaria (hipófisis), en la región selar de la base cerebral.",
    },
    "notumor": {
        "nombre": "Sin tumor",
        "estado": "Sin hallazgos tumorales detectados",
        "es_tumor": False,
        "desc": "El modelo no identifica patrones compatibles con glioma, meningioma ni tumor pituitario en esta imagen.",
    },
}

LEYENDAS_CMAP = {
    "turbo": "linear-gradient(90deg, #30123b, #28bbec, #a2fc3c, #fb8022, #7a0403)",
    "jet": "linear-gradient(90deg, #00007f, #0080ff, #7dff7a, #ff9400, #7f0000)",
    "inferno": "linear-gradient(90deg, #000004, #57106e, #bb3754, #f98e09, #fcffa4)",
    "magma": "linear-gradient(90deg, #000004, #51127c, #b73779, #fb8861, #fcfdbf)",
}

EXTENSIONES = {".jpg", ".jpeg", ".png"}


@st.cache_resource
def cargar_modelo(ruta_modelo: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ruta_modelo, map_location=device, weights_only=True)
    clases = checkpoint["classes"]
    img_size = checkpoint["img_size"]

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(clases))
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)
    model.eval()
    return model, clases, img_size, device


def obtener_ejemplos_por_clase():
    base = Path("data/Testing") if Path("data/Testing").exists() else Path("ejemplos")
    ejemplos = {}
    if not base.exists():
        return ejemplos
    for clase in ["glioma", "meningioma", "pituitary", "notumor"]:
        carpeta = base / clase
        if carpeta.exists():
            imgs = sorted(
                f for f in carpeta.iterdir()
                if f.is_file() and f.suffix.lower() in EXTENSIONES
            )
            if imgs:
                ejemplos[clase] = imgs
    return ejemplos


def generar_reporte_png(img_orig, img_cam, clases, probs, clase_pred, confianza, modelo_nombre, archivo_nombre):
    fig = plt.figure(figsize=(12, 5.2), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.22)

    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    info = INFO_CLASES.get(clase_pred, {"nombre": clase_pred, "es_tumor": True})

    fig.suptitle(
        f"NEUROSCAN  ·  Resultado estimado: {info['nombre']} ({confianza:.1f}%)",
        fontsize=12.5,
        fontweight="bold",
        color="#111827",
        y=0.98,
    )
    fig.text(
        0.5,
        0.915,
        f"Fecha: {fecha}   ·   Modelo: {modelo_nombre}   ·   Estudio: {archivo_nombre}",
        ha="center",
        fontsize=8.8,
        color="#64748B",
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img_orig)
    ax1.set_title("01 / Resonancia original", fontsize=9.5, color="#111827", pad=8)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(img_cam)
    ax2.set_title("02 / Mapa de atención (Grad-CAM)", fontsize=9.5, color="#111827", pad=8)
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    etiquetas = [INFO_CLASES.get(c, {}).get("nombre", c) for c in clases]
    color_top = "#0F9D7A" if not info["es_tumor"] else "#E15B8D"
    colores = [color_top if c == clase_pred else "#E2E8F0" for c in clases]
    barras = ax3.barh(etiquetas, [p * 100 for p in probs], color=colores, height=0.45)
    ax3.set_xlim(0, 115)
    ax3.invert_yaxis()
    ax3.set_xlabel("Probabilidad (%)", fontsize=8.5, color="#64748B")
    ax3.set_title("Distribución por categoría", fontsize=9.5, color="#111827", pad=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color("#CBD5E1")
    ax3.spines["bottom"].set_color("#CBD5E1")
    ax3.grid(axis="x", linestyle="--", alpha=0.35)

    for barra, p in zip(barras, probs):
        ax3.text(
            p * 100 + 2,
            barra.get_y() + barra.get_height() / 2,
            f"{p*100:.1f}%",
            va="center",
            fontsize=8.8,
            fontweight="bold" if p == max(probs) else "normal",
            color="#111827",
        )

    fig.text(
        0.5,
        0.02,
        "Aviso: Proyecto educativo y de investigación en visión por computadora. No sustituye la valoración médica profesional.",
        ha="center",
        fontsize=8,
        color="#64748B",
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


# --- Verificar modelos disponibles ---
modelos_disponibles = [
    m for m in ["modelo_tumores_v2.pth", "modelo_tumores.pth"] if Path(m).exists()
]
if not modelos_disponibles:
    st.error("No se encontró ningún modelo `.pth` en la carpeta del proyecto.")
    st.stop()

etiquetas_modelo = {
    "modelo_tumores_v2.pth": "Versión 2 · 224×224 (92.75% Testing)",
    "modelo_tumores.pth": "Versión 1 · 160×160 (89.6% Testing)",
}

# --- Barra superior editorial (marca + ajustes compactos) ---
col_brand, col_cfg = st.columns([3, 1], vertical_alignment="center")
with col_brand:
    st.markdown(
f"""
<div class="topbar-brand">
    {SVG_MARK}
    <span class="brand-name">NeuroScan</span>
    <span class="brand-sep"></span>
    <span class="brand-sub">Estudio MRI</span>
</div>
""",
        unsafe_allow_html=True,
    )

with col_cfg:
    with st.popover("Ajustes", icon=":material/tune:"):
        modelo_elegido = st.selectbox(
            "Modelo entrenado",
            modelos_disponibles,
            format_func=lambda m: etiquetas_modelo.get(m, m),
        )
        colormap = st.selectbox(
            "Paleta Grad-CAM",
            ["turbo", "jet", "inferno", "magma"],
            index=0,
        )
        alpha = st.slider("Intensidad del mapa", 0.15, 0.75, 0.45, 0.05)

model, clases, img_size, device = cargar_modelo(modelo_elegido)

# --- Cabecera editorial abierta ---
st.markdown(
f"""
<div class="editorial-hero">
    <div class="callout-row">
        <span class="callout-text">MobileNetV2 · 92.75% Testing</span>
        <span class="callout-dash"></span>
        <span class="callout-dot"></span>
    </div>
    <h1 class="editorial-title">Precisión clínica, <span class="italic-rose">claridad visual</span></h1>
    <p class="editorial-lead">
        Lectura asistida de resonancias magnéticas cerebrales con explicabilidad Grad-CAM
        para distinguir Glioma, Meningioma, Tumor pituitario y estudios sin tumor.
    </p>
    <div class="subtle-notice">
        {SVG_INFO}
        <span>Herramienta educativa y de investigación. No sustituye el criterio ni el diagnóstico de un médico especialista.</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# --- Pestañas ---
tab_analisis, tab_metricas = st.tabs([
    ":material/search: Analizar estudio",
    ":material/analytics: Métricas y validación",
])

with tab_analisis:
    ejemplos = obtener_ejemplos_por_clase()

    with st.container(border=True):
        st.markdown(f'<div class="micro-label">{SVG_SCAN} 01 / Seleccionar resonancia</div>', unsafe_allow_html=True)
        origen = st.radio(
            "Origen de la imagen",
            ["Ejemplos clínicos (1 clic)", "Subir archivo desde mi dispositivo"],
            horizontal=True,
            label_visibility="collapsed",
        )

        img = None
        nombre_archivo = ""

        if origen.startswith("Ejemplos"):
            if not ejemplos:
                st.info("No se encontró `data/Testing`. Usa la opción de subir archivo.")
            else:
                r1c1, r1c2 = st.columns(2)
                r2c1, r2c2 = st.columns(2)
                pares = [
                    (r1c1, "glioma", "Glioma", ":material/image:"),
                    (r1c2, "meningioma", "Meningioma", ":material/image:"),
                    (r2c1, "pituitary", "Tumor pituitario", ":material/image:"),
                    (r2c2, "notumor", "Sin tumor", ":material/check_circle:"),
                ]
                for col, clave, label, icono in pares:
                    if clave in ejemplos and col.button(label, icon=icono):
                        st.session_state["clase_ejemplo"] = clave
                        st.session_state["ruta_ejemplo"] = str(ejemplos[clave][0])

                if st.button("Explorar otra imagen al azar", icon=":material/shuffle:"):
                    clase_act = st.session_state.get("clase_ejemplo", random.choice(list(ejemplos.keys())))
                    st.session_state["clase_ejemplo"] = clase_act
                    st.session_state["ruta_ejemplo"] = str(random.choice(ejemplos[clase_act]))

                ruta_sel = st.session_state.get("ruta_ejemplo")
                if ruta_sel and Path(ruta_sel).exists():
                    img = Image.open(ruta_sel).convert("RGB")
                    nombre_archivo = Path(ruta_sel).name
                    st.caption(f"Estudio cargado: `{nombre_archivo}` · Modelo: `{modelo_elegido}`")
                else:
                    st.caption("Elige una categoría para cargar una resonancia real del conjunto de pruebas.")
        else:
            archivo = st.file_uploader(
                "Sube una resonancia cerebral (JPG o PNG)",
                type=["jpg", "jpeg", "png"],
            )
            if archivo is not None:
                img = Image.open(archivo).convert("RGB")
                nombre_archivo = archivo.name

    # --- Resultados ---
    if img is not None:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

        idx_pred = max(range(len(probs)), key=lambda i: probs[i])
        clase_pred = clases[idx_pred]
        confianza = probs[idx_pred] * 100
        info = INFO_CLASES.get(
            clase_pred,
            {"nombre": clase_pred, "estado": "Resultado", "es_tumor": True, "desc": ""},
        )

        img_gradcam = generar_gradcam(
            model, tensor, img, idx_pred, alpha=alpha, colormap=colormap
        )

        # Fila 1: Lectura diagnóstica + Probabilidades
        col_diag, col_prob = st.columns([1.1, 0.95], gap="medium")

        with col_diag:
            with st.container(border=True):
                chip_cls = "chip-finding" if info["es_tumor"] else "chip-ok"
                dot_color = "#E15B8D" if info["es_tumor"] else "#0F9D7A"
                grad_a, grad_b = ("#1688D4", "#E15B8D") if info["es_tumor"] else ("#1688D4", "#0F9D7A")
                circ = 276.46
                offset = circ * (1 - confianza / 100.0)

                st.markdown(
f"""
<div class="micro-label">{SVG_FOCUS} 02 / Lectura diagnóstica</div>
<span class="status-chip {chip_cls}"><span class="pulse-dot" style="background:{dot_color};"></span>{info['estado']}</span>
<div class="diag-flex">
    <div class="ring-wrap">
        <svg class="ring-svg" viewBox="0 0 108 108">
            <defs>
                <linearGradient id="ringGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="{grad_a}"/>
                    <stop offset="100%" stop-color="{grad_b}"/>
                </linearGradient>
            </defs>
            <circle class="ring-track" cx="54" cy="54" r="44"/>
            <circle class="ring-progress" cx="54" cy="54" r="44" stroke="url(#ringGrad)" style="stroke-dashoffset:{offset:.2f};"/>
        </svg>
        <div class="ring-center">
            <span class="ring-num">{confianza:.1f}%</span>
            <span class="ring-cap">Confianza</span>
        </div>
    </div>
    <div>
        <div class="diag-serif">{info['nombre']}</div>
        <p class="diag-copy">{info['desc']}</p>
    </div>
</div>
""",
                    unsafe_allow_html=True,
                )

                reporte_bytes = generar_reporte_png(
                    img, img_gradcam, clases, probs, clase_pred, confianza, modelo_elegido, nombre_archivo
                )
                st.download_button(
                    label="Descargar informe visual (PNG)",
                    data=reporte_bytes,
                    file_name=f"informe_{clase_pred}_{Path(nombre_archivo).stem}.png",
                    mime="image/png",
                    icon=":material/download:",
                )

        with col_prob:
            with st.container(border=True):
                ordenadas = sorted(zip(clases, probs), key=lambda x: x[1], reverse=True)
                barras_html = []
                for idx_row, (c, p) in enumerate(ordenadas):
                    etiqueta = INFO_CLASES.get(c, {}).get("nombre", c)
                    es_top = c == clase_pred
                    if es_top and not info["es_tumor"]:
                        bg = "linear-gradient(90deg, #1688D4, #0F9D7A)"
                    elif es_top:
                        bg = "linear-gradient(90deg, #1688D4, #E15B8D)"
                    else:
                        bg = "#CBD5E1"
                    peso = "600" if es_top else "400"
                    color_txt = "#111827" if es_top else "#64748B"
                    delay = 0.08 * idx_row
                    barras_html.append(
f"""<div class="prob-item" style="animation-delay:{delay:.2f}s;">
<div class="prob-top">
<span style="font-weight:{peso}; color:{color_txt};">{etiqueta}</span>
<span class="prob-val" style="font-weight:{peso}; color:{color_txt};">{p*100:.2f}%</span>
</div>
<div class="prob-rail"><div class="prob-bar" style="width:{max(p*100, 1.5):.1f}%; background:{bg}; animation-delay:{delay+0.12:.2f}s;"></div></div>
</div>"""
                    )

                st.markdown(
f"""
<div class="micro-label">{SVG_BARS} Distribución de probabilidades</div>
{''.join(barras_html)}
""",
                    unsafe_allow_html=True,
                )

        # Fila 2: Comparativa visual Original vs Grad-CAM
        col_img1, col_img2 = st.columns(2, gap="medium")

        with col_img1:
            with st.container(border=True):
                st.markdown(
                    f'<div class="micro-label">{SVG_SCAN} 03 / Resonancia original</div>',
                    unsafe_allow_html=True,
                )
                st.image(img)

        with col_img2:
            with st.container(border=True):
                grad_css = LEYENDAS_CMAP.get(colormap, LEYENDAS_CMAP["turbo"])
                st.markdown(
f"""
<div class="micro-label">{SVG_FOCUS} 04 / Mapa de atención · Grad-CAM ({colormap})</div>
<div class="cam-sweep-bar"></div>
<div class="cmap-bar" style="background:{grad_css};"></div>
<div class="cmap-labels"><span>Menor atención</span><span>Mayor atención</span></div>
""",
                    unsafe_allow_html=True,
                )
                st.image(img_gradcam)

with tab_metricas:
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        '<div class="kpi-editorial" style="animation-delay:0.04s;"><div class="micro-label">Testing (v2)</div><div class="kpi-serif">92.75%</div><div class="kpi-note">+3.15 pts frente a v1</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        '<div class="kpi-editorial" style="animation-delay:0.1s;"><div class="micro-label">Validación (v2)</div><div class="kpi-serif">97.23%</div><div class="kpi-note">Mejor época: 6 de 6</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        '<div class="kpi-editorial" style="animation-delay:0.16s;"><div class="micro-label">Pituitary F1</div><div class="kpi-serif" style="color:#E15B8D;">0.99</div><div class="kpi-note">Recall: 99% en Testing</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        '<div class="kpi-editorial" style="animation-delay:0.22s;"><div class="micro-label">Evaluación</div><div class="kpi-serif">1,600</div><div class="kpi-note">400 imágenes por clase</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    col_m1, col_m2 = st.columns(2, gap="medium")
    if Path("matriz_confusion_v2.png").exists():
        with col_m1:
            with st.container(border=True):
                st.markdown(f'<div class="micro-label">{SVG_BARS} Matriz de confusión · v2 (92.75%)</div>', unsafe_allow_html=True)
                st.image("matriz_confusion_v2.png")
    if Path("curvas_entrenamiento_v2.png").exists():
        with col_m2:
            with st.container(border=True):
                st.markdown(f'<div class="micro-label">{SVG_FOCUS} Curvas de aprendizaje · v2</div>', unsafe_allow_html=True)
                st.image("curvas_entrenamiento_v2.png")

    if Path("matriz_confusion.png").exists():
        with st.expander("Comparación con Versión 1 (89.6% en Testing)"):
            cv1, cv2 = st.columns(2, gap="medium")
            with cv1:
                st.image("matriz_confusion.png")
            if Path("curvas_entrenamiento.png").exists():
                with cv2:
                    st.image("curvas_entrenamiento.png")