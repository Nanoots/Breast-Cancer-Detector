'''
Breast Cancer Detector - Streamlit app

Web version of detector_gui.py: same model (model.py), the same comparison
plots (viz.py) and the AI suggested diagnosis (ai_diagnosis.py), laid out on
a single screen: measurements on the left, results on the right.
'''
import base64
import html
import json
import math
from pathlib import Path

import matplotlib
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.figure import Figure

from ai_diagnosis import DISCLAIMER, diagnose
from brochure import brochure_button
from hospital_map import map_button
from model import NeuralNetwork
import tripo3d
from viz import (CHART_STYLE, CSV_COLUMN, DatasetStats, SIZE_METRICS,
                 draw_circles, draw_profile, draw_scale)

EXTERNAL_LINK_URL = "https://claude.ai/artifact/GzKC2RvSyqhNWcUMk63W3p"

FIELDS = [
    ("radius_mean", "Radius (mean)"),
    ("texture_mean", "Texture (mean)"),
    ("perimeter_mean", "Perimeter (mean)"),
    ("area_mean", "Area (mean)"),
    ("smoothness_mean", "Smoothness (mean)"),
    ("compactness_mean", "Compactness (mean)"),
    ("concavity_mean", "Concavity (mean)"),
    ("concave_points_mean", "Concave points (mean)"),
    ("symmetry_mean", "Symmetry (mean)"),
    ("fractal_dimension_mean", "Fractal dimension (mean)"),
]

# what each measurement means, shown as a tooltip beside its field
DEFINITIONS = {
    "radius_mean": "Mean distance from the center to points on the nucleus perimeter.",
    "texture_mean": "Standard deviation of gray-scale values in the nuclear region.",
    "perimeter_mean": "Total length of the nuclear boundary.",
    "area_mean": "Total nuclear area.",
    "smoothness_mean": "Local variation in radius lengths.",
    "compactness_mean": "(Perimeter² / Area) − 1.0",
    "concavity_mean": "Severity of concave portions of the nuclear contour.",
    "concave_points_mean": "Number of concave portions of the nuclear contour.",
    "symmetry_mean": "Degree of nuclear symmetry.",
    "fractal_dimension_mean": "Coastline approximation − 1.0",
}

THRESHOLD = 0.5


STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@900&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap');

:root {
    /* soft lavender palette: one violet accent for the interface, berry for malignant, slate blue for benign */
    --bg: #ece4f6; --card: #ffffff; --ink: #261d33; --ink-2: #544a63; --muted: #8d859b;
    --line: #e3d9ef; --field: #f4f0f9;
    --accent: #6c3fa3; --accent-dark: #57318a; --accent-soft: #f1eaf9;
    --red: #ad2f63; --red-soft: #f9e9f0; --blue: #3e6487; --blue-soft: #ebf1f7;
    --sans: 'Inter', 'Segoe UI', sans-serif; --serif: 'Source Serif 4', Georgia, serif;
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button p { font-family: var(--sans); color: var(--ink); }
header[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"] { padding: 2rem 3rem 0.5rem; max-width: 1480px; }
[data-testid="stVerticalBlock"] { gap: 0.7rem; }

/* header */
.mast { margin-bottom: 0.9rem; }
.mast-title {
    font-family: 'Orbitron', var(--sans); font-weight: 900; font-size: 2.2rem; line-height: 1; letter-spacing: 0.03em;
    color: #fff; white-space: nowrap;
    filter: drop-shadow(0 0 10px rgba(255, 110, 30, 0.45)) drop-shadow(0 2px 4px rgba(40, 0, 60, 0.7));
}
.mast-title span {
    background: linear-gradient(90deg, #ff4a1c 0%, #ff7a12 40%, #ffa51c 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
/* the ribbon logo stands in for the first A: sized to the capitals, sitting on the baseline */
.mast-title img {
    height: 0.86em; width: 0.86em; vertical-align: -0.06em; margin: 0 0.06em 0 0.04em; border-radius: 50%;
    box-shadow: 0 2px 8px -2px rgba(108, 63, 163, 0.55);
}
.stApp .mast-sub { font-size: 0.86rem; color: #fff; margin-top: 0.4rem; text-shadow: 0 1px 6px rgba(40, 0, 60, 0.8); }

/* form card and results panel: cards over the photo backdrop */
.st-key-panel {
    background: rgba(255, 255, 255, 0.9); border: 1px solid rgba(255, 255, 255, 0.7); border-radius: 14px;
    padding: 1.1rem 1.4rem 1.2rem; backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    box-shadow: 0 10px 30px -18px rgba(67, 36, 111, 0.35);
}
.stApp .footnote.on-bg { color: #fff; text-shadow: 0 1px 5px rgba(40, 0, 60, 0.85); }
.st-key-external-link a {
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    color: var(--ink); font-weight: 600; box-shadow: 0 10px 30px -18px rgba(67, 36, 111, 0.35);
}
.st-key-sheet {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 1.3rem 1.4rem 1.2rem;
    box-shadow: 0 10px 30px -18px rgba(67, 36, 111, 0.35);
}
.section-label { font-size: 0.8rem; font-weight: 600; color: var(--ink); margin-bottom: 0.5rem; padding-bottom: 0.6rem; border-bottom: 1px solid var(--line); }
.section-label span { font-weight: 400; color: var(--muted); margin-left: 0.4rem; }

[data-testid="stWidgetLabel"] p { font-size: 0.8rem !important; color: var(--ink-2) !important; }
/* measurement tooltips: the ? sits right after the word, faint until hovered */
.st-key-sheet [data-testid="stWidgetLabel"] { justify-content: flex-start; gap: 0.3rem; }
.st-key-sheet [data-testid="stWidgetLabel"] > div { flex: 0 0 auto !important; width: auto !important; margin: 0 !important; }
.st-key-sheet [data-testid="stTooltipIcon"] { opacity: 0.4; transition: opacity 0.15s ease; }
.st-key-sheet [data-testid="stTooltipIcon"]:hover { opacity: 1; }
.st-key-sheet [data-testid="stTooltipIcon"] svg { width: 14px; height: 14px; }
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { display: none; }
[data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] > div,
[data-testid="stNumberInput"] [data-baseweb="input"], [data-testid="stNumberInput"] [data-baseweb="base-input"] {
    background: transparent !important; border: none !important;
}
[data-testid="stNumberInputContainer"] {
    background: var(--field) !important; border: 1px solid transparent !important; border-radius: 8px !important;
    transition: border-color 0.15s ease, background 0.15s ease;
}
[data-testid="stNumberInputContainer"]:focus-within {
    background: var(--card) !important; border-color: var(--accent) !important; box-shadow: 0 0 0 3px var(--accent-soft);
}
[data-testid="stNumberInput"] input { font-size: 0.98rem; font-variant-numeric: tabular-nums; color: var(--ink); }
[data-testid="stNumberInput"] input::placeholder { color: #b9b2c4; }

/* buttons */
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #7b4bb8, var(--accent-dark)); border: none; border-radius: 8px; min-height: 2.7rem;
    box-shadow: 0 6px 16px -8px rgba(87, 49, 138, 0.7); transition: filter 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primary"] span { color: #fff !important; }
[data-testid="stBaseButton-primary"] p { font-weight: 500; }
[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.1); box-shadow: 0 8px 20px -8px rgba(87, 49, 138, 0.8); }
[data-testid="stBaseButton-secondary"] {
    background: var(--card); border: 1px solid var(--line); border-radius: 8px; min-height: 2.7rem;
}
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--accent); background: var(--accent-soft); }
[data-testid="stBaseButton-secondary"]:hover p, [data-testid="stBaseButton-secondary"]:hover span { color: var(--ink) !important; }
[data-testid="stBaseButton-tertiary"] { padding: 0; min-height: 0; }
[data-testid="stBaseButton-tertiary"] p { font-size: 0.82rem !important; color: var(--ink-2) !important; text-decoration: underline; text-decoration-color: var(--line); text-underline-offset: 3px; }
[data-testid="stBaseButton-tertiary"]:hover p { color: var(--accent) !important; text-decoration-color: var(--accent); }

/* tabs */
[data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid var(--line); }
button[data-baseweb="tab"] { padding: 0.5rem 0; background: transparent !important; }
button[data-baseweb="tab"] p { font-size: 0.85rem !important; color: var(--muted) !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--ink) !important; font-weight: 500; }
[data-baseweb="tab-highlight"] { background: var(--accent); height: 2px; }
[data-baseweb="tab-border"] { display: none; }

[data-testid="stButtonGroup"] button { border-radius: 8px !important; border-color: var(--line) !important; background: var(--card); }
[data-testid="stButtonGroup"] button p { font-size: 0.8rem !important; }
[data-testid="stBaseButton-segmented_controlActive"] { background: var(--accent) !important; border-color: var(--accent) !important; }
[data-testid="stBaseButton-segmented_controlActive"] p { color: #fff !important; }

[data-testid="stImage"] img { border: 1px solid var(--line); border-radius: 12px; }
.footnote { color: var(--muted); font-size: 0.74rem; line-height: 1.5; }

/* result */
.result {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.4rem 1rem;
    box-shadow: 0 10px 30px -18px rgba(67, 36, 111, 0.35);
    --tone: var(--ink); --tone-soft: var(--field); margin-bottom: 0.3rem;
}
.result.benign { --tone: var(--blue); --tone-soft: var(--blue-soft); }
.result.malignant { --tone: var(--red); --tone-soft: var(--red-soft); }
.res-row { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; }
.k { font-size: 0.76rem; color: var(--muted); }
.verdict { font-family: var(--serif); font-size: 1.9rem; font-weight: 600; color: var(--tone); line-height: 1.15; margin-top: 0.15rem; }
.verdict::before {
    content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: var(--tone);
    margin-right: 0.55rem; vertical-align: middle; box-shadow: 0 0 0 4px var(--tone-soft);
}
.prob { font-size: 1.9rem; font-weight: 500; line-height: 1.15; text-align: right; font-variant-numeric: tabular-nums; margin-top: 0.15rem; }
.bar { position: relative; height: 6px; border-radius: 99px; background: var(--field); margin-top: 0.9rem; }
.bar-fill { position: absolute; inset: 0 auto 0 0; border-radius: 99px; background: var(--tone); }
.bar-cut { position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; background: var(--ink); opacity: 0.35; }
.bar-scale { display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); margin-top: 0.35rem; }
.stale { margin-top: 0.7rem; font-size: 0.78rem; color: #8a5a00; background: #fbf5e6; border-radius: 6px; padding: 0.35rem 0.6rem; }

/* empty state: anatomical plate */
.plate { display: grid; grid-template-columns: 300px 1fr; gap: 2rem; align-items: center; margin-top: 0.4rem; }
.plate svg { width: 100%; height: auto; display: block; }
.fig-cap { font-family: var(--serif); font-style: italic; font-size: 0.85rem; color: var(--muted); margin-top: 0.4rem; text-align: center; }
.legend { list-style: none; padding: 0; margin: 0 0 1.4rem; }
.legend li { display: flex; gap: 0.7rem; align-items: baseline; font-size: 0.86rem; color: var(--ink-2); padding: 0.3rem 0; border-bottom: 1px solid var(--line); }
.legend li b { font-family: var(--serif); font-weight: 600; color: var(--accent); width: 1rem; }
.empty-title { font-family: var(--serif); font-size: 1.45rem; font-weight: 600; margin-bottom: 0.4rem; }
.empty-text { color: var(--ink-2); font-size: 0.9rem; line-height: 1.6; }

/* commentary */
.st-key-report { height: calc(100vh - 270px); min-height: 220px; overflow-y: auto; padding-right: 0.6rem; }
.report-head { display: flex; align-items: center; gap: 0.7rem; flex-wrap: wrap; margin: 0.4rem 0 0.2rem; }
.pill { font-size: 0.8rem; font-weight: 600; padding: 0.2rem 0.7rem; border-radius: 99px; }
.pill.malignant { color: var(--red); background: var(--red-soft); }
.pill.benign { color: var(--blue); background: var(--blue-soft); }
.pill.indeterminate { color: #8a5a00; background: #fbf5e6; }
.chip { font-size: 0.76rem; color: var(--muted); }
.r-label { font-size: 0.76rem; font-weight: 600; color: var(--ink); margin: 1.1rem 0 0.35rem; }
.source { color: var(--muted); font-weight: 400; margin-left: 0.4rem; }
.impression { font-family: var(--serif); font-size: 1.02rem; line-height: 1.6; color: var(--ink); border-left: 2px solid var(--accent); padding: 0.1rem 0 0.1rem 0.9rem; }
.r-list { list-style: none; padding: 0; margin: 0; }
.r-list li { padding: 0.4rem 0; border-bottom: 1px solid var(--line); font-size: 0.88rem; line-height: 1.5; }
.r-list li:last-child { border-bottom: none; }
.r-list b { color: var(--ink); font-weight: 600; }
.r-list span { color: var(--ink-2); }
.r-note { color: #8a5a00; font-size: 0.78rem; margin-top: 0.8rem; }
.r-disclaimer { color: var(--muted); font-size: 0.72rem; margin-top: 0.8rem; }
.ai-intro { color: var(--ink-2); font-size: 0.92rem; line-height: 1.6; margin: 0.7rem 0 0.5rem; }
.ai-intro b { color: var(--ink); font-weight: 600; }

/* phones and narrow windows */
@media (max-width: 760px) {
    [data-testid="stMainBlockContainer"] { padding: 1.2rem 1rem 0.5rem; }
    .plate { grid-template-columns: 1fr; gap: 1.2rem; margin-top: 0.4rem; }
    .plate svg { max-width: 300px; margin: 0 auto; }
    .st-key-report { height: auto; min-height: 0; overflow: visible; padding-right: 0; }
    .verdict, .prob { font-size: 1.5rem; }
}
</style>
"""

LANDING_STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@800;900&family=Exo+2:ital,wght@0,700;0,800;1,800;1,900&display=swap');

header[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"] {
    min-height: 100vh; display: flex; flex-direction: column; justify-content: center;
    padding: 4vh 2rem; max-width: 1560px;
}

/* frosted glass card */
.st-key-landing {
    position: relative; text-align: center;
    padding: 1.6rem 4rem 1.8rem; border-radius: 64px;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.20), rgba(255, 255, 255, 0.10));
    border: 1.5px solid rgba(255, 255, 255, 0.55);
    backdrop-filter: blur(7px) saturate(115%);
    -webkit-backdrop-filter: blur(7px) saturate(115%);
    box-shadow: 0 0 40px rgba(255, 255, 255, 0.25), 0 30px 70px -30px rgba(40, 0, 70, 0.6),
                inset 0 0 60px rgba(255, 255, 255, 0.12);
    animation: rise 0.8s cubic-bezier(.2, .8, .2, 1) both;
}
.st-key-landing [data-testid="stVerticalBlock"] { gap: 1.1rem; align-items: center; }
@keyframes rise { from { opacity: 0; transform: translateY(24px) scale(0.98); } to { opacity: 1; transform: none; } }

/* magnifying-glass emblem over the wordmark */
.m-emblem {
    display: block; width: clamp(110px, 11vw, 170px); margin: 0 auto -1.6rem; transform: translateX(10%);
    filter: drop-shadow(0 6px 14px rgba(40, 0, 70, 0.45));
}

/* wordmark: M (ribbon logo) MMOSA, the logo standing in for the first A */
.m-title {
    font-family: 'Orbitron', 'Exo 2', sans-serif; font-weight: 900; font-size: clamp(2.8rem, 7.4vw, 6.4rem);
    line-height: 1.05; margin: 0; letter-spacing: 0.02em; white-space: nowrap;
    filter: drop-shadow(0 0 14px rgba(255, 110, 30, 0.55)) drop-shadow(0 3px 0 rgba(90, 20, 10, 0.35));
}
.m-title span {
    background: linear-gradient(90deg, #ff4a1c 0%, #ff7a12 35%, #ffa51c 70%, #ff8a10 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.m-emblem + .m-title { margin-top: 0; }
.m-title img {
    height: 0.86em; width: 0.86em; vertical-align: -0.06em; margin: 0 0.04em; border-radius: 50%;
    box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.85), 0 0 22px rgba(168, 85, 247, 0.7);
}

/* tagline pill */
.m-tag {
    display: block; width: min(100%, 50rem); margin: 0 auto;
    font-family: 'Exo 2', sans-serif; font-style: italic; font-weight: 900; font-size: clamp(0.95rem, 1.7vw, 1.6rem);
    letter-spacing: 0.01em; text-transform: uppercase; color: #fff;
    padding: 0.55rem 1.4rem; border-radius: 999px;
    background: linear-gradient(90deg, #2b2650 0%, #5a2f8f 45%, #b81fd6 100%);
    border: 1px solid rgba(255, 255, 255, 0.55);
    box-shadow: 0 0 18px rgba(200, 60, 230, 0.45);
    text-shadow: 0 0 10px rgba(255, 255, 255, 0.7);
}
.m-desc {
    font-family: 'Exo 2', sans-serif; font-weight: 800; font-size: clamp(1.05rem, 1.85vw, 2.1rem); line-height: 1.12;
    letter-spacing: 0.03em; color: #fff; max-width: max(58vw, 20rem); margin: 0.4rem auto 0.3rem;
    text-align: justify; text-align-last: center;
    text-shadow: 0 2px 6px rgba(40, 0, 60, 0.75), 0 0 2px rgba(40, 0, 60, 0.9);
}
.m-foot {
    font-family: 'Times New Roman', Times, serif; font-size: clamp(1rem, 1.6vw, 1.6rem); color: #fff;
    text-shadow: 0 2px 8px rgba(40, 0, 60, 0.6); margin-top: 0.6rem;
}

/* ENTER button */
.st-key-enter, .st-key-enter > div { display: flex; justify-content: center; width: 100%; }
.st-key-enter button {
    min-width: clamp(13rem, 22vw, 26rem); min-height: clamp(3.2rem, 4.6vw, 4.8rem); padding: 0 2.2rem;
    border-radius: 999px; color: #fff; border: 1px solid rgba(255, 255, 255, 0.6);
    background: linear-gradient(90deg, #2b2650 0%, #5a2f8f 45%, #b81fd6 100%);
    box-shadow: 0 0 22px rgba(200, 60, 230, 0.5);
    transition: transform 0.15s ease, filter 0.15s ease, box-shadow 0.15s ease;
}
.st-key-enter button p {
    font-family: 'Exo 2', sans-serif !important; font-style: italic; font-weight: 900;
    font-size: clamp(1.8rem, 3vw, 3rem) !important; letter-spacing: 0.02em; color: #fff !important;
    text-shadow: 0 0 10px rgba(255, 255, 255, 0.95), 0 0 24px rgba(216, 180, 254, 0.9);
}
.st-key-enter button:hover {
    color: #fff; border-color: #fff; filter: brightness(1.15); transform: translateY(-2px) scale(1.03);
    box-shadow: 0 0 34px rgba(220, 80, 255, 0.75);
}
.st-key-enter button:active { transform: scale(0.98); }
.st-key-enter button:focus:not(:active) { color: #fff; border-color: #fff; }

@media (max-width: 760px) {
    .st-key-landing { padding: 1.4rem 1.2rem 1.6rem; border-radius: 32px; }
    .m-desc { max-width: none; text-align: center; letter-spacing: 0.01em; }
}
</style>
"""

LOGO_PATH = Path(__file__).parent / "ribbon-logo.png"
EMBLEM_PATH = Path(__file__).parent / "emblem.png"
BACKGROUND_PATH = Path(__file__).parent / "background.jpg"


@st.cache_resource
def image_data_uri(path, size=None, fmt="PNG"):
    '''An image from the app folder, optionally scaled down once, inlined as a data URI.'''
    from io import BytesIO

    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGBA" if fmt == "PNG" else "RGB")
        if size:
            image.thumbnail((size, size), Image.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format=fmt, optimize=True, **({"quality": 85} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def logo_data_uri():
    return image_data_uri(LOGO_PATH, 192)


def background_style():
    '''The shared backdrop of the landing page and the detector.'''
    return (f'<style>.stApp {{ background: #3a1a5c url("{image_data_uri(BACKGROUND_PATH, fmt="JPEG")}") '
            'center / cover no-repeat fixed; }</style>')


def wordmark(cls):
    '''MAMMOSA with the ribbon logo in place of the first A.'''
    return (f'<div class="{cls}" role="img" aria-label="MAMMOSA"><span>M</span>'
            f'<img src="{logo_data_uri()}" alt=""><span>MMOSA</span></div>')


def enter_system():
    st.session_state["entered"] = True


def show_landing():
    '''Splash screen shown before the detector.'''
    st.markdown(LANDING_STYLE, unsafe_allow_html=True)
    with st.container(key="landing"):
        st.markdown(f"""
<img class="m-emblem" src="{image_data_uri(EMBLEM_PATH, 360)}" alt="">
{wordmark("m-title")}
<div class="m-tag">Intelligent Breast Health Analytics</div>
<div class="m-desc">An integrated machine-learning framework designed to support breast cancer
malignancy prediction and optimized screening through intelligent data analysis.</div>
""", unsafe_allow_html=True)
        st.button("ENTER", key="enter", on_click=enter_system)
        st.markdown('<div class="m-foot">Precision-driven insights. Smarter screening. '
                    'Informed decisions.</div>', unsafe_allow_html=True)


st.set_page_config(page_title="MAMMOSA · Breast Cancer Detector", page_icon=str(LOGO_PATH), layout="wide")
st.markdown(background_style(), unsafe_allow_html=True)

if not st.session_state.get("entered"):
    show_landing()
    st.stop()

st.markdown(STYLE, unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return NeuralNetwork()


@st.cache_resource
def get_stats():
    return DatasetStats()


model = get_model()
stats = get_stats()


def clear_fields():
    for key, _ in FIELDS:
        st.session_state[key] = None
    st.session_state.pop("last_inputs", None)
    st.session_state.pop("diagnosis", None)


def load_example(kind):
    '''Fill the form with the first benign or malignant case in the dataset.'''
    frame = stats.malignant if kind == "malignant" else stats.benign
    for key, _ in FIELDS:
        st.session_state[key] = float(frame.iloc[0][CSV_COLUMN[key]])


def chart(draw, size, **kwargs):
    with matplotlib.rc_context(CHART_STYLE):
        fig = Figure(figsize=size, dpi=110)
        ax = fig.add_subplot(1, 1, 1)
        draw(ax, stats, **kwargs)
        fig.tight_layout()
    st.pyplot(fig, use_container_width=True)


def result_card(probability, stale):
    tone = "malignant" if probability >= THRESHOLD else "benign"
    width = min(100.0, max(0.0, probability * 100))
    note = ('<div class="stale">The measurements changed since this result. '
            'Press Analyse sample to update it.</div>') if stale else ""
    return f"""
<div class="result {tone}">
  <div class="res-row">
    <div><div class="k">Assessment</div><div class="verdict">{tone.capitalize()}</div></div>
    <div><div class="k">Probability of malignancy</div><div class="prob">{probability:.1%}</div></div>
  </div>
  <div class="bar"><div class="bar-fill" style="width:{width:.1f}%"></div><div class="bar-cut"></div></div>
  <div class="bar-scale"><span>Benign</span><span>Threshold {THRESHOLD:.0%}</span><span>Malignant</span></div>
  {note}
</div>"""


ANATOMY_LABELS = ["Lobules", "Ducts", "Nipple", "Fatty tissue", "Pectoral muscle", "Ribs"]


def anatomy_svg():
    '''Line drawing of a sagittal section of the breast, labelled like an anatomy atlas plate.'''
    red, ink, grey = "#6c3fa3", "#261d33", "#8d859b"
    nipple = (244, 153)
    lobules = [(150, 72), (108, 110), (172, 120), (100, 166), (166, 192), (118, 228)]
    fat = [(84, 62, 12), (72, 136, 13), (136, 150, 12), (82, 208, 13), (196, 154, 10), (150, 256, 12), (198, 94, 11)]

    parts = []
    for y in (45, 100, 155, 210, 265):
        parts.append(f'<ellipse cx="20" cy="{y}" rx="9" ry="15" fill="#f4f0f9" stroke="{grey}"/>')
    parts.append(f'<path d="M34 15 Q 80 155 34 295 Z" fill="#f3e5f0" stroke="#c7a0bd"/>')
    for y in range(40, 280, 18):
        parts.append(f'<line x1="37" y1="{y}" x2="{45 + 12 * math.sin(math.pi * y / 310):.0f}" y2="{y + 8}" '
                     f'stroke="#dcbcd3" stroke-width="0.8"/>')
    parts.append(f'<path d="M40 28 C 120 28, 226 92, 238 142 C 246 144, 252 150, 247 158 C 244 162, 240 163, '
                 f'238 165 C 226 216, 130 282, 40 284" fill="#fdfbff" stroke="{ink}" stroke-width="1.6"/>')
    for x, y, r in fat:
        parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="#e2dcea"/>')
    for cx, cy in lobules:
        mx, my = cx + (nipple[0] - cx) * 0.5, nipple[1] + (cy - nipple[1]) * 0.25
        parts.append(f'<path d="M{nipple[0] - 4} {nipple[1]} Q {mx:.0f} {my:.0f} {cx} {cy}" fill="none" '
                     f'stroke="{red}" stroke-width="1.3"/>')
        for k in range(6):
            a = math.pi / 3 * k
            parts.append(f'<circle cx="{cx + 7 * math.cos(a):.1f}" cy="{cy + 7 * math.sin(a):.1f}" r="4.2" '
                         f'fill="#ebe0f6" stroke="{red}" stroke-width="0.9"/>')
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="3.6" fill="{red}" fill-opacity="0.75"/>')

    # (marker position, point it labels)
    markers = [((196, 30), (152, 66)), ((268, 108), (212, 140)), ((280, 172), (248, 156)),
               ((196, 292), (152, 266)), ((86, 8), (50, 36)), ((40, 302), (24, 278))]
    for number, ((mx, my), (tx, ty)) in enumerate(markers, start=1):
        parts.append(f'<line x1="{mx}" y1="{my}" x2="{tx}" y2="{ty}" stroke="{ink}" stroke-width="0.7"/>'
                     f'<circle cx="{tx}" cy="{ty}" r="1.8" fill="{ink}"/>'
                     f'<circle cx="{mx}" cy="{my}" r="8" fill="#fff" stroke="{ink}"/>'
                     f'<text x="{mx}" y="{my + 3.5}" text-anchor="middle" font-family="Source Serif 4, Georgia, serif" '
                     f'font-size="10" font-weight="600" fill="{red}">{number}</text>')
    return f'<svg viewBox="-2 -4 296 318" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'


# which part of the 3D nucleus each measurement shapes (same grouping as tripo3d.build_prompt)
MODEL_GROUPS = [
    ("Nuclear size", ("radius_mean", "perimeter_mean", "area_mean")),
    ("Outline", ("concavity_mean", "concave_points_mean", "compactness_mean")),
    ("Surface", ("smoothness_mean", "fractal_dimension_mean")),
    ("Chromatin texture", ("texture_mean",)),
    ("Symmetry", ("symmetry_mean",)),
]

VIEWER_HEIGHT = 580

VIEWER_HTML = """
<meta charset="utf-8">
<style>
  body { margin: 0; font-family: Inter, 'Segoe UI', sans-serif; }
  /* two columns: the measurements on the left, the 3D stage on the right, so no panel sits on the model */
  #wrap { display: grid; grid-template-columns: minmax(230px, 270px) 1fr; gap: 12px; padding: 12px;
    box-sizing: border-box; height: __HEIGHT__px; border-radius: 12px; border: 1px solid #4a1f2c; color: #f6e9ec;
    background: radial-gradient(circle at 60% 45%, #6b2f3c, #3a1820 55%, #1c0b10 100%); }
  #side { overflow-y: auto; }
  #main { display: flex; flex-direction: column; gap: 8px; min-width: 0; min-height: 0; }
  #stage { position: relative; flex: 1; min-height: 0; }
  #gl, #ov { position: absolute; inset: 0; width: 100%; height: 100%; }
  #gl { cursor: grab; } #ov { pointer-events: none; }
  .glass { background: rgba(22, 8, 13, 0.58); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; }
  #title { text-align: center; padding: 7px 16px; }
  #title .eyebrow { font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase; color: #f0b8c6; font-weight: 600; }
  #title .big { font-size: 19px; font-weight: 600; margin: 1px 0; }
  #title .sub { font-size: 11.5px; color: #d9b6bf; }
  #legend { display: flex; flex-wrap: wrap; justify-content: center; gap: 4px 18px; margin-top: 6px; font-size: 11.5px; }
  #params { padding: 9px 12px 8px; font-size: 11.5px; }
  #params h4 { margin: 0 0 4px; font-size: 10.5px; letter-spacing: .14em; text-transform: uppercase; color: #f0b8c6; }
  .grp { margin-top: 6px; font-size: 10px; letter-spacing: .08em; text-transform: uppercase; color: #b9939c; }
  .grp.size { color: #ffd2dc; font-weight: 600; }
  .row { display: flex; align-items: center; gap: 6px; line-height: 17px; }
  .row .n { flex: 1; color: #ecd9de; } .row .v { font-variant-numeric: tabular-nums; color: #fff; font-weight: 500; }
  .dot { width: 7px; height: 7px; border-radius: 50%; flex: none; }
  .key { margin-top: 7px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,.08); color: #b9939c; font-size: 10px; }
  .sw { display: inline-block; width: 22px; vertical-align: middle; margin-right: 6px; border-top: 2px dashed; }
  #verdict { text-align: center; padding: 8px 16px; }
  #verdict .main { font-size: 13.5px; font-weight: 600; }
  #verdict .note { font-size: 10.5px; color: #c9a5ae; font-style: italic; margin-top: 2px; }
  #loading { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
    font-size: 13px; color: #d9b6bf; pointer-events: none; }
  @media (max-width: 640px) { #wrap { grid-template-columns: 1fr; height: auto; }
    #stage { flex: none; height: 380px; } #side { order: 2; } }
</style>
<div id="wrap">
  <div id="side"><div id="params" class="glass"></div></div>
  <div id="main">
    <div id="title" class="glass"></div>
    <div id="stage"><canvas id="gl"></canvas><canvas id="ov"></canvas>
      <div id="loading">Loading the nucleus...</div></div>
    <div id="verdict" class="glass"></div>
  </div>
</div>
<script type="importmap">
{ "imports": { "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
               "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/" } }
</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const D = __DATA__;
const RED = '#ff6f93', BLUE = '#8cbcf0', CASE = 'rgba(255,255,255,0.85)';
const f = (x) => Number(x).toPrecision(4).replace(/\\.?0+$/, '');
const $ = (id) => document.getElementById(id);

// ---- overlays: nuclear size title, the 10 measurements, ring key, size verdict
const legend = `<div id="legend"><span><span class="sw" style="border-color:${RED}"></span>avg malignant ${f(D.malignant)}</span>
  <span><span class="sw" style="border-color:${BLUE}"></span>avg benign ${f(D.benign)}</span>
  <span><span class="sw" style="border-color:#fff;border-top-style:solid"></span>this case ${f(D.radius)}</span></div>`;
$('title').innerHTML = `<div class="eyebrow">Nuclear Size</div><div class="big">${D.size_label} · radius ${f(D.radius)}</div>
  <div class="sub">${(D.radius / D.benign).toFixed(2)}× the average benign radius · perimeter ${f(D.perimeter)} · area ${f(D.area)}</div>` + legend;
$('params').innerHTML = '<h4>The 10 measurements</h4>' + D.groups.map(g =>
  `<div class="grp ${g.size ? 'size' : ''}">${g.name}${g.size ? ' — sets the model size' : ''}</div>` +
  g.rows.map(r => `<div class="row"><span class="dot" style="background:${r.malignant_like ? RED : BLUE}"></span>
    <span class="n">${r.label}</span><span class="v">${f(r.value)}</span></div>`).join('')).join('') +
  `<div class="key"><span class="dot" style="display:inline-block;background:${RED}"></span> nearer the malignant average
   &nbsp;<span class="dot" style="display:inline-block;background:${BLUE}"></span> nearer the benign average</div>`;
const reaches = D.radius >= D.malignant;
$('verdict').innerHTML = `<div class="main" style="color:${reaches ? RED : BLUE}">${reaches
    ? 'Reaches the red ring — nuclear size is in the malignant range'
    : 'Inside the red ring — nuclear size is in the benign range'}</div>
  <div class="note">Rings compare size only. The final result (benign or malignant) comes from all 10 measurements together.</div>`;

// ---- scene
const wrap = $('stage'), gl = $('gl'), ov = $('ov'), ctx = ov.getContext('2d');
const renderer = new THREE.WebGLRenderer({ canvas: gl, antialias: true, alpha: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.add(new THREE.HemisphereLight(0xffe2e8, 0x2a0a12, 0.7));
const keyLight = new THREE.DirectionalLight(0xffd9df, 1.7); keyLight.position.set(3, 4, 5); scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0xff5a7a, 1.4); rimLight.position.set(-4, 1, -5); scene.add(rimLight);

// scene units = the dataset's radius units, so the rings and the model share one scale
const R = Math.max(D.radius, D.malignant, D.benign);
const camera = new THREE.PerspectiveCamera(30, 1, R * 0.05, R * 100);
camera.position.set(0, 0, R * 4.9);
const controls = new OrbitControls(camera, gl);
controls.enableDamping = true; controls.enablePan = false;
controls.autoRotate = true; controls.autoRotateSpeed = 1.1;
controls.minDistance = R * 2.2; controls.maxDistance = R * 12;

function resize() {
  const w = wrap.clientWidth, h = wrap.clientHeight;
  renderer.setSize(w, h, false);
  ov.width = w * devicePixelRatio; ov.height = h * devicePixelRatio;
  camera.aspect = w / h; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(wrap); resize();

const bytes = Uint8Array.from(atob(D.glb), c => c.charCodeAt(0));
new GLTFLoader().parse(bytes.buffer, '', (gltf) => {
  const root = gltf.scene; root.updateMatrixWorld(true);
  const center = new THREE.Box3().setFromObject(root).getCenter(new THREE.Vector3());
  // radius_mean is the mean distance from the centre to the outline, so size the model the same way
  let sum = 0, n = 0; const v = new THREE.Vector3();
  root.traverse(o => {
    if (!o.isMesh) return;
    const p = o.geometry.attributes.position, step = Math.max(1, Math.floor(p.count / 20000));
    for (let i = 0; i < p.count; i += step) { v.fromBufferAttribute(p, i).applyMatrix4(o.matrixWorld); sum += v.distanceTo(center); n++; }
  });
  root.position.sub(center);
  const holder = new THREE.Group(); holder.add(root); holder.scale.setScalar(D.radius / (sum / n));
  scene.add(holder);
  $('loading').remove();
}, () => { $('loading').textContent = 'The model could not be loaded.'; });

// rings live in the scene: a circle of radius r around the nucleus, always facing the viewer,
// drawn at the size a sphere of that radius appears at the current zoom
function ring(r, colour, dashed, label, angle) {
  const d = camera.position.length();
  const apparent = r * d / Math.sqrt(Math.max(d * d - r * r, 1e-6));
  const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(apparent);
  const c = new THREE.Vector3().project(camera), p = right.project(camera);
  const w = ov.width, h = ov.height;
  const cx = (c.x + 1) / 2 * w, cy = (1 - c.y) / 2 * h, rad = Math.abs(p.x - c.x) / 2 * w;
  ctx.save();
  ctx.strokeStyle = colour; ctx.lineWidth = (dashed ? 2 : 1.4) * devicePixelRatio;
  ctx.setLineDash(dashed ? [8 * devicePixelRatio, 6 * devicePixelRatio] : []);
  ctx.shadowColor = 'rgba(0,0,0,0.5)'; ctx.shadowBlur = 4 * devicePixelRatio;
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke();
  const lx = cx + Math.cos(angle) * rad, ly = cy - Math.sin(angle) * rad;
  ctx.setLineDash([]); ctx.fillStyle = colour; ctx.font = `600 ${11.5 * devicePixelRatio}px Inter, Segoe UI, sans-serif`;
  const side = Math.abs(Math.cos(angle)) < 0.2 ? 0 : Math.sign(Math.cos(angle));
  ctx.textAlign = side > 0 ? 'left' : side < 0 ? 'right' : 'center';
  ctx.fillText(label, lx + side * 8 * devicePixelRatio, ly - (side ? 0 : 7 * devicePixelRatio));
  ctx.restore();
}

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
  ctx.clearRect(0, 0, ov.width, ov.height);
  ring(D.benign, BLUE, true, `avg benign ${f(D.benign)}`, Math.PI * 0.5);
  ring(D.malignant, RED, true, `avg malignant ${f(D.malignant)}`, Math.PI * 0.2);
  ring(D.radius, CASE, false, `this case ${f(D.radius)}`, -Math.PI * 0.22);
});
</script>"""


def model_viewer(glb, inputs):
    '''The 3D nucleus in a three.js scene, scaled to this case's radius, with the average benign
    and malignant radius drawn around it as dashed rings and the 10 measurements laid over it.'''
    keys = list(CSV_COLUMN)
    values = {key: float(value) for (key, _), value in zip(FIELDS, inputs)}
    benign = dict(zip(keys, map(float, stats.benign_mean)))
    malignant = dict(zip(keys, map(float, stats.malignant_mean)))
    labels = {key: label.replace(" (mean)", "") for key, label in FIELDS}
    groups = [{
        "name": name,
        "size": name == "Nuclear size",
        "rows": [{"label": labels[key], "value": values[key],
                  "malignant_like": abs(values[key] - malignant[key]) < abs(values[key] - benign[key])}
                 for key in group],
    } for name, group in MODEL_GROUPS]
    data = {
        "glb": base64.b64encode(glb).decode(),
        "radius": values["radius_mean"], "perimeter": values["perimeter_mean"], "area": values["area_mean"],
        "benign": benign["radius_mean"], "malignant": malignant["radius_mean"],
        "size_label": tripo3d.SIZE_LABELS[tripo3d.size_band(FIELDS, inputs, stats)],
        "groups": groups,
    }
    page = (VIEWER_HTML.replace("__HEIGHT__", str(VIEWER_HEIGHT))
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    components.html(page, height=VIEWER_HEIGHT + 6)


def model_tab(inputs, malignant):
    prompt = tripo3d.build_prompt(FIELDS, inputs, stats, malignant)
    glb = tripo3d.cached(prompt)
    if glb is not None:
        model_viewer(glb, inputs)
        st.download_button("Download model (.glb)", glb, file_name="nucleus.glb",
                           mime="model/gltf-binary", icon=":material/download:", type="tertiary")
    else:
        st.markdown(
            '<div class="ai-intro">Build a <b>3D model of this nucleus</b> with Tripo AI. Its size, outline, '
            'indentations, symmetry and chromatin texture are described from the measurements and turned '
            'into a model you can turn and zoom. Generating uses Tripo credits, so it only runs when you '
            'press the button, and a description already modelled is shown again for free.</div>',
            unsafe_allow_html=True)
        if st.button("Generate 3D", type="primary", icon=":material/view_in_ar:", use_container_width=True):
            progress = st.progress(0, text="Sending the description to Tripo...")

            def update(percent, status):
                progress.progress(min(percent, 100) / 100,
                                  text=f"Building the model: {status or 'waiting'} ({percent}%)")
            try:
                tripo3d.generate(prompt, on_progress=update)
            except tripo3d.TripoError:
                progress.empty()
                st.error("Error", icon=":material/error:")
            else:
                st.rerun()


def report_html(report):
    def items(pairs):
        return "".join("<li><b>{}</b> <span>· {}</span></li>".format(
            html.escape(meaning.capitalize()), html.escape(text)) for meaning, text in pairs)

    source = "AI" if report["impression_source"] == "ai" else "Rule-based"
    parts = [
        '<div class="report-head"><span class="pill {}">{}</span><span class="chip">{} confidence</span></div>'.format(
            report["verdict"], html.escape(report["assessment"]), html.escape(report["confidence"].capitalize())),
        '<div class="r-label">Impression<span class="source">— {}</span></div>'.format(source),
        '<div class="impression">{}</div>'.format(html.escape(report["impression"])),
        '<div class="r-label">Key findings</div><ul class="r-list">{}</ul>'.format(items(report["findings"])),
    ]
    if report["against"] or report["caveats"]:
        caveats = "".join("<li><span>{}</span></li>".format(html.escape(c)) for c in report["caveats"])
        parts.append('<div class="r-label">Points against</div><ul class="r-list">{}{}</ul>'.format(
            items(report["against"]), caveats))
    parts.append('<div class="r-label">Recommended next steps</div><ul class="r-list">{}</ul>'.format(
        "".join("<li>{}</li>".format(html.escape(step)) for step in report["next_steps"])))
    if report["note"]:
        parts.append('<div class="r-note">{}</div>'.format(html.escape(report["note"])))
    parts.append('<div class="r-disclaimer">{}</div>'.format(html.escape(DISCLAIMER)))
    return "".join(parts)


left, right = st.columns([5, 7], gap="large")

with left:
    st.markdown(f"""
<div class="mast">
  {wordmark("mast-title")}
  <div class="mast-sub">Breast cytology assessment from fine-needle aspirate measurements</div>
</div>""", unsafe_allow_html=True)

    with st.container(key="sheet"):
        st.markdown('<div class="section-label">Nuclear measurements<span>mean values · hover ? to see what each one means</span></div>',
                    unsafe_allow_html=True)
        cols = st.columns(2)
        values = {}
        for i, (key, label) in enumerate(FIELDS):
            # values live in session state (Clear and the examples write them),
            # so the widget must not also be given a default value
            st.session_state.setdefault(key, None)
            values[key] = cols[i % 2].number_input(
                label.replace(" (mean)", ""), min_value=0.0, step=0.001, format="%g", key=key,
                placeholder=f"avg {stats.mean[i]:.4g}", help=DEFINITIONS[key],
            )

        predict_col, clear_col = st.columns([2, 1])
        predicted = predict_col.button("Analyse sample", type="primary",
                                       use_container_width=True)
        clear_col.button("Clear", on_click=clear_fields,
                         use_container_width=True)

        label_col, benign_col, malignant_col = st.columns([1.1, 1, 1], vertical_alignment="center")
        label_col.markdown('<div class="footnote">Try a reference case</div>', unsafe_allow_html=True)
        benign_col.button("Benign example", type="tertiary", on_click=load_example, args=("benign",),
                          use_container_width=True)
        malignant_col.button("Malignant example", type="tertiary", on_click=load_example,
                             args=("malignant",), use_container_width=True)

    with st.container(key="external-link"):
        st.link_button("Learn more", EXTERNAL_LINK_URL,
                       icon=":material/open_in_new:", use_container_width=True)

    st.markdown('<div class="footnote on-bg">RBF-kernel SVM trained on the Wisconsin Diagnostic Breast Cancer '
                'dataset. For educational purposes only, not a medical device.</div>',
                unsafe_allow_html=True)

if predicted:
    missing = [label for key, label in FIELDS if values[key] is None]
    if missing:
        st.toast("Please fill in: " + ", ".join(missing), icon=":material/warning:")
    else:
        st.session_state["last_inputs"] = [values[key] for key, _ in FIELDS]

with right:
    with st.container(key="panel"):
        with st.container(key="pills"):
            map_col, guide_col = st.columns(2, vertical_alignment="center")
            with map_col:
                map_button()
            with guide_col:
                brochure_button()
        inputs = st.session_state.get("last_inputs")
        if inputs is None:
            legend = "".join(f"<li><b>{i}</b>{name}</li>" for i, name in enumerate(ANATOMY_LABELS, start=1))
            st.markdown(f"""
    <div class="plate">
      <div>{anatomy_svg()}
        <div class="fig-cap">Sagittal section of the breast</div>
      </div>
      <div>
        <div class="empty-title">No sample analysed yet</div>
        <div class="empty-text">Most breast cancers begin in the ducts (2) or the lobules (1). A fine-needle
        aspirate samples cells from these tissues; enter the measurements of their nuclei on the left, or try a
        reference case, then press <b>Analyse sample</b>.</div>
        <ul class="legend" style="margin-top:1.2rem">{legend}</ul>
      </div>
    </div>""", unsafe_allow_html=True)
        else:
            probability = float(model.calculate_outputs(inputs)[0])
            stale = [values[key] for key, _ in FIELDS] != inputs
            st.markdown(result_card(probability, stale), unsafe_allow_html=True)

            size_tab, nucleus_tab, profile_tab, model3d_tab, ai_tab = st.tabs([
                "Size", "Nucleus", "Profile", "3D model", "Commentary",
            ])

            with size_tab:
                labels = [label for _, label in SIZE_METRICS]
                choice = st.segmented_control("Size measured as", labels, default=labels[0],
                                              key="size_metric", label_visibility="collapsed")
                metric_key = dict((label, key) for key, label in SIZE_METRICS)[choice or labels[0]]
                chart(draw_scale, (8, 3.1), metric_key=metric_key, sample=inputs)

            with nucleus_tab:
                chart(draw_circles, (8, 3.9), sample=inputs)

            with profile_tab:
                chart(draw_profile, (8, 4.1), sample=inputs)

            with model3d_tab:
                model_tab(inputs, probability >= THRESHOLD)

            with ai_tab:
                saved = st.session_state.get("diagnosis")
                if saved is not None and saved["inputs"] == inputs:
                    with st.container(key="report"):
                        st.markdown(report_html(saved["report"]), unsafe_allow_html=True)
                else:
                    intro = st.empty()
                    intro.markdown(
                        '<div class="ai-intro">Get a short, clinician-style read of this case: '
                        '<b>assessment</b>, <b>key findings</b> and <b>next steps</b> worked out from the '
                        'reference dataset, with an impression written by a free AI model running on this '
                        'computer.</div>', unsafe_allow_html=True)
                    button = st.empty()
                    if button.button("Draft commentary", type="primary", icon=":material/edit_note:",
                                     use_container_width=True):
                        intro.empty()
                        button.empty()
                        with st.spinner("Reviewing the case..."):
                            report = diagnose(FIELDS, inputs, probability, THRESHOLD, stats)
                        st.session_state["diagnosis"] = {"inputs": inputs, "report": report}
                        with st.container(key="report"):
                            st.markdown(report_html(report), unsafe_allow_html=True)
