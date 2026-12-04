'''
Breast Cancer Detector - Streamlit app

Web version of detector_gui.py: same model (model.py), the same comparison
plots (viz.py) and the AI suggested diagnosis (ai_diagnosis.py), laid out on
a single screen: measurements on the left, results on the right.
'''
import base64
import html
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

THRESHOLD = 0.5


STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap');

:root {
    /* soft lavender palette: one violet accent for the interface, berry for malignant, slate blue for benign */
    --bg: #ece4f6; --card: #ffffff; --ink: #261d33; --ink-2: #544a63; --muted: #8d859b;
    --line: #e3d9ef; --field: #f4f0f9;
    --accent: #6c3fa3; --accent-dark: #57318a; --accent-soft: #f1eaf9;
    --red: #ad2f63; --red-soft: #f9e9f0; --blue: #3e6487; --blue-soft: #ebf1f7;
    --sans: 'Inter', 'Segoe UI', sans-serif; --serif: 'Source Serif 4', Georgia, serif;
}
.stApp {
    background:
        radial-gradient(60rem 34rem at 100% -10%, rgba(108, 63, 163, 0.18), transparent 70%),
        radial-gradient(50rem 30rem at -10% 110%, rgba(173, 47, 99, 0.10), transparent 70%),
        var(--bg);
    background-attachment: fixed;
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button p { font-family: var(--sans); color: var(--ink); }
header[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"] { padding: 2rem 3rem 0.5rem; max-width: 1480px; }
[data-testid="stVerticalBlock"] { gap: 0.7rem; }

/* header */
.mast { margin-bottom: 0.9rem; }
.mast-title {
    font-family: var(--serif); font-weight: 600; font-size: 2rem; line-height: 1; letter-spacing: 0.06em;
    color: var(--ink); white-space: nowrap;
}
.mast-title span {
    background: linear-gradient(120deg, var(--ink) 10%, var(--accent) 90%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
/* the ribbon logo stands in for the first A: sized to the capitals, sitting on the baseline */
.mast-title img {
    height: 0.86em; width: 0.86em; vertical-align: -0.06em; margin: 0 0.06em 0 0.04em; border-radius: 50%;
    box-shadow: 0 2px 8px -2px rgba(108, 63, 163, 0.55);
}
.mast-sub { font-size: 0.86rem; color: var(--muted); margin-top: 0.4rem; }

/* form card */
.st-key-sheet {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 1.3rem 1.4rem 1.2rem;
    box-shadow: 0 10px 30px -18px rgba(67, 36, 111, 0.35);
}
.section-label { font-size: 0.8rem; font-weight: 600; color: var(--ink); margin-bottom: 0.5rem; padding-bottom: 0.6rem; border-bottom: 1px solid var(--line); }
.section-label span { font-weight: 400; color: var(--muted); margin-left: 0.4rem; }

[data-testid="stWidgetLabel"] p { font-size: 0.8rem !important; color: var(--ink-2) !important; }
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
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Rubik+Mono+One&display=swap');

header[data-testid="stHeader"] { display: none; }
.stApp {
    background: #07050f;
    overflow: hidden;
}
/* soft, drifting colour blobs behind the glass card */
.stApp::before {
    content: ""; position: fixed; inset: -20%; z-index: 0; pointer-events: none;
    background:
        radial-gradient(28% 32% at 30% 40%, rgba(168, 85, 247, 0.55), transparent 70%),
        radial-gradient(26% 30% at 52% 55%, rgba(236, 72, 153, 0.42), transparent 70%),
        radial-gradient(30% 34% at 70% 35%, rgba(129, 140, 248, 0.45), transparent 70%),
        radial-gradient(34% 38% at 82% 70%, rgba(124, 58, 237, 0.45), transparent 70%),
        radial-gradient(24% 26% at 18% 75%, rgba(251, 146, 60, 0.25), transparent 70%);
    filter: blur(40px);
    animation: drift 18s ease-in-out infinite alternate;
}
/* faint network grid */
.stApp::after {
    content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background-image:
        radial-gradient(circle, rgba(196, 181, 253, 0.35) 1.2px, transparent 1.6px);
    background-size: 46px 46px;
    -webkit-mask-image: radial-gradient(ellipse at center, transparent 35%, #000 85%);
            mask-image: radial-gradient(ellipse at center, transparent 35%, #000 85%);
    opacity: 0.55;
}
@keyframes drift {
    0%   { transform: translate(0, 0) scale(1); }
    50%  { transform: translate(-3%, 2%) scale(1.06); }
    100% { transform: translate(3%, -2%) scale(1.02); }
}
[data-testid="stMainBlockContainer"] {
    position: relative; z-index: 1; padding: 9vh 1.5rem 2rem; max-width: 1000px;
}

/* glass card */
.st-key-landing {
    position: relative; overflow: hidden; text-align: center;
    padding: 2.2rem 3rem 2rem; border-radius: 40px;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.28);
    backdrop-filter: blur(22px) saturate(140%);
    -webkit-backdrop-filter: blur(22px) saturate(140%);
    box-shadow: 0 30px 80px -20px rgba(0, 0, 0, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.25);
    animation: rise 0.8s cubic-bezier(.2, .8, .2, 1) both;
}
.st-key-landing::before {
    content: ""; position: absolute; inset: 0; z-index: -1; pointer-events: none;
    background:
        radial-gradient(35% 45% at 45% 35%, rgba(192, 132, 252, 0.42), transparent 70%),
        radial-gradient(30% 40% at 60% 60%, rgba(236, 72, 153, 0.30), transparent 70%),
        radial-gradient(35% 45% at 80% 40%, rgba(129, 140, 248, 0.32), transparent 70%);
    filter: blur(30px);
}
.st-key-landing [data-testid="stVerticalBlock"] { gap: 0.9rem; align-items: center; }
@keyframes rise { from { opacity: 0; transform: translateY(24px) scale(0.98); } to { opacity: 1; transform: none; } }

/* wordmark: M (ribbon logo) MMOSA, the logo standing in for the first A */
.m-title {
    font-family: 'Rubik Mono One', 'Poppins', sans-serif; font-size: clamp(2.6rem, 7vw, 4.6rem);
    line-height: 1.05; margin: 0.3rem 0 0; letter-spacing: 0.02em; white-space: nowrap;
    filter: drop-shadow(0 4px 0 #2a0b3d) drop-shadow(0 0 18px rgba(192, 132, 252, 0.5));
}
.m-title span {
    background: linear-gradient(180deg, #ffffff 0%, #f5d0fe 40%, #c084fc 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
    -webkit-text-stroke: 2px #2a0b3d;
}
.m-title img {
    height: 0.92em; width: 0.92em; vertical-align: -0.1em; margin: 0 0.04em; border-radius: 50%;
    animation: glow 3.5s ease-in-out infinite;
}
@keyframes glow {
    0%, 100% { box-shadow: 0 0 0 2px #2a0b3d, 0 0 18px rgba(236, 72, 153, 0.45); }
    50%      { box-shadow: 0 0 0 2px #2a0b3d, 0 0 34px rgba(168, 85, 247, 0.8); }
}
.m-tag {
    display: inline-block; font-family: 'Poppins', sans-serif; font-size: 0.78rem; font-weight: 600;
    letter-spacing: 0.04em; text-transform: uppercase; color: #fff;
    padding: 0.28rem 0.9rem; border-radius: 999px;
    background: linear-gradient(90deg, #7c3aed, #c026d3);
    box-shadow: 0 4px 14px -4px rgba(192, 38, 211, 0.8);
}
.m-desc {
    font-family: 'Poppins', sans-serif; font-size: 1.12rem; font-weight: 500; line-height: 1.5;
    color: #fff; max-width: 38rem; margin: 0.6rem auto 0.2rem;
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.55);
}
.m-foot {
    font-family: 'Poppins', sans-serif; font-size: 0.95rem; font-weight: 500; color: #fff;
    text-shadow: 0 2px 8px rgba(0, 0, 0, 0.6); margin-top: 0.4rem;
}

/* ENTER button */
.st-key-enter, .st-key-enter > div { display: flex; justify-content: center; width: 100%; }
.st-key-enter button {
    font-family: 'Poppins', sans-serif; min-width: 11rem; min-height: 4.2rem; padding: 0 2.2rem;
    border: none; border-radius: 4px; color: #fff;
    background: linear-gradient(180deg, #1e1b4b 0%, #6d28d9 55%, #c026d3 100%);
    clip-path: polygon(6% 0, 100% 0, 94% 100%, 0 100%);
    box-shadow: 0 0 30px rgba(192, 38, 211, 0.6);
    transition: transform 0.15s ease, filter 0.15s ease;
}
.st-key-enter button p {
    font-size: 2rem !important; font-weight: 800; letter-spacing: 0.04em;
    text-shadow: 0 0 12px rgba(255, 255, 255, 0.9), 0 0 24px rgba(216, 180, 254, 0.8);
}
.st-key-enter button:hover { color: #fff; filter: brightness(1.2); transform: translateY(-2px) scale(1.03); }
.st-key-enter button:active { transform: scale(0.98); }
.st-key-enter button:focus:not(:active) { color: #fff; }

@media (max-width: 640px) {
    .st-key-landing { padding: 1.6rem 1.2rem; border-radius: 28px; }
    .m-desc { font-size: 0.98rem; }
}
</style>
"""

LOGO_PATH = Path(__file__).parent / "ribbon-logo.png"


@st.cache_resource
def logo_data_uri(size=192):
    '''The ribbon logo, scaled down once and inlined so it can sit inside the wordmark.'''
    from io import BytesIO

    from PIL import Image

    with Image.open(LOGO_PATH) as image:
        image = image.convert("RGBA")
        image.thumbnail((size, size), Image.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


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
{wordmark("m-title")}
<div class="m-tag">Intelligent Breast Health Analytics</div>
<div class="m-desc">An integrated machine-learning framework designed to support breast cancer
malignancy prediction and optimized screening through intelligent data analysis.</div>
""", unsafe_allow_html=True)
        st.button("ENTER", key="enter", on_click=enter_system)
        st.markdown('<div class="m-foot">Precision-driven insights. Smarter screening. '
                    'Informed decisions.</div>', unsafe_allow_html=True)


st.set_page_config(page_title="MAMMOSA · Breast Cancer Detector", page_icon=str(LOGO_PATH), layout="wide")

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


def model_viewer(glb):
    '''Show a GLB model in an orbitable viewer (drag to turn, scroll to zoom).'''
    data = base64.b64encode(glb).decode()
    components.html(f"""
<script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js"></script>
<style>
  body {{ margin: 0; }}
  model-viewer {{ width: 100%; height: 440px; border-radius: 12px; border: 1px solid #4a1f2c;
    background: radial-gradient(circle at 50% 45%, #6b2f3c, #3a1820 55%, #1c0b10 100%); --poster-color: transparent; }}
</style>
<model-viewer id="mv" camera-controls auto-rotate auto-rotate-delay="0" rotation-per-second="18deg"
  shadow-intensity="0.8" exposure="1.05" environment-image="neutral" touch-action="pan-y"></model-viewer>
<script>
  const bytes = Uint8Array.from(atob("{data}"), c => c.charCodeAt(0));
  document.getElementById("mv").src = URL.createObjectURL(new Blob([bytes], {{type: "model/gltf-binary"}}));
</script>""", height=450)


def size_baseline(radius):
    '''Rings like the 2D nucleus view: this case drawn to scale against the average benign
    (blue, dashed) and average malignant (red, dashed) radius. Reaching the red ring puts the
    size in the malignant range.'''
    index = list(CSV_COLUMN).index("radius_mean")
    benign_r = float(stats.benign_mean[index])
    malignant_r = float(stats.malignant_mean[index])
    scale = 62 / max(benign_r, malignant_r, radius)

    def ring(r, colour, extra):
        return '<circle cx="70" cy="70" r="{:.1f}" stroke="{}" stroke-width="1.6" {}/>'.format(
            r * scale, colour, extra)

    rings = ('<svg width="140" height="140" viewBox="0 0 140 140" style="flex:none">'
             + ring(radius, "#6c3fa3", 'fill="#6c3fa3" fill-opacity="0.16"')
             + ring(malignant_r, "#ad2f63", 'fill="none" stroke-dasharray="4 3"')
             + ring(benign_r, "#3e6487", 'fill="none" stroke-dasharray="4 3"')
             + '</svg>')

    if radius >= malignant_r:
        state = ('var(--red)', 'Malignant range: the nucleus reaches the red ring '
                 '(radius {:.1f} vs malignant average {:.1f}).'.format(radius, malignant_r))
    else:
        state = ('var(--blue)', 'Benign range: the nucleus stays inside the red ring '
                 '(radius {:.1f} vs malignant average {:.1f}).'.format(radius, malignant_r))
    verdict = (
        '<div style="margin-top:0.45rem;font-size:0.82rem;font-weight:600;color:{}">{}</div>'
        '<div class="chip"><span style="color:var(--red)">- - avg malignant {:.1f}</span> &nbsp; '
        '<span style="color:var(--blue)">- - avg benign {:.1f}</span> &nbsp; '
        '<span style="color:var(--accent)">● this case {:.1f}</span></div>'
        '<div class="chip" style="margin-top:0.35rem;font-style:italic">Note: this ring compares size only. '
        'The final result (benign or malignant) comes from all 10 measurements together, so it can differ '
        'from the size range shown here.</div>').format(
            state[0], state[1], malignant_r, benign_r, radius)
    return rings, verdict


def model_tab(inputs, malignant):
    prompt = tripo3d.build_prompt(FIELDS, inputs, stats, malignant)
    glb = tripo3d.cached(prompt)
    labels = dict(FIELDS)
    values = dict(zip((key for key, _ in FIELDS), inputs))
    measured = " · ".join("{} {:g}".format(html.escape(labels[key]), float(values[key]))
                          for key in tripo3d.SIZE_FIELDS)
    rings, verdict = size_baseline(float(values["radius_mean"]))
    st.markdown(
        '<div style="display:flex;gap:1.1rem;align-items:center">{rings}<div>'
        '<div class="r-label" style="margin-top:0">Nuclear Size: {size}</div>'
        '<div class="chip">{measured}<br>The model\'s size reflects these three measurements only; the other '
        'seven shape its outline, surface, texture and symmetry.</div>{verdict}</div></div>'.format(
            rings=rings, verdict=verdict, measured=measured,
            size=tripo3d.SIZE_LABELS[tripo3d.size_band(FIELDS, inputs, stats)]),
        unsafe_allow_html=True)
    if glb is not None:
        model_viewer(glb)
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
        st.markdown('<div class="section-label">Nuclear measurements<span>mean values</span></div>',
                    unsafe_allow_html=True)
        cols = st.columns(2)
        values = {}
        for i, (key, label) in enumerate(FIELDS):
            # values live in session state (Clear and the examples write them),
            # so the widget must not also be given a default value
            st.session_state.setdefault(key, None)
            values[key] = cols[i % 2].number_input(
                label.replace(" (mean)", ""), min_value=0.0, step=0.001, format="%g", key=key,
                placeholder=f"avg {stats.mean[i]:.4g}",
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

    st.markdown('<div class="footnote">RBF-kernel SVM trained on the Wisconsin Diagnostic Breast Cancer '
                'dataset. For educational purposes only, not a medical device.</div>',
                unsafe_allow_html=True)

if predicted:
    missing = [label for key, label in FIELDS if values[key] is None]
    if missing:
        st.toast("Please fill in: " + ", ".join(missing), icon=":material/warning:")
    else:
        st.session_state["last_inputs"] = [values[key] for key, _ in FIELDS]

with right:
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
