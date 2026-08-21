'''
Breast Cancer Detector - Streamlit app

Web version of detector_gui.py: same NeuralNetwork model (model.py) and
the same size/profile comparison plots (viz.py), running in the browser.
'''
import streamlit as st
from matplotlib.figure import Figure

from model import NeuralNetwork
from viz import DatasetStats, draw_scale, draw_circles, draw_profile, SIZE_METRICS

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

st.set_page_config(page_title="Breast Cancer Detector", page_icon=":stethoscope:", layout="centered")


@st.cache_resource
def get_model():
    return NeuralNetwork()


@st.cache_resource
def get_stats():
    return DatasetStats()


model = get_model()
stats = get_stats()

st.title("Breast Cancer Detector")
st.caption(
    "Enter the 10 mean cell-nuclei measurements from a fine needle aspirate "
    "to estimate whether a tumor is benign or malignant."
)

if st.button("Clear all fields"):
    for key, _ in FIELDS:
        st.session_state[key] = None
    st.session_state.pop("last_inputs", None)
    st.rerun()

with st.form("measurements"):
    st.subheader("Cell nuclei measurements")
    cols = st.columns(2)
    values = {}
    for i, (key, label) in enumerate(FIELDS):
        col = cols[i % 2]
        values[key] = col.number_input(
            label, min_value=0.0, value=None, step=0.001, format="%.5f", key=key,
            placeholder=f"e.g. {stats.mean[i]:.3f}",
        )
    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    missing = [label for key, label in FIELDS if values[key] is None]
    if missing:
        st.warning("Please fill in: " + ", ".join(missing))
    else:
        st.session_state["last_inputs"] = [values[key] for key, _ in FIELDS]

if "last_inputs" in st.session_state:
    inputs = st.session_state["last_inputs"]
    probability = model.calculate_outputs(inputs)[0]
    is_malignant = probability >= THRESHOLD

    if is_malignant:
        st.error(f"### MALIGNANT\nEstimated probability of malignancy: {probability:.2%}")
    else:
        st.success(f"### BENIGN\nEstimated probability of malignancy: {probability:.2%}")
    st.progress(min(1.0, max(0.0, probability)))

    st.subheader("Tumour size vs the dataset")
    metric_label = st.selectbox("Size measured as", [label for _, label in SIZE_METRICS])
    metric_key = next(k for k, l in SIZE_METRICS if l == metric_label)

    fig1 = Figure(figsize=(6, 2.6), dpi=120)
    ax1 = fig1.add_subplot(1, 1, 1)
    draw_scale(ax1, stats, metric_key, sample=inputs)
    fig1.tight_layout()
    st.pyplot(fig1)

    fig2 = Figure(figsize=(6, 4), dpi=120)
    ax2 = fig2.add_subplot(1, 1, 1)
    draw_circles(ax2, stats, sample=inputs)
    fig2.tight_layout()
    st.pyplot(fig2)

    fig3 = Figure(figsize=(6, 4), dpi=120)
    ax3 = fig3.add_subplot(1, 1, 1)
    draw_profile(ax3, stats, sample=inputs)
    fig3.tight_layout()
    st.pyplot(fig3)

st.caption(
    "Trained on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. "
    "RBF-kernel SVM. For educational purposes only — not a medical device."
)
