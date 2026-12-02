'''
Breast Cancer Detector - dataset comparison plots (Streamlit-friendly)

Same visualisations as the desktop GUI's SizePanel (detector_gui.py /
plots.py), redrawn as plain matplotlib Figures so they can be rendered
with st.pyplot() instead of being embedded in a Tkinter canvas.
'''
import os
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "breast-cancer.csv")

# model/app feature key -> column name used in breast-cancer.csv
CSV_COLUMN = {
    "radius_mean": "radius_mean",
    "texture_mean": "texture_mean",
    "perimeter_mean": "perimeter_mean",
    "area_mean": "area_mean",
    "smoothness_mean": "smoothness_mean",
    "compactness_mean": "compactness_mean",
    "concavity_mean": "concavity_mean",
    "concave_points_mean": "concave points_mean",
    "symmetry_mean": "symmetry_mean",
    "fractal_dimension_mean": "fractal_dimension_mean",
}

FEATURE_ORDER = list(CSV_COLUMN.keys())

SHORT_LABELS = [
    "Radius", "Texture", "Perimeter", "Area", "Smoothness",
    "Compactness", "Concavity", "Concave pts", "Symmetry", "Fractal dim",
]

SIZE_METRICS = [
    ("radius_mean", "Radius (mean)"),
    ("perimeter_mean", "Perimeter (mean)"),
    ("area_mean", "Area (mean)"),
]

# soft lavender palette matching .streamlit/config.toml and app.py
BENIGN = "#3e6487"
MALIGNANT = "#ad2f63"
SAMPLE = "#6c3fa3"
GRID = "#ece7f2"
MUTED = "#8d859b"
CARD = "#ffffff"
TEXT = "#261d33"

# use with matplotlib.rc_context() while creating and drawing a figure
CHART_STYLE = {
    "figure.facecolor": CARD,
    "axes.facecolor": CARD,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "legend.facecolor": CARD,
    "legend.edgecolor": GRID,
    "legend.labelcolor": TEXT,
    "font.family": ["Segoe UI", "DejaVu Sans"],
}


class DatasetStats:
    '''Summary statistics of breast-cancer.csv, used as the reference
    scale that a predicted sample is drawn against.'''

    def __init__(self, csv_path=CSV_PATH):
        frame = pd.read_csv(csv_path)
        self.all = frame
        self.benign = frame[frame["diagnosis"] == "B"]
        self.malignant = frame[frame["diagnosis"] == "M"]

        columns = [CSV_COLUMN[key] for key in FEATURE_ORDER]
        self.mean = self.all[columns].mean().values
        self.std = self.all[columns].std().values
        self.benign_mean = self.benign[columns].mean().values
        self.malignant_mean = self.malignant[columns].mean().values

    def spread(self, key):
        '''Median, inter-quartile box and 5-95% whiskers, per class.'''
        column = CSV_COLUMN[key]
        out = {}
        for name, frame in (("benign", self.benign), ("malignant", self.malignant)):
            values = frame[column]
            out[name] = {
                "low": values.quantile(0.05),
                "q1": values.quantile(0.25),
                "median": values.median(),
                "q3": values.quantile(0.75),
                "high": values.quantile(0.95),
            }
        return out

    def percentile(self, key, value):
        '''Percentage of tumours in the dataset that are smaller than value.'''
        column = self.all[CSV_COLUMN[key]].values
        return 100.0 * float(np.mean(column < value))

    def z_scores(self, values):
        return (np.asarray(values, dtype=float) - self.mean) / self.std


def draw_scale(ax, stats, metric_key, sample=None):
    label = dict(SIZE_METRICS)[metric_key]
    spread = stats.spread(metric_key)

    for y, (name, colour) in enumerate((("benign", BENIGN), ("malignant", MALIGNANT))):
        band = spread[name]
        ax.plot([band["low"], band["high"]], [y, y], color=colour, linewidth=1.2, zorder=2)
        ax.barh(y, band["q3"] - band["q1"], left=band["q1"], height=0.42,
                color=colour, alpha=0.35, zorder=3)
        ax.plot([band["median"], band["median"]], [y - 0.21, y + 0.21],
                color=colour, linewidth=2.4, zorder=4)

    if sample is not None:
        value = float(sample[FEATURE_ORDER.index(metric_key)])
        ax.axvline(value, color=SAMPLE, linewidth=2.0, linestyle="--", zorder=5)
        ax.plot([value], [1.45], marker="v", color=SAMPLE, markersize=9, zorder=6)
        percentile = stats.percentile(metric_key, value)
        ax.set_title("This case: {:.5g}  -  bigger than {:.0f}% of all cases".format(
            value, percentile), fontsize=9, color=SAMPLE, pad=8)
    else:
        ax.set_title("Enter measurements and press Predict", fontsize=9, color=MUTED, pad=8)

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Benign\ncases", "Malignant\ncases"], fontsize=8)
    ax.set_ylim(-0.6, 1.7)
    ax.set_xlabel(label + "   (box = middle 50%, line = 5-95% of cases)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def draw_circles(ax, stats, sample=None):
    benign_r = float(stats.benign_mean[FEATURE_ORDER.index("radius_mean")])
    malignant_r = float(stats.malignant_mean[FEATURE_ORDER.index("radius_mean")])
    sample_r = float(sample[FEATURE_ORDER.index("radius_mean")]) if sample is not None else None

    largest = max(benign_r, malignant_r, sample_r or 0.0)
    limit = largest * 1.15 + 1.0

    ax.add_patch(Circle((0, 0), malignant_r, fill=False, edgecolor=MALIGNANT,
                        linestyle="--", linewidth=1.4))
    ax.add_patch(Circle((0, 0), benign_r, fill=False, edgecolor=BENIGN,
                        linestyle="--", linewidth=1.4))

    # key in the corner rather than on the rings, which sit on top of
    # each other whenever the sample is close to one of the averages
    key_lines = [("avg malignant {:.1f}".format(malignant_r), MALIGNANT),
                 ("avg benign {:.1f}".format(benign_r), BENIGN)]

    if sample_r is not None:
        ax.add_patch(Circle((0, 0), sample_r, facecolor=SAMPLE, alpha=0.18,
                            edgecolor=SAMPLE, linewidth=2.0))
        key_lines.insert(0, ("this case {:.1f}".format(sample_r), SAMPLE))
        ax.set_title("Nucleus drawn to scale  -  {:.2f}x the average benign radius".format(
            sample_r / benign_r), fontsize=9, color=SAMPLE, pad=8)
    else:
        ax.set_title("Nucleus size, drawn to scale", fontsize=9, color=MUTED, pad=8)

    for i, (text, colour) in enumerate(key_lines):
        ax.text(0.0, 0.99 - 0.065 * i, text, transform=ax.transAxes,
                color=colour, fontsize=8, va="top", ha="left")

    # datalim keeps the full width of the subplot, so the key on the
    # left never lands on top of the rings
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_ylim(-limit, limit)
    ax.axis("off")


def draw_profile(ax, stats, sample=None):
    positions = np.arange(len(FEATURE_ORDER))
    benign_z = stats.z_scores(stats.benign_mean)
    malignant_z = stats.z_scores(stats.malignant_mean)
    reach = 3.0

    if sample is not None:
        sample_z = stats.z_scores(sample)
        colours = [MALIGNANT if z >= 0 else BENIGN for z in sample_z]
        ax.barh(positions, sample_z, color=colours, alpha=0.65, height=0.6, zorder=3)
        reach = max(reach, float(np.max(np.abs(sample_z))) * 1.15)

    ax.plot(malignant_z, positions, linestyle="none", marker="|", markersize=11,
            markeredgewidth=2, color=MALIGNANT, zorder=4, label="malignant avg")
    ax.plot(benign_z, positions, linestyle="none", marker="|", markersize=11,
            markeredgewidth=2, color=BENIGN, zorder=4, label="benign avg")

    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_title("Every measurement vs the dataset average", fontsize=9,
                 color=SAMPLE if sample is not None else MUTED, pad=8)
    ax.set_yticks(positions)
    ax.set_yticklabels(SHORT_LABELS, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-reach, reach)
    ax.set_xlabel("standard deviations from the dataset average", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, loc="best", framealpha=0.9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
