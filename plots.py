'''
Breast Cancer Detector - size / profile visualisation panel

Draws, next to the input form, three plots that answer the question
"how big or small is this tumour compared with the ones in the dataset?":

  1) Size scale      - where the sample sits on the benign / malignant ranges
  2) To-scale view   - the cell nucleus drawn against the average benign
                       and the average malignant nucleus
  3) Feature profile - every measurement as a standard score (how many
                       standard deviations away from the dataset average)

Note: the WDBC measurements describe the *cell nuclei* seen in the fine
needle aspirate image, not the physical size of the tumour mass in cm.
'''
import os
import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "breast-cancer.csv")

# model/GUI feature key -> column name used in breast-cancer.csv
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

# metrics offered in the "size measured as" selector
SIZE_METRICS = [
    ("radius_mean", "Radius (mean)"),
    ("perimeter_mean", "Perimeter (mean)"),
    ("area_mean", "Area (mean)"),
]

BENIGN = "#27ae60"
MALIGNANT = "#c0392b"
SAMPLE = "#1f4e79"
GRID = "#d5d8dc"
MUTED = "#7f8c8d"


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


class SizePanel(ttk.Frame):
    '''Matplotlib canvas showing the size plots. Call update_sample()
    after a prediction and clear_sample() to go back to the empty state.'''

    def __init__(self, master, stats, **kwargs):
        super().__init__(master, **kwargs)
        self.stats = stats
        self.sample = None
        self.probability = None
        self.metric = tk.StringVar(value=SIZE_METRICS[0][0])

        self._build_header()

        self.figure = Figure(figsize=(5.8, 7.4), dpi=100)
        self.figure.subplots_adjust(left=0.22, right=0.96, top=0.94, bottom=0.07, hspace=0.6)
        self.ax_scale = self.figure.add_subplot(3, 1, 1)
        self.ax_circle = self.figure.add_subplot(3, 1, 2)
        self.ax_profile = self.figure.add_subplot(3, 1, 3)

        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.redraw()

    def _build_header(self):
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 6))
        ttk.Label(header, text="Tumour size vs the dataset",
                  font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Label(header, text="Size as:").pack(side="left", padx=(12, 4))

        box = ttk.Combobox(header, width=18, state="readonly",
                           values=[label for _, label in SIZE_METRICS])
        box.current(0)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", self._on_metric_change)
        self._metric_box = box

    def _on_metric_change(self, _event=None):
        label = self._metric_box.get()
        for key, text in SIZE_METRICS:
            if text == label:
                self.metric.set(key)
                break
        self.redraw()

    # ---------------------------------------------------------------- API

    def update_sample(self, values, probability):
        self.sample = np.asarray(values, dtype=float)
        self.probability = probability
        self.redraw()

    def clear_sample(self):
        self.sample = None
        self.probability = None
        self.redraw()

    # ------------------------------------------------------------ drawing

    def redraw(self):
        for axis in (self.ax_scale, self.ax_circle, self.ax_profile):
            axis.clear()
        self._draw_scale(self.ax_scale)
        self._draw_circles(self.ax_circle)
        self._draw_profile(self.ax_profile)
        self.canvas.draw_idle()

    def _sample_value(self, key):
        if self.sample is None:
            return None
        return float(self.sample[FEATURE_ORDER.index(key)])

    def _draw_scale(self, ax):
        key = self.metric.get()
        label = dict(SIZE_METRICS)[key]
        spread = self.stats.spread(key)

        for y, (name, colour) in enumerate((("benign", BENIGN), ("malignant", MALIGNANT))):
            band = spread[name]
            ax.plot([band["low"], band["high"]], [y, y], color=colour, linewidth=1.2, zorder=2)
            ax.barh(y, band["q3"] - band["q1"], left=band["q1"], height=0.42,
                    color=colour, alpha=0.35, zorder=3)
            ax.plot([band["median"], band["median"]], [y - 0.21, y + 0.21],
                    color=colour, linewidth=2.4, zorder=4)

        value = self._sample_value(key)
        if value is not None:
            ax.axvline(value, color=SAMPLE, linewidth=2.0, linestyle="--", zorder=5)
            ax.plot([value], [1.45], marker="v", color=SAMPLE, markersize=9, zorder=6)
            percentile = self.stats.percentile(key, value)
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

    def _draw_circles(self, ax):
        benign_r = float(self.stats.benign_mean[FEATURE_ORDER.index("radius_mean")])
        malignant_r = float(self.stats.malignant_mean[FEATURE_ORDER.index("radius_mean")])
        sample_r = self._sample_value("radius_mean")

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

    def _draw_profile(self, ax):
        positions = np.arange(len(FEATURE_ORDER))
        benign_z = self.stats.z_scores(self.stats.benign_mean)
        malignant_z = self.stats.z_scores(self.stats.malignant_mean)
        reach = 3.0

        if self.sample is not None:
            sample_z = self.stats.z_scores(self.sample)
            colours = [MALIGNANT if z >= 0 else BENIGN for z in sample_z]
            ax.barh(positions, sample_z, color=colours, alpha=0.65, height=0.6, zorder=3)
            reach = max(reach, float(np.max(np.abs(sample_z))) * 1.15)

        ax.plot(malignant_z, positions, linestyle="none", marker="|", markersize=11,
                markeredgewidth=2, color=MALIGNANT, zorder=4, label="malignant avg")
        ax.plot(benign_z, positions, linestyle="none", marker="|", markersize=11,
                markeredgewidth=2, color=BENIGN, zorder=4, label="benign avg")

        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title("Every measurement vs the dataset average", fontsize=9,
                     color=SAMPLE if self.sample is not None else MUTED, pad=8)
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
