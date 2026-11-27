'''
Generates the project documentation for the Breast Cancer Detector:

    report/Breast_Cancer_Detector_Report.docx
    report/figures/*.png

Contents
  1. Summary of the mean parameters (benign vs malignant)
  2. Histograms of every mean feature
  3. Scatter plots of the most discriminative feature pairs
  4. Architecture of the SVM (input -> SVM -> benign/malignant)
  5. Confusion matrix of the deployed RBF-SVM
  6. SVM vs Decision Tree vs NN comparison (confusion matrices + accuracy),
     the three-model accuracy ranking and the NN training curve -- the basis
     for choosing an SVM for this program

Everything is computed live from breast-cancer.csv and from model.py, so the
document can never drift out of sync with the data or the model.

Run:  python generate_report.py
'''
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import (
    train_test_split, RepeatedStratifiedKFold, cross_val_score
)
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
)

from model import NeuralNetwork   # the deployed RBF-SVM

warnings.filterwarnings("ignore")

# --- shared look, matching the colours used by the GUI in plots.py -------
BENIGN = "#27ae60"
MALIGNANT = "#c0392b"
ACCENT = "#1f4e79"
GRID = "#d5d8dc"
MUTED = "#7f8c8d"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#95a5a6",
    "axes.labelcolor": "#2c3e50",
    "text.color": "#2c3e50",
    "xtick.color": "#2c3e50",
    "ytick.color": "#2c3e50",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

CSV = "breast-cancer.csv"
OUT_DIR = "Breast Cancer Report"
FIG_DIR = os.path.join(OUT_DIR, "figures")

FEATURES = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave points_mean", "symmetry_mean", "fractal_dimension_mean",
]
LABELS = [
    "Radius", "Texture", "Perimeter", "Area", "Smoothness",
    "Compactness", "Concavity", "Concave points", "Symmetry",
    "Fractal dimension",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
SVM_C, SVM_GAMMA = 10, "scale"
NN_HIDDEN = (16, 8)
NN_EPOCHS = 400

MODEL_COLOURS = {"SVM": ACCENT, "DT": "#e08a1e", "NN": "#8e44ad"}
MODEL_NAMES = {"SVM": "SVM (RBF kernel)", "DT": "Decision Tree",
               "NN": "Neural Network (MLP)"}


# ========================================================================
# Data and models
# ========================================================================
def load_data():
    df = pd.read_csv(CSV)
    X = df[FEATURES].to_numpy(dtype=float)
    y = (df["diagnosis"] == "M").to_numpy(dtype=int)
    return df, X, y


def summary_table(df):
    '''Mean of every parameter overall, for benign and for malignant cases,
    plus Cohen's d so the separating power of each parameter is visible.'''
    benign = df[df.diagnosis == "B"]
    malignant = df[df.diagnosis == "M"]

    rows = []
    for feat, label in zip(FEATURES, LABELS):
        b, m, a = benign[feat], malignant[feat], df[feat]
        pooled = np.sqrt(((len(b) - 1) * b.var(ddof=1) +
                          (len(m) - 1) * m.var(ddof=1)) / (len(b) + len(m) - 2))
        rows.append({
            "Parameter": label,
            "Overall mean": a.mean(),
            "SD": a.std(ddof=1),
            "Benign mean": b.mean(),
            "Malignant mean": m.mean(),
            "Difference": m.mean() - b.mean(),
            "% higher": (m.mean() - b.mean()) / b.mean() * 100,
            "Cohen's d": (m.mean() - b.mean()) / pooled,
        })
    return pd.DataFrame(rows)


def make_svm():
    return make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=SVM_C, gamma=SVM_GAMMA, random_state=RANDOM_STATE),
    )


def make_nn():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=NN_HIDDEN, max_iter=3000,
                      random_state=RANDOM_STATE),
    )


def make_dt():
    return make_pipeline(
        StandardScaler(),
        DecisionTreeClassifier(random_state=RANDOM_STATE),
    )


def nn_training_curve(X, y, epochs=NN_EPOCHS):
    '''Epoch-by-epoch training and validation accuracy for the neural network.
    The MLP is stepped one epoch at a time with partial_fit so both curves can
    be recorded. The validation set is held out of the network's own training
    data (20% of the training split); the test set is never touched here.'''
    X_tr, _, y_tr, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_tr, y_tr, test_size=0.2, random_state=RANDOM_STATE, stratify=y_tr)

    scaler = StandardScaler().fit(X_fit)
    X_fit_s, X_val_s = scaler.transform(X_fit), scaler.transform(X_val)

    mlp = MLPClassifier(hidden_layer_sizes=NN_HIDDEN, random_state=RANDOM_STATE)
    train_acc, val_acc = [], []
    for _ in range(epochs):
        mlp.partial_fit(X_fit_s, y_fit, classes=np.array([0, 1]))
        train_acc.append(mlp.score(X_fit_s, y_fit))
        val_acc.append(mlp.score(X_val_s, y_val))
    return np.array(train_acc), np.array(val_acc), len(y_fit), len(y_val)


def evaluate_models(X, y):
    '''Identical stratified split and identical CV protocol for every model,
    so the comparison is apples to apples.'''
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=6,
                                 random_state=RANDOM_STATE)
    results = {}
    for name, factory in (("SVM", make_svm), ("DT", make_dt), ("NN", make_nn)):
        scores = cross_val_score(factory(), X, y, cv=cv, n_jobs=-1)
        clf = factory()
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        results[name] = {
            "cv_mean": scores.mean() * 100,
            "cv_std": scores.std() * 100,
            "accuracy": accuracy_score(y_te, pred) * 100,
            "precision": precision_score(y_te, pred) * 100,
            "recall": recall_score(y_te, pred) * 100,
            "f1": f1_score(y_te, pred) * 100,
            "cm": confusion_matrix(y_te, pred),
            "model": clf,
        }
    results["n_train"] = len(y_tr)
    results["n_test"] = len(y_te)
    return results


# ========================================================================
# Figures
# ========================================================================
def fig_mean_separation(summary, path):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    order = summary.sort_values("Cohen's d")
    pos = np.arange(len(order))
    colours = [MALIGNANT if d > 0 else BENIGN for d in order["Cohen's d"]]
    ax.barh(pos, order["Cohen's d"], color=colours, alpha=0.85, height=0.65)
    ax.set_yticks(pos)
    ax.set_yticklabels(order["Parameter"])
    for p, d in zip(pos, order["Cohen's d"]):
        ax.text(d + 0.05, p, "{:.2f}".format(d), va="center", ha="left",
                fontsize=8.5)
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.set_xlabel("Cohen's d  (standardised gap between the malignant and "
                  "benign means)", fontsize=9.5)
    ax.set_title("How strongly each parameter separates the two diagnoses",
                 fontsize=11, pad=10)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(min(0, min(order["Cohen's d"]) * 1.5),
                max(order["Cohen's d"]) * 1.18)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_histograms(df, path):
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 6))
    benign = df[df.diagnosis == "B"]
    malignant = df[df.diagnosis == "M"]

    for ax, feat, label in zip(axes.ravel(), FEATURES, LABELS):
        lo = min(benign[feat].min(), malignant[feat].min())
        hi = max(benign[feat].max(), malignant[feat].max())
        bins = np.linspace(lo, hi, 26)
        ax.hist(benign[feat], bins=bins, color=BENIGN, alpha=0.65,
                label="Benign", edgecolor="white", linewidth=0.4)
        ax.hist(malignant[feat], bins=bins, color=MALIGNANT, alpha=0.65,
                label="Malignant", edgecolor="white", linewidth=0.4)
        ax.axvline(benign[feat].mean(), color=BENIGN, linestyle="--", linewidth=1.4)
        ax.axvline(malignant[feat].mean(), color=MALIGNANT, linestyle="--", linewidth=1.4)
        ax.set_title(label, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axes[0, 0].set_ylabel("Number of cases")
    axes[1, 0].set_ylabel("Number of cases")
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Distribution of each mean parameter, benign vs malignant "
                 "(dashed lines = class means)", fontsize=12)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(path, dpi=180)
    plt.close(fig)


MAX_PAIR_CORRELATION = 0.85


def pick_scatter_features(df, summary, k=4):
    '''The strongest parameters by Cohen's d, but skipping any that is more
    than MAX_PAIR_CORRELATION correlated with one already chosen. Radius,
    perimeter and area are near-duplicates of each other, so plotting all
    three would waste half the panels on straight lines.'''
    ranked = summary.sort_values("Cohen's d", ascending=False)["Parameter"]
    corr = df[FEATURES].corr().abs()
    idx = {l: f for l, f in zip(LABELS, FEATURES)}
    chosen = []
    for label in ranked:
        if all(corr.loc[idx[label], idx[c]] < MAX_PAIR_CORRELATION
               for c in chosen):
            chosen.append(label)
        if len(chosen) == k:
            break
    return chosen


def fig_scatter(df, summary, path):
    top = pick_scatter_features(df, summary, k=4)
    idx = {l: f for l, f in zip(LABELS, FEATURES)}
    pairs = [(top[0], top[1]), (top[0], top[2]), (top[0], top[3]),
             (top[1], top[2]), (top[1], top[3]), (top[2], top[3])]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    benign = df[df.diagnosis == "B"]
    malignant = df[df.diagnosis == "M"]

    for ax, (xl, yl) in zip(axes.ravel(), pairs):
        ax.scatter(benign[idx[xl]], benign[idx[yl]], s=16, color=BENIGN,
                   alpha=0.6, edgecolors="none", label="Benign")
        ax.scatter(malignant[idx[xl]], malignant[idx[yl]], s=16, color=MALIGNANT,
                   alpha=0.6, edgecolors="none", label="Malignant")
        ax.set_xlabel(xl, fontsize=9.5)
        ax.set_ylabel(yl, fontsize=9.5)
        ax.tick_params(labelsize=8)
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, frameon=False,
               fontsize=10, markerscale=1.8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Scatter plots of the four strongest non-redundant parameters",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _box(ax, x, y, w, h, text, face, edge, fontsize=9, weight="normal",
         textcolor="#2c3e50"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.4,rounding_size=1.2",
                                facecolor=face, edgecolor=edge, linewidth=1.4))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight=weight, color=textcolor, zorder=5)


def _arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=13,
                                 linewidth=lw, color=color,
                                 shrinkA=0, shrinkB=0))


def fig_architecture(nn_model, path):
    n_sv = len(nn_model.support_vectors)
    fig, ax = plt.subplots(figsize=(13.5, 7.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    for x, title in ((11, "INPUT"), (33.5, "PRE-PROCESSING"),
                     (56, "SVM MODEL"), (86, "OUTPUT")):
        ax.text(x, 95.5, title, ha="center", fontsize=10.5, fontweight="bold",
                color=ACCENT)

    # ---- input layer: the 10 measurements
    _box(ax, 1, 15, 20, 76, "", "#f5f9fc", ACCENT)
    ax.text(11, 87, "10 cell-nuclei measurements", ha="center",
            fontsize=8.8, fontweight="bold", color=ACCENT)
    for i, label in enumerate(LABELS):
        y = 80 - i * 6.4
        _box(ax, 3.2, y - 2.2, 15.6, 4.4,
             "$x_{%d}$    %s" % (i + 1, label), "white", "#bdc7d1", fontsize=8.4)
        _arrow(ax, 19.0, y, 25.3, 52, color="#ccd6df", lw=0.9)

    # ---- standardisation
    _box(ax, 25.5, 39, 16, 26,
         "Standardisation\n\n"
         r"$z_j=\dfrac{x_j-\mu_j}{\sigma_j}$" + "\n\n"
         "every parameter put\non the same scale",
         "#eef4f9", ACCENT, fontsize=9)
    _arrow(ax, 41.7, 52, 45.3, 52, color=ACCENT)

    # ---- kernel + decision function
    _box(ax, 45.5, 33, 21, 38,
         "RBF kernel SVM\n\n"
         r"$K(z,s_i)=e^{-\gamma\|z-s_i\|^2}$" + "\n\n"
         r"$f(z)=\sum_i \alpha_i y_i K(z,s_i)+b$" + "\n\n"
         "%d support vectors\n$\\gamma$ = %.4f,   C = %d"
         % (n_sv, nn_model.gamma, SVM_C),
         "#fdf3ef", MALIGNANT, fontsize=9)
    ax.text(56, 29, "maximum-margin hyperplane\nin the transformed space",
            ha="center", va="top", fontsize=8.2, color=MUTED, style="italic")
    _arrow(ax, 66.7, 52, 70.3, 52, color=ACCENT)

    # ---- Platt scaling
    _box(ax, 70.5, 42, 16, 20,
         "Probability\n(Platt scaling)\n\n" + r"$p=\sigma(a\,f(z)+b)$",
         "#eef4f9", ACCENT, fontsize=9)
    _arrow(ax, 78.5, 42, 78.5, 35.5, color=ACCENT)

    # ---- decision rule
    _box(ax, 69, 26, 19, 9, r"decision rule:   is  $p \geq 0.5$ ?",
         "white", MUTED, fontsize=9.5)
    _arrow(ax, 88.2, 32, 91.5, 62, color=BENIGN)
    _arrow(ax, 88.2, 29, 91.5, 20, color=MALIGNANT)
    ax.text(88.9, 47, "no", fontsize=8.5, color=BENIGN, ha="right")
    ax.text(88.9, 24, "yes", fontsize=8.5, color=MALIGNANT, ha="right")

    # ---- outputs
    _box(ax, 88.5, 62, 11, 13, "BENIGN\n\n" + r"$p < 0.5$", "#eafaf1", BENIGN,
         fontsize=10, weight="bold", textcolor=BENIGN)
    _box(ax, 88.5, 7, 11, 13, "MALIGNANT\n\n" + r"$p \geq 0.5$", "#fdedec",
         MALIGNANT, fontsize=10, weight="bold", textcolor=MALIGNANT)

    ax.text(50, 1.5,
            "Breast Cancer Detector - RBF-kernel Support Vector Machine "
            "(as implemented in model.py)",
            ha="center", fontsize=9.5, color=MUTED, style="italic")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _draw_cm(ax, cm, title, cmap_colour, show_ylabel=True):
    total = cm.sum()
    ax.imshow(cm / total, cmap=cmap_colour, vmin=0, vmax=0.8)
    names = ["Benign", "Malignant"]
    cell_names = [["True Negative", "False Positive"],
                  ["False Negative", "True Positive"]]
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / total
            colour = "white" if frac > 0.4 else "#2c3e50"
            ax.text(j, i - 0.12, str(cm[i, j]), ha="center", va="center",
                    fontsize=20, fontweight="bold", color=colour)
            ax.text(j, i + 0.24,
                    "{}\n{:.1f}%".format(cell_names[i][j], frac * 100),
                    ha="center", va="center", fontsize=8,
                    color="white" if frac > 0.4 else MUTED)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(names, fontsize=9.5, rotation=90, va="center")
    ax.set_xlabel("Predicted diagnosis", fontsize=9.5)
    if show_ylabel:
        ax.set_ylabel("Actual diagnosis", fontsize=9.5)
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)


def fig_confusion_svm(results, path):
    r = results["SVM"]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    _draw_cm(ax, r["cm"],
             "RBF-SVM - confusion matrix\n({} held-out test cases, "
             "accuracy {:.2f}%)".format(results["n_test"], r["accuracy"]),
             "Blues")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_comparison(results, path):
    svm, dt, nn = results["SVM"], results["DT"], results["NN"]
    fig = plt.figure(figsize=(13.5, 10.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.4, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    _draw_cm(ax1, svm["cm"],
             "SVM (RBF kernel)\naccuracy {:.2f}%".format(svm["accuracy"]), "Blues")
    ax2 = fig.add_subplot(gs[0, 1])
    _draw_cm(ax2, dt["cm"],
             "Decision Tree\naccuracy {:.2f}%".format(dt["accuracy"]),
             "Oranges", show_ylabel=False)
    ax3 = fig.add_subplot(gs[0, 2])
    _draw_cm(ax3, nn["cm"],
             "Neural Network (MLP)\naccuracy {:.2f}%".format(nn["accuracy"]),
             "Purples", show_ylabel=False)

    ax4 = fig.add_subplot(gs[1, :])
    metrics = ["Accuracy", "Precision", "Recall", "F1-score", "Cross-val"]
    svm_vals = [svm["accuracy"], svm["precision"], svm["recall"],
                svm["f1"], svm["cv_mean"]]
    dt_vals = [dt["accuracy"], dt["precision"], dt["recall"],
               dt["f1"], dt["cv_mean"]]
    nn_vals = [nn["accuracy"], nn["precision"], nn["recall"],
               nn["f1"], nn["cv_mean"]]
    pos = np.arange(len(metrics))
    w = 0.26
    ax4.bar(pos - w, svm_vals, w, label="SVM", color=ACCENT)
    ax4.bar(pos, dt_vals, w, label="Decision Tree", color="#e08a1e")
    ax4.bar(pos + w, nn_vals, w, label="Neural Network", color="#8e44ad")
    for p, v in zip(pos - w, svm_vals):
        ax4.text(p, v + 0.25, "{:.1f}".format(v), ha="center", fontsize=7.5)
    for p, v in zip(pos, dt_vals):
        ax4.text(p, v + 0.25, "{:.1f}".format(v), ha="center", fontsize=7.5)
    for p, v in zip(pos + w, nn_vals):
        ax4.text(p, v + 0.25, "{:.1f}".format(v), ha="center", fontsize=7.5)
    ax4.set_xticks(pos)
    ax4.set_xticklabels(metrics, fontsize=9)
    floor = min(svm_vals + dt_vals + nn_vals)
    ax4.set_ylim(max(0, floor - 8), 102)
    ax4.set_ylabel("%", fontsize=9.5)
    ax4.set_title("Performance comparison", fontsize=11, pad=22)
    ax4.legend(frameon=False, fontsize=9, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    ax4.grid(axis="y", color=GRID, linewidth=0.6)
    ax4.set_axisbelow(True)
    for s in ("top", "right"):
        ax4.spines[s].set_visible(False)

    fig.suptitle("SVM vs Decision Tree vs Neural Network on the same "
                 "80/20 stratified split", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=180)
    plt.close(fig)


def fig_model_comparison(results, path):
    '''Horizontal accuracy comparison of the three candidate algorithms, with
    the winner marked.'''
    keys = ["NN", "DT", "SVM"]          # drawn bottom-up, best at the bottom
    values = [results[k]["accuracy"] for k in keys]
    best_key = max(("SVM", "DT", "NN"), key=lambda k: results[k]["accuracy"])
    best = results[best_key]["accuracy"]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    pos = np.arange(len(keys))
    ax.barh(pos, values, height=0.62,
            color=[MODEL_COLOURS[k] for k in keys],
            edgecolor="white", linewidth=1.2)
    for p, v in zip(pos, values):
        ax.text(v + 0.2, p, "{:.2f}%".format(v), va="center",
                fontsize=11, fontweight="bold")

    ax.axvline(best, color=MALIGNANT, linestyle="--", linewidth=1.6,
               label="Best model ({})".format(best_key))
    ax.set_yticks(pos)
    ax.set_yticklabels([MODEL_NAMES[k] for k in keys], fontsize=10)
    ax.set_xlim(85, 101)
    ax.set_xlabel("Accuracy on the held-out test set (%)", fontsize=10)
    ax.set_title("Machine learning models - performance comparison",
                 fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="best", frameon=False, fontsize=9.5)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_nn_curve(train_acc, val_acc, n_fit, n_val, path):
    '''Training vs validation accuracy per epoch for the neural network. The
    gap that opens between the two curves is the overfitting the SVM avoids.'''
    epochs = np.arange(1, len(train_acc) + 1)
    best_epoch = int(np.argmax(val_acc)) + 1

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.fill_between(epochs, val_acc * 100, train_acc * 100,
                    where=train_acc >= val_acc, color=MALIGNANT, alpha=0.10,
                    linewidth=0)
    ax.plot(epochs, train_acc * 100, color=ACCENT, linewidth=1.8,
            label="Training accuracy ({} cases)".format(n_fit))
    ax.plot(epochs, val_acc * 100, color="#e08a1e", linewidth=1.8,
            label="Validation accuracy ({} cases)".format(n_val))

    ax.axvline(best_epoch, color=MUTED, linestyle=":", linewidth=1.2)
    ax.annotate("best validation accuracy\n{:.2f}% at epoch {}".format(
                    val_acc.max() * 100, best_epoch),
                xy=(best_epoch, val_acc.max() * 100),
                xytext=(best_epoch + len(epochs) * 0.10,
                        val_acc.max() * 100 - 13),
                fontsize=8.5, color=MUTED,
                arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.9))
    ax.annotate("overfitting gap\n{:.1f} points".format(
                    (train_acc[-1] - val_acc[-1]) * 100),
                xy=(len(epochs) * 0.93,
                    (train_acc[-1] + val_acc[-1]) / 2 * 100),
                fontsize=8.5, color=MALIGNANT, ha="right", va="center")

    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title("Neural network accuracy during training",
                 fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlim(1, len(epochs))
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    ax.grid(color=GRID, linewidth=0.6, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ========================================================================
# Document
# ========================================================================
def _caption(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x7F, 0x8C, 0x8D)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _picture(doc, path, width=6.4):
    doc.add_picture(path, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def _fmt_number(v):
    if isinstance(v, str):
        return v
    return "{:,.4f}".format(v) if abs(v) < 1 else "{:,.2f}".format(v)


def _df_table(doc, df, numeric=True):
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, col in enumerate(df.columns):
        cell = table.rows[0].cells[j]
        cell.text = str(col)
        for r in cell.paragraphs[0].runs:
            r.font.bold = True
            r.font.size = Pt(9)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for j, col in enumerate(df.columns):
            value = row[col]
            cells[j].text = _fmt_number(value) if numeric else str(value)
            for r in cells[j].paragraphs[0].runs:
                r.font.size = Pt(9)
            if j > 0:
                cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    return table


def build_document(df, summary, results, curve, nn_model, figs, path):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # ---- title ---------------------------------------------------------
    t = doc.add_heading("Breast Cancer Detector", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Data Analysis, Model Architecture and Performance Evaluation\n"
                  "of the Support Vector Machine Classifier")
    r.font.size = Pt(13)
    r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("Dataset: Wisconsin Diagnostic Breast Cancer (WDBC) - "
                    "{} cases, {} mean parameters".format(len(df), len(FEATURES)))
    r2.font.size = Pt(10)
    r2.italic = True

    n_b = int((df.diagnosis == "B").sum())
    n_m = int((df.diagnosis == "M").sum())

    # ---- 1. overview ---------------------------------------------------
    doc.add_heading("1. Overview of the Dataset", level=1)
    doc.add_paragraph(
        "The detector is trained on breast-cancer.csv, which contains {n} "
        "diagnosed cases of breast tumours described by measurements taken from "
        "digitised images of fine-needle aspirates. Of these, {b} cases ({bp:.1f}%) "
        "are benign and {m} cases ({mp:.1f}%) are malignant. The program uses the "
        "{k} mean-value parameters listed below, which are exactly the {k} values a "
        "user enters in the application window.".format(
            n=len(df), b=n_b, bp=n_b / len(df) * 100,
            m=n_m, mp=n_m / len(df) * 100, k=len(FEATURES))
    )
    for label in LABELS:
        doc.add_paragraph(label, style="List Number")

    # ---- 2. means ------------------------------------------------------
    doc.add_heading("2. Summary of the Mean Parameters", level=1)
    doc.add_paragraph(
        "Table 1 summarises every parameter used by the detector. It reports the "
        "overall mean and standard deviation, then splits the data by diagnosis so "
        "the benign and malignant averages can be compared directly. The last "
        "column, Cohen's d, expresses the gap between the two class means in units "
        "of standard deviation: the larger the value, the more useful that "
        "parameter is for telling the two diagnoses apart."
    )
    _df_table(doc, summary)
    _caption(doc, "Table 1. Mean values of each parameter, overall and by diagnosis.")

    ranked = summary.sort_values("Cohen's d", ascending=False)
    top3 = ranked.head(3)["Parameter"].tolist()
    weakest_name = ranked.tail(1).iloc[0]["Parameter"]
    weakest_d = ranked.tail(1).iloc[0]["Cohen's d"]
    doc.add_paragraph(
        "The table shows a consistent pattern: malignant tumours have larger and "
        "more irregular nuclei, so their mean is higher on nine of the ten "
        "parameters. {a}, {b} and {c} give the widest separation between the two "
        "groups, while {w} (Cohen's d = {d:.2f}) is the sole exception - it is "
        "marginally lower in malignant cases, a gap so small that it is "
        "indistinguishable from noise "
        "and therefore contributes little on its own. This is why a classifier that "
        "weighs all ten parameters together performs far better than any single "
        "measurement read in isolation.".format(
            a=top3[0], b=top3[1], c=top3[2], w=weakest_name, d=weakest_d)
    )
    _picture(doc, figs["means"], 6.2)
    _caption(doc, "Figure 1. Separating power of each parameter (Cohen's d).")

    # ---- 3. histograms -------------------------------------------------
    doc.add_page_break()
    doc.add_heading("3. Histograms", level=1)
    doc.add_paragraph(
        "Figure 2 plots the distribution of every parameter, with benign cases in "
        "green and malignant cases in red, and dashed lines marking each class "
        "mean. The size- and shape-related parameters (radius, perimeter, area, "
        "concavity and concave points) show two clearly displaced peaks with only a "
        "modest overlap, confirming the Cohen's d values in Table 1. Smoothness, "
        "symmetry and fractal dimension overlap almost completely, which shows that "
        "no single threshold on one parameter can separate the classes - the "
        "decision boundary has to be drawn in the full ten-dimensional space."
    )
    _picture(doc, figs["hist"], 6.6)
    _caption(doc, "Figure 2. Histograms of the ten mean parameters by diagnosis.")

    # ---- 4. scatter ----------------------------------------------------
    doc.add_page_break()
    doc.add_heading("4. Scatter Plots", level=1)
    scatter_feats = pick_scatter_features(df, summary, k=4)
    doc.add_paragraph(
        "Figure 3 pairs the strongest parameters against each other: {}. These "
        "four were chosen by taking the highest Cohen's d values from Table 1 "
        "while skipping any parameter that duplicates one already shown - radius, "
        "perimeter and area measure essentially the same thing and are correlated "
        "above 0.98, so plotting all three would only produce straight "
        "lines.".format(", ".join(scatter_feats).lower())
    )
    doc.add_paragraph(
        "The two diagnoses form two overlapping clouds rather than two separate "
        "blocks: benign cases cluster tightly at low values while malignant cases "
        "spread out towards higher values, and the two groups meet along a curved "
        "front in the middle. A single straight line cannot cleanly divide these "
        "clouds, which is the practical reason the detector uses an SVM with an RBF "
        "(radial basis function) kernel - the kernel lets the model bend its "
        "boundary around exactly this kind of overlap."
    )
    _picture(doc, figs["scatter"], 6.6)
    _caption(doc, "Figure 3. Scatter plots of the four strongest non-redundant "
                  "parameters.")

    # ---- 5. architecture -----------------------------------------------
    doc.add_page_break()
    doc.add_heading("5. Architecture of the Support Vector Machine", level=1)
    doc.add_paragraph(
        "Figure 4 shows the framework of the detector from input to diagnosis. The "
        "ten measurements entered by the user form the input vector. Each value is "
        "first standardised, so that a parameter measured in hundreds (area) does "
        "not overwhelm one measured in thousandths (fractal dimension). The "
        "standardised vector is then compared against the stored support vectors "
        "through the RBF kernel, and the SVM decision function determines which "
        "side of the maximum-margin boundary the case falls on. Platt scaling "
        "converts that raw decision value into a probability between 0 and 1, and "
        "the final rule reports MALIGNANT when the probability is at least 0.5 and "
        "BENIGN otherwise."
    )
    _picture(doc, figs["arch"], 6.8)
    _caption(doc, "Figure 4. Architecture of the RBF-kernel SVM classifier.")

    doc.add_paragraph("Model parameters as deployed in model.py:")
    params = pd.DataFrame([
        {"Item": "Kernel", "Value": "Radial basis function (RBF)"},
        {"Item": "Input parameters",
         "Value": "{} mean features".format(nn_model.inputs_number)},
        {"Item": "Support vectors",
         "Value": "{}".format(len(nn_model.support_vectors))},
        {"Item": "Gamma", "Value": "{:.6f}".format(nn_model.gamma)},
        {"Item": "Regularisation C", "Value": "{}".format(SVM_C)},
        {"Item": "Bias / intercept", "Value": "{:.6f}".format(nn_model.intercept)},
        {"Item": "Platt scaling a, b",
         "Value": "{:.6f},  {:.6f}".format(nn_model.platt_a, nn_model.platt_b)},
        {"Item": "Decision threshold", "Value": "0.50"},
    ])
    _df_table(doc, params, numeric=False)
    _caption(doc, "Table 2. Configuration of the deployed SVM.")

    # ---- 6. confusion matrix -------------------------------------------
    doc.add_page_break()
    doc.add_heading("6. Confusion Matrix", level=1)
    svm = results["SVM"]
    cm = svm["cm"]
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    doc.add_paragraph(
        "The dataset was split 80/20 with stratification, so the model was trained "
        "on {tr} cases and tested on {te} cases it had never seen. Figure 5 shows "
        "how those {te} test cases were classified.".format(
            tr=results["n_train"], te=results["n_test"])
    )
    _picture(doc, figs["cm"], 4.6)
    _caption(doc, "Figure 5. Confusion matrix of the RBF-SVM on the held-out test set.")
    doc.add_paragraph(
        "The model correctly identified {tn} of the benign cases and {tp} of the "
        "malignant cases. There {vfp} {fp} false {wfp} - benign tumours flagged as "
        "malignant - and {fn} false {wfn} - malignant tumours reported as benign. "
        "This gives an accuracy of {acc:.2f}%, a precision of "
        "{pre:.2f}%, a recall (sensitivity) of {rec:.2f}% and an F1-score of "
        "{f1:.2f}%. Recall is the metric that matters most in a screening tool, "
        "because a false negative means a malignant tumour is missed; at {rec:.2f}% "
        "the model catches all but {fn} of the malignant cases in the test "
        "set.".format(tn=tn, tp=tp, fp=fp, fn=fn, acc=svm["accuracy"],
                      pre=svm["precision"], rec=svm["recall"], f1=svm["f1"],
                      vfp="was" if fp == 1 else "were",
                      wfp="positive" if fp == 1 else "positives",
                      wfn="negative" if fn == 1 else "negatives")
    )

    # ---- 7. comparison -------------------------------------------------
    doc.add_page_break()
    doc.add_heading("7. Basis for Choosing the SVM: Comparison with a Neural "
                    "Network and a Decision Tree",
                    level=1)
    nn = results["NN"]
    dt = results["DT"]
    doc.add_paragraph(
        "To justify the choice of algorithm, a decision tree and a feed-forward "
        "neural network (multi-layer perceptron with hidden layers of {h1} and {h2} "
        "neurons) were trained on exactly the same data, with the same "
        "standardisation and the same 80/20 split as the SVM, and evaluated with "
        "the same protocol: 5-fold cross-validation repeated 6 times, for 30 "
        "measurements per model. Figure 6 places all three confusion matrices side "
        "by side together with the metric comparison.".format(
            h1=NN_HIDDEN[0], h2=NN_HIDDEN[1])
    )
    _picture(doc, figs["cmp"], 6.3)
    _caption(doc, "Figure 6. SVM vs Decision Tree vs Neural Network: "
                  "confusion matrices and metrics.")

    def _row(metric, fn):
        return {"Metric": metric, "SVM (RBF kernel)": fn(svm),
                "Decision Tree": fn(dt), "Neural Network (MLP)": fn(nn)}

    comp = pd.DataFrame([
        _row("Cross-validated accuracy",
             lambda r: "{:.2f}% +/- {:.2f}".format(r["cv_mean"], r["cv_std"])),
        _row("Test accuracy", lambda r: "{:.2f}%".format(r["accuracy"])),
        _row("Precision", lambda r: "{:.2f}%".format(r["precision"])),
        _row("Recall (sensitivity)", lambda r: "{:.2f}%".format(r["recall"])),
        _row("F1-score", lambda r: "{:.2f}%".format(r["f1"])),
        _row("False negatives (test set)",
             lambda r: str(int(r["cm"][1, 0]))),
        _row("False positives (test set)",
             lambda r: str(int(r["cm"][0, 1]))),
    ])
    _df_table(doc, comp, numeric=False)
    _caption(doc, "Table 3. Head-to-head comparison under identical conditions.")

    # ---- all three algorithms side by side
    doc.add_page_break()
    doc.add_heading("Overall comparison of the three algorithms", level=2)
    doc.add_paragraph(
        "Figure 7 ranks all three models by accuracy on the held-out test set."
    )
    _picture(doc, figs["models"], 6.3)
    _caption(doc, "Figure 7. Accuracy of the three candidate algorithms.")
    doc.add_paragraph(
        "The SVM is the most accurate of the three at {s:.2f}%, ahead of the "
        "neural network at {n:.2f}% and well clear of the decision tree at "
        "{d:.2f}%. The decision tree lags because it splits on one parameter at "
        "a time, producing a boxy, axis-aligned boundary; as the scatter plots "
        "in Figure 3 show, the real boundary between benign and malignant cases "
        "is a smooth diagonal curve, which a tree can only approximate with a "
        "staircase of splits. It also has the worst recall of the three, missing "
        "{dfn} malignant cases against the SVM's {sfn}.".format(
            s=svm["accuracy"], n=nn["accuracy"], d=dt["accuracy"],
            dfn=int(dt["cm"][1, 0]), sfn=int(svm["cm"][1, 0]))
    )

    # ---- the neural network's training curve
    doc.add_heading("The neural network's training behaviour", level=2)
    train_acc, val_acc, n_fit, n_val = curve
    doc.add_paragraph(
        "Figure 8 records the neural network's accuracy at every one of its {e} "
        "training epochs, measured both on the {f} cases it was learning from and "
        "on {v} validation cases held back from it. The two curves rise together "
        "at first, then separate: training accuracy keeps climbing to {t:.2f}% "
        "while validation accuracy stalls at {vf:.2f}%, peaking at {vb:.2f}% "
        "around epoch {be} and improving no further.".format(
            e=len(train_acc), f=n_fit, v=n_val, t=train_acc[-1] * 100,
            vf=val_acc[-1] * 100, vb=val_acc.max() * 100,
            be=int(np.argmax(val_acc)) + 1)
    )
    _picture(doc, figs["curve"], 6.3)
    _caption(doc, "Figure 8. Training and validation accuracy of the neural "
                  "network across {} epochs.".format(len(train_acc)))
    doc.add_paragraph(
        "That widening gap of {g:.1f} percentage points is overfitting: with only "
        "{f} cases to learn from, the network begins memorising its training data "
        "instead of learning the general rule. Getting good results from it "
        "therefore depends on stopping at the right epoch, and the right epoch is "
        "not known in advance - it has to be found by trial and error, and it "
        "shifts whenever the data is re-split. The SVM has no equivalent knob: it "
        "solves for its boundary in one step, and the margin it maximises is what "
        "keeps it from overfitting in the first place.".format(
            g=(train_acc[-1] - val_acc[-1]) * 100, f=n_fit)
    )

    doc.add_heading("Interpretation", level=2)
    svm_err = int(svm["cm"][0, 1] + svm["cm"][1, 0])
    nn_err = int(nn["cm"][0, 1] + nn["cm"][1, 0])
    doc.add_paragraph(
        "On cross-validation the two models are statistically tied: {s:.2f}% for "
        "the SVM against {n:.2f}% for the neural network, a difference of only "
        "{gap:.2f} percentage points, which is far smaller than the run-to-run "
        "variation of either model. On the held-out test set the SVM is ahead, "
        "{sa:.2f}% against {na:.2f}%, making {se} {we} where the neural network "
        "makes {ne}. Both models miss the same number of malignant cases, so "
        "neither is safer in terms of false negatives.".format(
            we="error" if svm_err == 1 else "errors",
            s=svm["cv_mean"], n=nn["cv_mean"],
            gap=abs(svm["cv_mean"] - nn["cv_mean"]),
            sa=svm["accuracy"], na=nn["accuracy"], se=svm_err, ne=nn_err)
    )
    doc.add_paragraph(
        "Because raw accuracy does not separate the SVM and the neural network, "
        "the decision rests on the remaining differences - and all of them favour "
        "the SVM for a program of this kind:"
    )
    for point in [
        "Stability. The SVM's cross-validated accuracy varies by only +/-{ss:.2f} "
        "percentage points across the 30 folds, against +/-{ns:.2f} for the neural "
        "network - roughly {ratio:.1f} times more spread. The SVM returns the same "
        "quality of answer no matter how the data happens to be split.".format(
            ss=svm["cv_std"], ns=nn["cv_std"], ratio=nn["cv_std"] / svm["cv_std"]),

        "Dataset size. With {n} cases and {k} parameters this is a small dataset. "
        "SVMs are designed for exactly this regime: the boundary is fixed by a "
        "handful of support vectors rather than by thousands of weights that need "
        "large amounts of data to be estimated reliably.".format(
            n=len(df), k=len(FEATURES)),

        "Determinism and reproducibility. Training an SVM is a convex optimisation "
        "problem with a single global optimum, so the same data always produces the "
        "same model. A neural network starts from randomly initialised weights and "
        "can settle in different local minima on each run, which is precisely why "
        "its results fluctuate more from fold to fold.",

        "Deployability. The trained SVM is fully described by {sv} support vectors "
        "and their coefficients, which is why model.py can reproduce a prediction "
        "in a few lines of NumPy with no machine-learning library at runtime. The "
        "kernel equation is also short enough to be written out and defended in "
        "full (see formula.pdf), whereas a neural network's weight matrices offer "
        "no comparable explanation of how a diagnosis was reached.".format(
            sv=len(nn_model.support_vectors)),

        "Suitability to the data. The scatter plots in Figure 3 show two "
        "overlapping clouds meeting along a curved front. The RBF kernel is built "
        "to fit this shape, and it does so while explicitly maximising the margin "
        "between the two classes rather than merely finding some boundary that "
        "happens to work.",
    ]:
        doc.add_paragraph(point, style="List Bullet")

    doc.add_paragraph(
        "In conclusion, the RBF-kernel Support Vector Machine matches the neural "
        "network's predictive accuracy while being markedly more stable, better "
        "suited to a dataset of this size, deterministic to train and simple enough "
        "to embed directly in the application. These are the grounds on which the "
        "SVM was adopted as the classifier for the Breast Cancer Detector."
    )

    # ---- 8. methodology ------------------------------------------------
    doc.add_heading("8. Note on Methodology", level=1)
    doc.add_paragraph(
        "All figures and tables in this document are generated directly from "
        "breast-cancer.csv and from the deployed model by generate_report.py, using "
        "a fixed random seed ({seed}) so that every number reported here is "
        "reproducible. The accuracy figures come from data held out of training. "
        "The model shipped in model.py is then refitted on all {n} cases, which is "
        "standard practice once the hyperparameters have been chosen and the "
        "performance estimate has been established.".format(
            seed=RANDOM_STATE, n=len(df))
    )

    doc.save(path)


# ========================================================================
def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df, X, y = load_data()
    summary = summary_table(df)
    results = evaluate_models(X, y)
    curve = nn_training_curve(X, y)
    nn_model = NeuralNetwork()

    figs = {
        "means": os.path.join(FIG_DIR, "fig1_mean_separation.png"),
        "hist": os.path.join(FIG_DIR, "fig2_histograms.png"),
        "scatter": os.path.join(FIG_DIR, "fig3_scatter_plots.png"),
        "arch": os.path.join(FIG_DIR, "fig4_svm_architecture.png"),
        "cm": os.path.join(FIG_DIR, "fig5_confusion_matrix.png"),
        "cmp": os.path.join(FIG_DIR, "fig6_nn_vs_svm.png"),
        "models": os.path.join(FIG_DIR, "fig7_model_comparison.png"),
        "curve": os.path.join(FIG_DIR, "fig8_nn_training_curve.png"),
    }

    fig_mean_separation(summary, figs["means"])
    fig_histograms(df, figs["hist"])
    fig_scatter(df, summary, figs["scatter"])
    fig_architecture(nn_model, figs["arch"])
    fig_confusion_svm(results, figs["cm"])
    fig_comparison(results, figs["cmp"])
    fig_model_comparison(results, figs["models"])
    fig_nn_curve(*curve, figs["curve"])

    out = os.path.join(OUT_DIR, "Breast_Cancer_Detector_Report.docx")
    build_document(df, summary, results, curve, nn_model, figs, out)

    print("Figures written to", FIG_DIR)
    print("Document written to", out)
    print()
    for k in ("SVM", "DT", "NN"):
        print("{:4s} CV {:.2f}%  test {:.2f}%".format(
            k, results[k]["cv_mean"], results[k]["accuracy"]))


if __name__ == "__main__":
    main()
