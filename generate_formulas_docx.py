'''
Generates Breast Cancer Report/Breast_Cancer_Detector_Formulas.docx: a short reference of
every formula the detector uses, from raw input to final probability.

All constants (means, std deviations, gamma, intercept, Platt A/B, support
vector count) and the worked example are read live from model.py, so the
document can never drift out of sync with the deployed model.

Run:  python generate_formulas_docx.py
'''
import os

import numpy as np
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from model import NeuralNetwork

OUT = os.path.join("Breast Cancer Report", "Breast_Cancer_Detector_Formulas.docx")
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
MUTED = RGBColor(0x7F, 0x8C, 0x8D)

LABELS = [
    "Radius", "Texture", "Perimeter", "Area", "Smoothness",
    "Compactness", "Concavity", "Concave points", "Symmetry",
    "Fractal dimension",
]

nn = NeuralNetwork()
N_SV = nn.support_vectors.shape[0]


def formula(doc, text, size=12):
    '''A centred, bold formula line.'''
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.font.name = "Cambria Math"
    r.font.size = Pt(size)
    r.font.color.rgb = ACCENT
    r.bold = True
    return p


def note(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(9)
    r.italic = True
    r.font.color.rgb = MUTED
    return p


def where(doc, items):
    for term, meaning in items:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(term)
        r.bold = True
        r.font.name = "Cambria Math"
        p.add_run("  " + meaning)
        p.paragraph_format.space_after = Pt(2)
        for run in p.runs:
            run.font.size = Pt(10)


def _table(doc, headers):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, name in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = name
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.size = Pt(9)
    return table


def _row(table, values):
    cells = table.add_row().cells
    for j, value in enumerate(values):
        cells[j].text = value
        for run in cells[j].paragraphs[0].runs:
            run.font.size = Pt(9)
        if j:
            cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT


def build():
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    t = doc.add_heading("Breast Cancer Detector – Formulas", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("The complete mathematics of the RBF-kernel Support Vector "
                  "Machine, from the 10 raw measurements to the malignancy "
                  "probability")
    r.font.size = Pt(12)
    r.font.color.rgb = ACCENT

    # ---------------------------------------------------------------- 0
    doc.add_heading("0. Notation", level=1)
    where(doc, [
        ("x", "= the 10 raw measurements entered by the user (radius, texture, "
              "perimeter, area, smoothness, compactness, concavity, concave "
              "points, symmetry, fractal dimension)."),
        ("z", "= the same 10 values after standardization."),
        ("svᵢ", "= support vector i (i = 1 ... {}), stored in standardized "
                     "space.".format(N_SV)),
        ("αᵢ", "= the signed dual coefficient of support vector i "
                         "(yᵢ · aᵢ; positive pushes toward malignant, "
                         "negative toward benign)."),
        ("p", "= output probability that the tumour is malignant."),
    ])

    # ---------------------------------------------------------------- 1
    doc.add_heading("1. Standardization (z-score)", level=1)
    doc.add_paragraph(
        "Each raw feature is rescaled so that every measurement contributes on "
        "the same scale, regardless of its unit (area is in the hundreds, "
        "smoothness is around 0.1):"
    )
    formula(doc, "zⱼ = (xⱼ − μⱼ) / σⱼ"
                 "  for j = 1 ... 10")
    doc.add_paragraph(
        "μⱼ and σⱼ are the mean and standard deviation of "
        "feature j over the training data:"
    )
    t1 = _table(doc, ["Feature (j)", "Mean μⱼ",
                      "Std. deviation σⱼ"])
    for label, m, s in zip(LABELS, nn.feature_mean, nn.feature_std):
        _row(t1, [label, "{:.6f}".format(m), "{:.6f}".format(s)])

    # ---------------------------------------------------------------- 2
    doc.add_heading("2. RBF (Gaussian) kernel", level=1)
    doc.add_paragraph(
        "The standardized sample is compared with each of the {} support "
        "vectors. The kernel measures similarity: it equals 1 when the sample "
        "sits exactly on a support vector and decays toward 0 as the squared "
        "distance grows.".format(N_SV)
    )
    formula(doc, "K(z, svᵢ) = exp( −γ · "
                 "‖z − svᵢ‖² )")
    formula(doc, "‖z − svᵢ‖² = Σⱼ "
                 "(zⱼ − svᵢⱼ)²", size=11)
    where(doc, [("γ", "= {:.10f}   (kernel width; larger γ = narrower "
                           "influence per support vector)".format(nn.gamma))])

    # ---------------------------------------------------------------- 3
    doc.add_heading("3. Decision function", level=1)
    doc.add_paragraph(
        "The kernel similarities are combined into a single signed score. Its "
        "sign gives the class, its magnitude the confidence."
    )
    formula(doc, "d(z) = Σᵢ αᵢ · K(z, svᵢ) + b")
    where(doc, [
        ("b", "= {:.10f}   (intercept / bias)".format(nn.intercept)),
        ("i", "= 1 ... {} support vectors".format(N_SV)),
    ])

    # ---------------------------------------------------------------- 4
    doc.add_heading("4. Platt scaling → probability", level=1)
    doc.add_paragraph(
        "An SVM score is not a probability, so a one-dimensional sigmoid "
        "(fitted on the training decision values) converts it into one:"
    )
    formula(doc, "p = σ(A · d(z) + B) = 1 / (1 + "
                 "e⁻⁽ᴬ·ᵈ⁺ᴮ⁾)")
    where(doc, [
        ("A", "= {:.10f}".format(nn.platt_a)),
        ("B", "= {:.10f}".format(nn.platt_b)),
    ])

    # ---------------------------------------------------------------- 5
    doc.add_heading("5. Decision rule", level=1)
    formula(doc, "Malignant  if  p ≥ 0.5   (equivalently d(z) ≥ 0)")
    formula(doc, "Benign     if  p < 0.5   (equivalently d(z) < 0)")

    # ---------------------------------------------------------------- 6
    doc.add_heading("6. The whole model in one line", level=1)
    formula(doc,
            "p(x) = 1 / { 1 + exp[ −( A · ( Σᵢ αᵢ "
            "exp(−γ‖(x−μ)/σ − svᵢ‖²) "
            "+ b ) + B ) ] }", size=11)
    note(doc, "Because the sum runs over all {} support vectors, this is not a "
              "formula to evaluate by hand; use detector_gui.py or "
              "model.calculate_outputs().".format(N_SV))

    # ---------------------------------------------------------------- 7
    doc.add_heading("7. Training objective (how αᵢ and b were found)",
                    level=1)
    doc.add_paragraph(
        "The support vectors and their coefficients come from solving the "
        "soft-margin SVM dual problem on the training set:"
    )
    formula(doc, "maxₐ  Σᵢ aᵢ − ½ Σᵢ "
                 "Σⱼ aᵢ aⱼ yᵢ yⱼ K(zᵢ, zⱼ)",
            size=11)
    formula(doc, "subject to  0 ≤ aᵢ ≤ C   and   Σᵢ "
                 "aᵢ yᵢ = 0", size=11)
    where(doc, [
        ("C", "= 10   (regularization: how strongly margin violations are "
              "penalised)"),
        ("yᵢ", "= +1 for malignant, −1 for benign"),
    ])
    doc.add_paragraph(
        "Samples with aᵢ > 0 are the support vectors, and αᵢ = "
        "yᵢ · aᵢ is what the model stores. The Platt parameters A "
        "and B are then fitted by minimising the log-loss of σ(A · d + B) "
        "against the true labels tₖ ∈ {0, 1}:"
    )
    formula(doc, "L(A, B) = −(1/N) Σₖ [ tₖ log pₖ + "
                 "(1 − tₖ) log(1 − pₖ) ]", size=11)

    # ---------------------------------------------------------------- 8
    doc.add_heading("8. Evaluation metrics", level=1)
    doc.add_paragraph(
        "With TP = true positives (malignant, correctly flagged), TN = true "
        "negatives, FP = false positives, FN = false negatives (missed "
        "malignancies):"
    )
    formula(doc, "Accuracy = (TP + TN) / (TP + TN + FP + FN)", size=11)
    formula(doc, "Precision = TP / (TP + FP)", size=11)
    formula(doc, "Recall (sensitivity) = TP / (TP + FN)", size=11)
    formula(doc, "Specificity = TN / (TN + FP)", size=11)
    formula(doc, "F1 = 2 · (Precision · Recall) / (Precision + Recall)",
            size=11)

    # ---------------------------------------------------------------- 9
    doc.add_heading("9. Worked example", level=1)
    sample = [17.99, 10.38, 122.8, 1001, 0.1184, 0.2776, 0.3001, 0.1471,
              0.2419, 0.07871]
    z = (np.array(sample) - nn.feature_mean) / nn.feature_std
    squared_dist = np.sum((nn.support_vectors - z) ** 2, axis=1)
    kernel = np.exp(-nn.gamma * squared_dist)
    d = float(np.dot(nn.dual_coef, kernel) + nn.intercept)
    p_out = float(nn.calculate_outputs(sample)[0])

    doc.add_paragraph(
        "A real malignant case from breast-cancer.csv, run through steps 1-5:"
    )
    t2 = _table(doc, ["Feature", "Raw xⱼ", "Standardized zⱼ"])
    for label, raw, sc in zip(LABELS, sample, z):
        _row(t2, [label, str(raw), "{:.5f}".format(sc)])

    doc.add_paragraph()
    formula(doc, "d(z) = {:.6f}".format(d), size=11)
    formula(doc, "p = 1 / (1 + e⁻⁽{:.4f} × {:.4f} + {:.4f}⁾) "
                 "= {:.6f}".format(nn.platt_a, d, nn.platt_b, p_out), size=11)
    formula(doc, "p = {:.2%} ≥ 50%  →  MALIGNANT".format(p_out), size=12)
    note(doc, "Values recomputed from model.py every time this document is "
              "generated (python generate_formulas_docx.py).")

    os.makedirs("Breast Cancer Report", exist_ok=True)
    doc.save(OUT)
    print("{} generated ({} support vectors, example p = {:.4f})".format(
        OUT, N_SV, p_out))


if __name__ == "__main__":
    build()
