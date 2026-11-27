'''
Generates formula.pdf: the exact math behind model.py's calculate_outputs
(RBF-kernel SVM), including a worked example computed live from the model
itself so the document can never drift out of sync with model.py.
'''
import numpy as np
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted
)

from model import NeuralNetwork

nn = NeuralNetwork()

FEATURE_LABELS = [
    "Radius", "Texture", "Perimeter", "Area", "Smoothness",
    "Compactness", "Concavity", "Concave points", "Symmetry", "Fractal dimension",
]
PYTHON_NAMES = nn.input_names
n_sv = nn.support_vectors.shape[0]

styles = getSampleStyleSheet()
title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=18, spaceAfter=6)
h2 = ParagraphStyle("H2", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6)
body = ParagraphStyle("BodyX", parent=styles["BodyText"], fontSize=10, leading=14)
mono = ParagraphStyle("Mono", parent=styles["BodyText"], fontName="Courier", fontSize=9, leading=13)
small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.grey)

doc = SimpleDocTemplate(
    "formula.pdf", pagesize=LETTER,
    topMargin=0.7 * inch, bottomMargin=0.7 * inch,
    leftMargin=0.7 * inch, rightMargin=0.7 * inch,
)

story = []
story.append(Paragraph("Breast Cancer Detector - Prediction Formula (RBF SVM)", title_style))
story.append(Paragraph(
    "This document reproduces exactly what <b>NeuralNetwork.calculate_outputs()</b> in model.py "
    "computes. The model is an RBF-kernel Support Vector Machine, not a single linear formula, "
    f"so it relies on {n_sv} stored support vectors rather than a handful of coefficients. "
    "It is not practical to check by hand on a calculator &mdash; use the worked example below "
    "with a spreadsheet, or simply re-run model.py.",
    body
))

story.append(Paragraph("Step 1 - Scale each raw input (z-score)", h2))
story.append(Paragraph("scaled_x = (x &minus; mean) / std", mono))
story.append(Spacer(1, 6))

table_data = [["Feature", "Mean", "Std. deviation"]]
for label, m, s in zip(FEATURE_LABELS, nn.feature_mean, nn.feature_std):
    table_data.append([label, f"{m:.6f}", f"{s:.6f}"])

t = Table(table_data, colWidths=[1.8 * inch, 1.8 * inch, 1.8 * inch])
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, -1), 9),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
]))
story.append(t)

story.append(Paragraph("Step 2 - RBF kernel distance to every support vector", h2))
story.append(Paragraph(
    f"There are {n_sv} support vectors, each a 10-dimensional point in the same scaled space "
    "as your input. For every support vector sv_i:",
    body
))
story.append(Preformatted(
    "K(x, sv_i) = exp( -gamma * ||x - sv_i||^2 )\n"
    f"gamma = {nn.gamma:.10f}",
    mono
))

story.append(Paragraph("Step 3 - Decision function", h2))
story.append(Preformatted(
    "decision = sum_i( dual_coef_i * K(x, sv_i) ) + intercept\n"
    f"intercept = {nn.intercept:.10f}\n"
    "(dual_coef_i is a signed weight per support vector, stored in model.py's\n"
    "self.dual_coef array; positive pulls toward malignant, negative toward benign)",
    mono
))

story.append(Paragraph("Step 4 - Platt scaling -> probability", h2))
story.append(Preformatted(
    f"probability = 1 / (1 + e^-(platt_a * decision + platt_b))\n"
    f"platt_a = {nn.platt_a:.10f}\n"
    f"platt_b = {nn.platt_b:.10f}",
    mono
))
story.append(Paragraph(
    "If probability &ge; 0.5 (equivalently decision &ge; 0), the prediction is "
    "<b>Malignant</b>; otherwise <b>Benign</b>.",
    body
))

# --- Worked example, computed live so it always matches the model exactly ---
malignant_sample = [17.99, 10.38, 122.8, 1001, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871]
prob = nn.calculate_outputs(malignant_sample)[0]

x_scaled = (np.array(malignant_sample) - nn.feature_mean) / nn.feature_std
squared_dist = np.sum((nn.support_vectors - x_scaled) ** 2, axis=1)
kernel = np.exp(-nn.gamma * squared_dist)
decision = np.dot(nn.dual_coef, kernel) + nn.intercept

story.append(Paragraph("Worked example", h2))
story.append(Paragraph(
    "Sample inputs (a real malignant case from breast-cancer.csv): radius=17.99, texture=10.38, "
    "perimeter=122.8, area=1001, smoothness=0.1184, compactness=0.2776, concavity=0.3001, "
    "concave points=0.1471, symmetry=0.2419, fractal dimension=0.07871",
    body
))

example_rows = [["Feature", "Raw value", "Scaled value"]]
for label, raw, sc in zip(FEATURE_LABELS, malignant_sample, x_scaled):
    example_rows.append([label, f"{raw}", f"{sc:.5f}"])

t2 = Table(example_rows, colWidths=[1.8 * inch, 1.8 * inch, 1.8 * inch])
t2.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, -1), 9),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
]))
story.append(t2)
story.append(Spacer(1, 8))

story.append(Paragraph(
    f"Summing the kernel contributions of all {n_sv} support vectors gives:",
    body
))
story.append(Preformatted(
    f"decision = {decision:.6f}\n"
    f"probability = 1 / (1 + e^-({nn.platt_a:.6f} * {decision:.6f} + {nn.platt_b:.6f})) = {prob:.6f} ({prob:.2%})",
    mono
))
story.append(Paragraph("Predicted class: MALIGNANT", body))

story.append(Spacer(1, 10))
story.append(Paragraph(
    "Note: because this formula sums contributions from every support vector, it is not "
    "realistic to countercheck by hand. To verify a prediction, run "
    "<font face='Courier'>python model.py</font> after editing its input values, or use "
    "detector_gui.py.",
    small
))

doc.build(story)
print("formula.pdf generated")
