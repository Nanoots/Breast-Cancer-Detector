'''
Breast Cancer Detector - AI suggested diagnosis

Builds a short, clinician-style report for one case. The verdict, confidence,
findings and next steps are worked out here from the reference dataset, so
they are always consistent with the numbers. A free AI model running on this
computer through Ollama (https://ollama.com) only writes the one or two
sentence impression, which is checked before it is shown; if the model is
unavailable or its answer breaks a rule, a rule-based impression is used.
Shared by the Streamlit app (app.py) and the desktop GUI (detector_gui.py).

Setup: install Ollama, then run "ollama pull gemma3:4b".
OLLAMA_MODEL and OLLAMA_URL override the defaults below.
'''
import json
import os
import re
import urllib.error
import urllib.request

from viz import CSV_COLUMN

MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

DISCLAIMER = ("AI-generated suggestion for educational use. Not a medical diagnosis: "
              "a qualified clinician must review every case.")

# what a measurement means cytologically when it sits on the malignant / benign side
MEANING = {
    "radius_mean": ("nuclear enlargement", "small nuclei"),
    "texture_mean": ("chromatin heterogeneity", "uniform chromatin"),
    "perimeter_mean": ("nuclear enlargement", "small nuclei"),
    "area_mean": ("nuclear enlargement", "small nuclei"),
    "smoothness_mean": ("contour irregularity", "smooth nuclear contours"),
    "compactness_mean": ("irregular nuclear shape", "regular, rounded nuclei"),
    "concavity_mean": ("contour indentations", "few contour indentations"),
    "concave_points_mean": ("contour indentations", "few contour indentations"),
    "symmetry_mean": ("nuclear asymmetry", "symmetric nuclei"),
    "fractal_dimension_mean": ("complex nuclear contours", "simple nuclear contours"),
}

# measurements whose benign and malignant medians differ by less than this many
# standard deviations do not separate the classes and are not used as evidence
MIN_SEPARATION = 0.3

NEXT_STEPS = {
    "malignant": [
        "Core needle biopsy for histological confirmation",
        "Diagnostic mammography and ultrasound if not already done",
        "Refer to the breast multidisciplinary team",
    ],
    "benign": [
        "Confirm concordance with clinical examination and imaging (triple assessment)",
        "If concordant, routine follow-up per local protocol",
        "If discordant, proceed to core needle biopsy",
    ],
    "indeterminate": [
        "Core needle biopsy: cytology alone is not conclusive",
        "Correlate with clinical examination and imaging",
        "Discuss at the breast multidisciplinary team",
    ],
}

IMPRESSION_PROMPT = """You are a consultant breast cytopathologist writing the IMPRESSION line \
of a fine needle aspirate cytomorphometry report.
Write one or two sentences, at most 40 words in total, that a referring doctor can act on.
Use only the assessment and findings given. Do not quote numbers.
Do not name a cancer subtype, grade or stage, and do not mention prognosis, patient history, \
imaging or any classifier.
Reply with the impression only: no heading, label, bullet points or preamble."""

# terms the impression must never contain: unsupported by these measurements
FORBIDDEN = re.compile(
    r"\d|ductal|lobular|dcis|in situ|invasive|grade|stage|metasta|prognos|receptor|her2|"
    r"survival|patient'?s? (history|age)|mammogra|ultrasound|classifier|model|probability|"
    # a benign aspirate never rules out cancer on its own, so no false reassurance
    r"not (be )?(required|needed|necessary|warranted)|no further|unnecessary|rule[sd]? out|reassur",
    re.IGNORECASE)


class DiagnosisError(Exception):
    '''A problem worth showing to the user, with a readable message.'''


def _position(value, benign_median, malignant_median):
    '''0 at the benign median, 1 at the malignant median.'''
    return (value - benign_median) / (malignant_median - benign_median)


def _describe(name, value, t, benign_median, malignant_median):
    up = malignant_median > benign_median
    if t >= 1:
        where = "{} the malignant median ({:.4g})".format("above" if up else "below", malignant_median)
    elif t <= 0:
        where = "{} the benign median ({:.4g})".format("below" if up else "above", benign_median)
    elif t > 0.5:
        where = "nearer the malignant median ({:.4g})".format(malignant_median)
    else:
        where = "nearer the benign median ({:.4g})".format(benign_median)
    return "{} {:.4g}, {}".format(name, value, where)


def analyse(fields, inputs, probability, threshold, stats=None):
    '''Everything in the report except the impression, derived from the data.'''
    if stats is None:
        from viz import DatasetStats
        stats = DatasetStats()

    is_malignant = probability >= threshold
    supporting, against, caveats = [], [], []
    agreeing = considered = 0

    for (key, name), value in zip(fields, inputs):
        column = stats.all[CSV_COLUMN[key]]
        if value < column.min() or value > column.max():
            caveats.append("{} {:.4g} is outside the range of the reference dataset".format(name, value))

        spread = stats.spread(key)
        benign_median = spread["benign"]["median"]
        malignant_median = spread["malignant"]["median"]
        separation = abs(malignant_median - benign_median) / column.std()
        if separation < MIN_SEPARATION:
            continue

        t = _position(value, benign_median, malignant_median)
        favours_malignant = t > 0.5
        considered += 1
        agreeing += favours_malignant == is_malignant

        meaning = MEANING[key][0 if favours_malignant else 1]
        strength = abs(t - 0.5) * separation
        entry = (strength, meaning, _describe(name, value, t, benign_median, malignant_median))
        if favours_malignant == is_malignant:
            supporting.append(entry)
        elif abs(t - 0.5) > 0.25:  # ignore measurements sitting midway between the medians
            against.append(entry)

    margin = abs(probability - threshold)
    if margin < 0.15:
        confidence = "low"
    elif margin >= 0.4 and agreeing >= 0.7 * considered and not caveats:
        confidence = "high"
    else:
        confidence = "moderate"

    if confidence == "low":
        verdict = "indeterminate"
        assessment = "Indeterminate, leaning {}".format("malignant" if is_malignant else "benign")
    else:
        verdict = "malignant" if is_malignant else "benign"
        assessment = "{} cytology favoured".format("Malignant" if is_malignant else "Benign")

    return {
        "verdict": verdict,
        "leaning": "malignant" if is_malignant else "benign",
        "assessment": assessment,
        "confidence": confidence,
        "findings": _top(supporting, 3),
        "against": _top(against, 2),
        "caveats": caveats,
        "next_steps": NEXT_STEPS[verdict],
    }


def _top(entries, count):
    '''Strongest entries first, one per cytological meaning (radius, perimeter
    and area all mean nuclear size). Returns (meaning, description) pairs.'''
    picked, seen = [], set()
    for _, meaning, text in sorted(entries, reverse=True):
        if meaning not in seen:
            seen.add(meaning)
            picked.append((meaning, text))
        if len(picked) == count:
            break
    return picked


def rule_impression(report):
    meanings = [meaning for meaning, _ in report["findings"]]
    if report["verdict"] == "indeterminate":
        return ("Cytomorphometric features are borderline between benign and malignant "
                "profiles; tissue sampling is required for a diagnosis.")
    if report["verdict"] == "malignant":
        return ("{} give a cytomorphometric profile consistent with malignancy; "
                "histological confirmation is required.").format(
            _join(meanings or ["Atypical nuclear features"]).capitalize())
    return ("{} give a cytomorphometric profile consistent with a benign process; "
            "correlate with clinical and imaging findings.").format(
        _join(meanings or ["Bland nuclear features"]).capitalize())


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _clean(text):
    text = re.sub(r"[*_#`\"]", "", text).strip()
    text = re.sub(r"^\s*impression\s*:\s*", "", text, flags=re.IGNORECASE)
    sentences = re.findall(r"[^.!?]+[.!?]", text) or [text]
    return " ".join(s.strip() for s in sentences[:2])


def _acceptable(text, report):
    words = len(text.split())
    if words < 6 or words > 50 or FORBIDDEN.search(text):
        return False
    lower = text.lower()
    if report["verdict"] == "malignant":
        return "malignan" in lower and "benign" not in lower
    if report["verdict"] == "benign":
        return ("benign" in lower and "atypi" not in lower
                and not re.search(r"(consistent with|suggest\w*|favou?r\w*) malignan", lower))
    return "malignan" in lower or "indeterminate" in lower or "borderline" in lower


def _ask_model(report, temperature):
    lines = ["Assessment: {} ({} confidence)".format(report["assessment"], report["confidence"]),
             "Supporting findings:"]
    lines += ["- " + meaning for meaning, _ in report["findings"]] or ["- none"]
    # a minor conflicting finding should not make a confident impression hedge
    if report["against"] and report["confidence"] != "high":
        lines.append("Conflicting findings:")
        lines += ["- " + meaning for meaning, _ in report["against"]]
    if report["verdict"] == "indeterminate":
        lines.append("State that the features are borderline and tissue sampling is needed.")
    elif report["verdict"] == "benign":
        lines.append("End by saying the result should be correlated with clinical and imaging findings.")
    else:
        lines.append("End by saying histological confirmation is required.")

    body = json.dumps({
        "model": MODEL,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 120},
        "messages": [
            {"role": "system", "content": IMPRESSION_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ],
    }).encode("utf-8")
    request = urllib.request.Request(OLLAMA_URL + "/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        # the first reply can take a minute or more while the model loads into memory
        with urllib.request.urlopen(request, timeout=300) as response:
            reply = json.loads(response.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise DiagnosisError("AI model not installed (run: ollama pull {}).".format(MODEL))
        raise DiagnosisError("Ollama returned an error ({}).".format(e.code))
    except TimeoutError:
        raise DiagnosisError("The AI model took too long to respond.")
    except urllib.error.URLError:
        raise DiagnosisError("Could not reach Ollama: open Ollama and try again.")
    return reply.get("message", {}).get("content", "")


def diagnose(fields, inputs, probability, threshold, stats=None):
    '''The full report. "impression_source" is "ai" when the model's sentence
    passed the checks, otherwise "rule" with the reason in "note".'''
    report = analyse(fields, inputs, probability, threshold, stats)
    report["impression_source"] = "rule"
    report["note"] = ""

    try:
        for temperature in (0.2, 0.0):
            text = _clean(_ask_model(report, temperature))
            if _acceptable(text, report):
                report["impression"] = text
                report["impression_source"] = "ai"
                return report
        report["note"] = "The AI impression did not pass the accuracy checks, so a rule-based one is shown."
    except DiagnosisError as e:
        report["note"] = "{} A rule-based impression is shown.".format(e)

    report["impression"] = rule_impression(report)
    return report


def report_to_text(report):
    '''Plain-text version for the desktop GUI.'''
    lines = ["ASSESSMENT", "{} ({} confidence)".format(report["assessment"], report["confidence"]),
             "", "IMPRESSION", report["impression"], "", "KEY FINDINGS"]
    lines += ["- {}: {}".format(meaning.capitalize(), text) for meaning, text in report["findings"]]
    if report["against"] or report["caveats"]:
        lines += ["", "POINTS AGAINST"]
        lines += ["- {}: {}".format(meaning.capitalize(), text) for meaning, text in report["against"]]
        lines += ["- " + caveat for caveat in report["caveats"]]
    lines += ["", "NEXT STEPS"] + ["- " + step for step in report["next_steps"]]
    if report["note"]:
        lines += ["", report["note"]]
    return "\n".join(lines)
