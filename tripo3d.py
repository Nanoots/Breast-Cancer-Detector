'''
Breast Cancer Detector - 3D nucleus model with Tripo AI

Turns the ten nuclear measurements into a short text description of the
nucleus (size, outline, indentations, symmetry, chromatin texture) and asks
Tripo's text-to-model API (https://developers.tripo3d.ai) to build a 3D model
of it. Generating spends Tripo credits, so nothing here runs on its own: the
app calls generate() only when the person presses its button.

Each measurement is banded (low / typical / high against the reference
dataset), so many samples share one description. Finished models are kept in
model_cache/ under a hash of their prompt, so the same description is never
paid for twice, even after a restart.

Setup: put TRIPO_API_KEY in .streamlit/secrets.toml or the environment.
'''
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://openapi.tripo3d.ai/v3"
MODEL_VERSION = "v3.1-20260211"
CACHE_DIR = Path(__file__).parent / "model_cache"
POLL_SECONDS = 2.5
TIMEOUT_SECONDS = 300

# z-score past which a measurement counts as clearly low or high
BAND = 0.6


class TripoError(Exception):
    pass


def api_key():
    key = os.environ.get("TRIPO_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("TRIPO_API_KEY")
    except Exception:
        return None


def _band(z):
    return "low" if z < -BAND else "high" if z > BAND else "mid"


SIZE_FIELDS = ("radius_mean", "perimeter_mean", "area_mean")
SIZE_LABELS = {"low": "Small", "mid": "Medium", "high": "Enlarged"}


def size_band(fields, inputs, stats):
    '''The model's size comes only from radius, perimeter and area, averaged as z-scores.'''
    z = dict(zip((key for key, _ in fields), stats.z_scores(inputs)))
    return _band(sum(z[key] for key in SIZE_FIELDS) / len(SIZE_FIELDS))


def build_prompt(fields, inputs, stats, malignant):
    '''Describe the nucleus in words a 3D model generator can draw.'''
    z = dict(zip((key for key, _ in fields), stats.z_scores(inputs)))
    size = size_band(fields, inputs, stats)
    contour = _band((z["concavity_mean"] + z["concave_points_mean"] + z["compactness_mean"]) / 3)
    rough = _band((z["smoothness_mean"] + z["fractal_dimension_mean"]) / 2)
    texture = _band(z["texture_mean"])
    symmetry = _band(z["symmetry_mean"])

    shape = {
        "low": "a smooth, round, almost perfectly spherical",
        "mid": "a slightly oval, gently lobed",
        "high": "a misshapen, lumpy, irregular",
    }[contour]
    parts = [
        f"A single isolated human breast cell nucleus, {shape} nucleus",
        {"low": "small and compact", "mid": "medium sized", "high": "greatly enlarged and swollen"}[size],
        {"low": "with a few shallow dimples",
         "mid": "with several shallow indentations",
         "high": "with many deep notches, clefts and folds in its membrane"}[contour],
        {"low": "smooth membrane surface", "mid": "faintly bumpy membrane surface",
         "high": "rough, wrinkled, crinkled membrane surface"}[rough],
        {"low": "fine, even, uniform chromatin texture",
         "mid": "lightly speckled chromatin texture",
         "high": "coarse, clumped, granular chromatin texture"}[texture],
        {"low": "symmetric", "mid": "slightly asymmetric", "high": "clearly lopsided and asymmetric"}[symmetry],
    ]
    if malignant:
        parts.append("one or two prominent dark nucleoli visible")
    parts.append("realistic biomedical 3D illustration colour: warm rose pink and coral surface "
                 "with salmon highlights and darker crimson red in the folds and crevices, "
                 "photorealistic organic texture like a medical cell render, "
                 "standalone object, no background, no text")
    return ", ".join(parts) + "."


def _request(method, path, body=None):
    key = api_key()
    if not key:
        raise TripoError("No Tripo API key. Add TRIPO_API_KEY to .streamlit/secrets.toml.")
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(API_URL + path, data=data, method=method, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as error:
        try:
            payload = json.loads(error.read())
        except Exception:
            raise TripoError(f"Tripo returned HTTP {error.code}.") from None
    except urllib.error.URLError as error:
        raise TripoError(f"Could not reach Tripo: {error.reason}") from None
    if payload.get("code") != 0:
        message = payload.get("message") or payload.get("error") or payload
        raise TripoError(f"Tripo error {payload.get('code')}: {message}")
    return payload["data"]


def balance():
    '''Remaining credit in USD, or None if it cannot be read.'''
    try:
        return float(_request("GET", "/account/balance").get("balance_amount", 0))
    except (TripoError, ValueError, TypeError):
        return None


def _cache_path(prompt):
    return CACHE_DIR / (hashlib.sha256(prompt.encode()).hexdigest()[:16] + ".glb")


def cached(prompt):
    '''The model already generated for this prompt, as bytes, or None.'''
    path = _cache_path(prompt)
    return path.read_bytes() if path.exists() else None


def generate(prompt, on_progress=None):
    '''Create a text-to-model task, wait for it and return the GLB bytes.

    on_progress(percent, status) is called while waiting.'''
    model = cached(prompt)
    if model is not None:
        return model

    task_id = _request("POST", "/generation/text-to-model", {
        "prompt": prompt,
        "model": MODEL_VERSION,
        "negative_prompt": "text, label, base, pedestal, multiple objects",
        "texture": True,
        "pbr": True,
        "texture_quality": "standard",
        "face_limit": 40000,
    })["task_id"]

    deadline = time.monotonic() + TIMEOUT_SECONDS
    while True:
        task = _request("GET", f"/tasks/{task_id}")
        status = task.get("status")
        if on_progress:
            on_progress(int(task.get("progress") or 0), status)
        if status == "success":
            break
        if status in ("failed", "cancelled", "banned", "expired"):
            raise TripoError(task.get("error_message") or f"Generation {status}.")
        if time.monotonic() > deadline:
            raise TripoError("Tripo is taking too long. Try again in a few minutes.")
        time.sleep(POLL_SECONDS)

    url = (task.get("output") or {}).get("model_url")
    if not url:
        raise TripoError("Tripo finished but returned no model file.")
    # the download link is short-lived, so fetch it straight away
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            model = response.read()
    except urllib.error.URLError as error:
        raise TripoError(f"Could not download the model: {error}") from None

    CACHE_DIR.mkdir(exist_ok=True)
    _cache_path(prompt).write_bytes(model)
    return model
