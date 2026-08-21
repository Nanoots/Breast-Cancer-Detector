const THRESHOLD = 0.5;
const SVG_NS = "http://www.w3.org/2000/svg";

const fieldsContainer = document.getElementById("fields");
const form = document.getElementById("predict-form");
const clearBtn = document.getElementById("clear-btn");
const sampleBtn = document.getElementById("sample-btn");
const resultCard = document.getElementById("result-card");
const resultLabel = document.getElementById("result-label");
const resultProb = document.getElementById("result-prob");
const meterFill = document.getElementById("meter-fill");
const vizCard = document.getElementById("viz-card");

const inputs = {};

MODEL_DATA.inputFields.forEach(([key, label]) => {
  const wrap = document.createElement("div");
  wrap.className = "field";
  wrap.id = "field-" + key;

  const labelEl = document.createElement("label");
  labelEl.setAttribute("for", key);
  labelEl.textContent = label;

  const input = document.createElement("input");
  input.type = "number";
  input.step = "any";
  input.inputMode = "decimal";
  input.id = key;
  input.name = key;

  wrap.appendChild(labelEl);
  wrap.appendChild(input);
  fieldsContainer.appendChild(wrap);
  inputs[key] = input;
});

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

function calculateProbability(values) {
  const { featureMean, featureStd, supportVectors, dualCoef, intercept, gamma, plattA, plattB } = MODEL_DATA.svm;

  const x = values.map((v, i) => (v - featureMean[i]) / featureStd[i]);

  let decision = intercept;
  for (let s = 0; s < supportVectors.length; s++) {
    const sv = supportVectors[s];
    let squaredDist = 0;
    for (let i = 0; i < x.length; i++) {
      const d = sv[i] - x[i];
      squaredDist += d * d;
    }
    const kernel = Math.exp(-gamma * squaredDist);
    decision += dualCoef[s] * kernel;
  }

  return sigmoid(plattA * decision + plattB);
}

function readInputs() {
  const values = [];
  let firstInvalid = null;

  MODEL_DATA.inputFields.forEach(([key]) => {
    const el = inputs[key];
    const wrap = document.getElementById("field-" + key);
    const raw = el.value.trim();
    const value = parseFloat(raw);
    const valid = raw !== "" && Number.isFinite(value);

    wrap.classList.toggle("invalid", !valid);
    if (!valid && !firstInvalid) firstInvalid = el;
    values.push(value);
  });

  if (firstInvalid) {
    firstInvalid.focus();
    return null;
  }
  return values;
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const values = readInputs();
  if (!values) return;

  const probability = calculateProbability(values);
  const isMalignant = probability >= THRESHOLD;

  resultCard.hidden = false;
  resultLabel.textContent = isMalignant ? "MALIGNANT" : "BENIGN";
  resultLabel.className = "result-label " + (isMalignant ? "malignant" : "benign");
  resultProb.textContent = `Estimated probability of malignancy: ${(probability * 100).toFixed(1)}%`;
  meterFill.style.left = `${Math.min(100, Math.max(0, probability * 100))}%`;

  vizCard.hidden = false;
  drawSizeChart(values);
  drawProfileChart(values);

  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
});

clearBtn.addEventListener("click", () => {
  MODEL_DATA.inputFields.forEach(([key]) => {
    inputs[key].value = "";
    document.getElementById("field-" + key).classList.remove("invalid");
  });
  resultCard.hidden = true;
  vizCard.hidden = true;
});

sampleBtn.addEventListener("click", () => {
  MODEL_DATA.inputFields.forEach(([key], i) => {
    inputs[key].value = Number(MODEL_DATA.stats.mean[i]).toFixed(3);
    document.getElementById("field-" + key).classList.remove("invalid");
  });
});

// ---------------------------------------------------------------- charts

function svgEl(tag, attrs) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  return el;
}

function percentileOf(sortedArray, value) {
  let lo = 0, hi = sortedArray.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sortedArray[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  return (100 * lo) / sortedArray.length;
}

function drawSizeChart(values) {
  const svg = document.getElementById("size-chart");
  svg.innerHTML = "";

  const key = "radius_mean";
  const idx = MODEL_DATA.inputFields.findIndex(([k]) => k === key);
  const sample = values[idx];
  const spread = MODEL_DATA.stats.spreads[key];

  const padLeft = 70, padRight = 20, width = 320, rowH = 40;
  const plotW = width - padLeft - padRight;

  const allLows = [spread.benign.low, spread.malignant.low, sample];
  const allHighs = [spread.benign.high, spread.malignant.high, sample];
  const min = Math.min(...allLows) * 0.97;
  const max = Math.max(...allHighs) * 1.03;
  const scaleX = (v) => padLeft + ((v - min) / (max - min)) * plotW;

  const rows = [
    { name: "Benign", data: spread.benign, color: "#27ae60", y: 22 },
    { name: "Malignant", data: spread.malignant, color: "#c0392b", y: 22 + rowH },
  ];

  rows.forEach((row) => {
    svg.appendChild(svgEl("text", { x: 4, y: row.y + 4, "font-size": 10, fill: "#6b7785" })).textContent = row.name;
    svg.appendChild(svgEl("line", {
      x1: scaleX(row.data.low), x2: scaleX(row.data.high), y1: row.y, y2: row.y,
      stroke: row.color, "stroke-width": 1.5,
    }));
    svg.appendChild(svgEl("rect", {
      x: scaleX(row.data.q1), y: row.y - 8,
      width: Math.max(1, scaleX(row.data.q3) - scaleX(row.data.q1)), height: 16,
      fill: row.color, opacity: 0.3,
    }));
    svg.appendChild(svgEl("line", {
      x1: scaleX(row.data.median), x2: scaleX(row.data.median), y1: row.y - 10, y2: row.y + 10,
      stroke: row.color, "stroke-width": 2.5,
    }));
  });

  const sx = scaleX(sample);
  svg.appendChild(svgEl("line", { x1: sx, x2: sx, y1: 4, y2: 92, stroke: "#1f4e79", "stroke-width": 1.5, "stroke-dasharray": "4,3" }));
  const marker = svgEl("polygon", { points: `${sx - 5},98 ${sx + 5},98 ${sx},108`, fill: "#1f4e79" });
  svg.appendChild(marker);

  const percentile = percentileOf(MODEL_DATA.stats.sortedRadius, sample);
  document.getElementById("size-caption").textContent =
    `This case: ${sample.toFixed(2)} — bigger than ${percentile.toFixed(0)}% of all cases`;
}

function drawProfileChart(values) {
  const svg = document.getElementById("profile-chart");
  svg.innerHTML = "";

  const { mean, std, benignMean, malignantMean } = MODEL_DATA.stats;
  const labels = MODEL_DATA.shortLabels;
  const n = labels.length;

  const zScore = (v, i) => (v[i] - mean[i]) / std[i];
  const sampleZ = values.map((v, i) => zScore(values, i));
  const benignZ = benignMean.map((_, i) => zScore(benignMean, i));
  const malignantZ = malignantMean.map((_, i) => zScore(malignantMean, i));

  const reach = Math.max(3, ...sampleZ.map((z) => Math.abs(z) * 1.15));

  const padLeft = 90, padRight = 16, width = 320, rowH = 24, top = 10;
  const plotW = width - padLeft - padRight;
  const midX = padLeft + plotW / 2;
  const scaleX = (z) => padLeft + ((z + reach) / (2 * reach)) * plotW;

  svg.appendChild(svgEl("line", { x1: midX, x2: midX, y1: top, y2: top + n * rowH, stroke: "#c9cfd6", "stroke-width": 1 }));

  for (let i = 0; i < n; i++) {
    const y = top + i * rowH + rowH / 2;

    svg.appendChild(svgEl("text", { x: padLeft - 6, y: y + 3, "font-size": 9, fill: "#6b7785", "text-anchor": "end" })).textContent = labels[i];

    const z = sampleZ[i];
    const barColor = z >= 0 ? "#c0392b" : "#27ae60";
    const x1 = scaleX(Math.min(0, z));
    const x2 = scaleX(Math.max(0, z));
    svg.appendChild(svgEl("rect", { x: x1, y: y - 7, width: Math.max(0.5, x2 - x1), height: 14, fill: barColor, opacity: 0.65 }));

    const bx = scaleX(benignZ[i]);
    svg.appendChild(svgEl("line", { x1: bx, x2: bx, y1: y - 8, y2: y + 8, stroke: "#27ae60", "stroke-width": 2 }));

    const mx = scaleX(malignantZ[i]);
    svg.appendChild(svgEl("line", { x1: mx, x2: mx, y1: y - 8, y2: y + 8, stroke: "#c0392b", "stroke-width": 2 }));
  }
}
