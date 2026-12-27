/* MatRisk AI — static UI logic: hash router, metrics, dataset previews. */

const home = document.getElementById("home");
const stepView = document.getElementById("step-view");

/* ---------------------------------------------------------------- helpers */

const fmt = (v) => {
  if (v === null || v === undefined || v === "") return "—";
  const n = Number(v);
  if (typeof v === "string" && v.trim() !== "" && Number.isFinite(n) && /^-?\d*\.?\d+(e[+-]?\d+)?$/i.test(v)) {
    if (Number.isInteger(n)) return n.toLocaleString("en-US");
    return n.toLocaleString("en-US", { maximumFractionDigits: 4 });
  }
  return String(v);
};

const escapeHtml = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));

/* ---------------------------------------------------------------- metrics */

let dashboardCharts = null;
let redrawDashboardCharts = null;
let chartResizeFrame = null;

async function loadDashboardCharts() {
  if (dashboardCharts) return dashboardCharts;
  try {
    const res = await fetch("/data/charts");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    dashboardCharts = await res.json();
    return dashboardCharts;
  } catch (err) {
    return null;
  }
}

function drawBarChart(canvas, items, options = {}) {
  if (!canvas || !items.length) return;
  canvas.style.width = "100%";
  const width = Math.floor(canvas.getBoundingClientRect().width || canvas.parentElement?.clientWidth || 600);
  if (width <= 0) return;
  const height = options.height || 260;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  canvas.style.width = "100%";
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const margin = { top: 18, right: 18, bottom: 52, left: 58 };
  const chartWidth = width - margin.left - margin.right;
  const chartHeight = height - margin.top - margin.bottom;
  const maxValue = Math.max(...items.map((item) => item.value), 1);

  ctx.font = "11px Inter, sans-serif";
  ctx.strokeStyle = "rgba(120,160,210,.14)";
  ctx.fillStyle = "#93a3ba";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (let tick = 0; tick <= 4; tick++) {
    const y = margin.top + chartHeight - (tick / 4) * chartHeight;
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(width - margin.right, y);
    ctx.stroke();
    ctx.fillText(Math.round((tick / 4) * maxValue).toLocaleString("en-US"), margin.left - 8, y);
  }

  const slot = chartWidth / items.length;
  const barWidth = Math.min(48, slot * 0.58);
  items.forEach((item, index) => {
    const barHeight = (item.value / maxValue) * chartHeight;
    const x = margin.left + index * slot + (slot - barWidth) / 2;
    const y = margin.top + chartHeight - barHeight;
    ctx.fillStyle = item.color || "#38e0c4";
    ctx.fillRect(x, y, barWidth, barHeight);
    ctx.fillStyle = "#c2cede";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(item.label, x + barWidth / 2, margin.top + chartHeight + 10, slot - 4);
  });
}

function drawScatterChart(canvas, points) {
  if (!canvas || !points.length) return;
  canvas.style.width = "100%";
  const width = Math.floor(canvas.getBoundingClientRect().width || canvas.parentElement?.clientWidth || 600);
  if (width <= 0) return;
  const height = 280;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  canvas.style.width = "100%";
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const margin = { top: 18, right: 18, bottom: 48, left: 58 };
  const chartWidth = width - margin.left - margin.right;
  const chartHeight = height - margin.top - margin.bottom;
  const values = points.flatMap((point) => [point.target, point.predicted]);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;

  ctx.font = "11px Inter, sans-serif";
  ctx.fillStyle = "#93a3ba";
  ctx.strokeStyle = "rgba(120,160,210,.14)";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (let tick = 0; tick <= 4; tick++) {
    const y = margin.top + chartHeight - (tick / 4) * chartHeight;
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(width - margin.right, y);
    ctx.stroke();
    ctx.fillText((min + (tick / 4) * span).toFixed(2), margin.left - 8, y);
  }

  ctx.strokeStyle = "rgba(255,184,107,.55)";
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.moveTo(margin.left, margin.top + chartHeight);
  ctx.lineTo(width - margin.right, margin.top);
  ctx.stroke();
  ctx.setLineDash([]);

  points.forEach((point) => {
    const x = margin.left + ((point.target - min) / span) * chartWidth;
    const y = margin.top + chartHeight - ((point.predicted - min) / span) * chartHeight;
    ctx.beginPath();
    ctx.fillStyle = "rgba(56,224,196,.7)";
    ctx.arc(x, y, 2.5, 0, Math.PI * 2);
    ctx.fill();
  });

  ctx.fillStyle = "#93a3ba";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("Actual formation energy", margin.left + chartWidth / 2, margin.top + chartHeight + 16);
}

async function loadMetrics() {
  const grid =
    document.querySelector("#step-view:not(.hidden) #metrics-grid") ||
    document.getElementById("metrics-grid");
  if (!grid) return;
  try {
    const res = await fetch("/data/metrics");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    grid.innerHTML = data.models.map((m) => `
      <article class="metric-card">
        <h3>${escapeHtml(m.name)}</h3>
        <div class="metric-row"><span>RMSE</span><strong>${m.rmse}</strong></div>
        <div class="metric-row"><span>MAE</span><strong>${m.mae}</strong></div>
        <div class="metric-row"><span>R² score</span><strong>${m.r2}</strong></div>
      </article>`).join("");
  } catch (err) {
    grid.innerHTML = `<p class="error-text">Could not load metrics (${escapeHtml(err.message)}).</p>`;
  }
}

/* ---------------------------------------------------------------- steps */

const STEPS = {
  1: {
    title: "Data ingestion",
    eyebrow: "Step 01",
    lead: "Six datasets are already available in the project data files. Each card describes its source, and the preview shows existing rows from that dataset.",
    body: `
      <div id="dataset-grid" class="dataset-grid">
        <p class="muted">Loading datasets…</p>
      </div>
      <h2>Existing dataset volume</h2>
      <div class="chart-panel">
        <canvas id="dataset-volume-chart" aria-label="Existing row counts by dataset"></canvas>
      </div>
      <h2>Sources</h2>
      <div class="chips">
        <span class="chip">Materials Project API</span>
        <span class="chip">Yahoo Finance</span>
        <span class="chip">National Bridge Inventory style records</span>
        <span class="chip">Munich Re catastrophe records</span>
      </div>
      <p class="muted" style="margin-top:14px">
        The extraction clients live in <code>src/api_clients</code> and
        <code>src/data_extraction</code>. The loader writes each dataset to
        <code>data/DS*.csv</code>.
      </p>`,
    mount: mountDatasets,
  },
  2: {
    title: "Validation &amp; cleaning",
    eyebrow: "Step 02",
    lead: "The cleaner removes duplicate rows, drops rows without a key, removes empty columns and fills warm-up gaps in time series.",
    body: `
      <h2>What the cleaner does</h2>
      <div class="three-grid">
        <article class="panel">
          <h3>Duplicates</h3>
          <p>Exact duplicate rows and duplicate natural keys are dropped. DS1 uses material ID; DS2 and DS4 use date and commodity; DS5 uses date and element.</p>
        </article>
        <article class="panel">
          <h3>Missing values</h3>
          <p>Rows without a required key are dropped. Time series are forward and backward filled inside each group. Remaining numeric gaps use the median.</p>
        </article>
        <article class="panel">
          <h3>Schema checks</h3>
          <p>Each dataset has a fixed schema in <code>src/features/engineering.py</code>. Empty columns are reported, then removed.</p>
        </article>
      </div>
      <h2>Current data state</h2>
      <div class="panel">
        <div class="kv">
          <div><span>DS1 material properties</span><strong>2,003 rows · 20 columns · 0 duplicates</strong></div>
          <div><span>DS2 commodity prices</span><strong>26,079 rows · 0 duplicates</strong></div>
          <div><span>DS3 bridges</span><strong>5,000 rows · 0 duplicates</strong></div>
          <div><span>DS4 cross-domain features</span><strong>26,079 rows · 0 duplicates</strong></div>
          <div><span>DS5 element prices</span><strong>907 rows · 0 duplicates</strong></div>
          <div><span>DS6 historical failures</span><strong>2,000 rows · 0 duplicates</strong></div>
        </div>
      </div>
      <p class="muted" style="margin-top:14px">
        Report file: <code>data/logs/cleaning_report.json</code>.
      </p>`,
  },
  3: {
    title: "Feature engineering",
    eyebrow: "Step 03",
    lead: "Raw records become model-ready features. Material features teach the models crystal structure. Market features describe price behaviour.",
    body: `
      <h2>DS1 material features (12)</h2>
      <div class="chips">
        <span class="chip">n_elements</span>
        <span class="chip">spacegroup_number</span>
        <span class="chip">energy_above_hull_eV</span>
        <span class="chip">band_gap_eV</span>
        <span class="chip">density</span>
        <span class="chip">bulk_modulus_GPa</span>
        <span class="chip">shear_modulus_GPa</span>
        <span class="chip">youngs_modulus_GPa</span>
        <span class="chip">poisson_ratio</span>
        <span class="chip">elastic_anisotropy</span>
        <span class="chip">volume</span>
        <span class="chip">num_sites</span>
      </div>
      <h2>Other feature groups</h2>
      <div class="three-grid">
        <article class="panel">
          <h3>Market features</h3>
          <p>Daily and 5/21/63-day returns, annualised volatility, moving averages, Bollinger bands, RSI, MACD and momentum.</p>
        </article>
        <article class="panel">
          <h3>Cross-domain features</h3>
          <p>Material quality index (MQI), supply disruption probability, substitution elasticity, green premium and carbon intensity.</p>
        </article>
        <article class="panel">
          <h3>Asset features</h3>
          <p>Bridge age, corrosion rate, remaining thickness, fatigue cycles and condition rating.</p>
        </article>
      </div>
      <h2>Shared signals</h2>
      <p class="muted">
        <code>material_quality_index</code> and <code>corrosion_risk</code>
        link the material, bridge, commodity and risk views.
      </p>`,
  },
  4: {
    title: "Training &amp; evaluation",
    eyebrow: "Step 04",
    lead: "Two gradient-boosted models predict formation energy per atom. A Ridge meta model combines their outputs.",
    body: `
      <h2>Models</h2>
      <div class="three-grid">
        <article class="panel">
          <h3>XGBoost</h3>
          <p>12 features, 5-fold out-of-fold predictions. RMSE 0.4890 · MAE 0.3480 · R² 0.7119.</p>
        </article>
        <article class="panel">
          <h3>LightGBM</h3>
          <p>5-fold out-of-fold predictions, 2,000 rounds with early stopping. RMSE 0.4893 · MAE 0.3553 · R² 0.7115.</p>
        </article>
        <article class="panel">
          <h3>Meta Ridge</h3>
          <p>Combines both out-of-fold outputs. Tuned with 100 Optuna trials. RMSE 0.4864 · MAE 0.3488 · R² 0.7149.</p>
        </article>
      </div>
      <h2>Model comparison</h2>
      <div class="chart-grid">
        <div class="chart-panel">
          <h3>RMSE and MAE</h3>
          <canvas id="model-error-chart" aria-label="Model RMSE and MAE comparison"></canvas>
        </div>
        <div class="chart-panel">
          <h3>R² score</h3>
          <canvas id="model-r2-chart" aria-label="Model R squared comparison"></canvas>
        </div>
      </div>
      <h2>Prediction outcomes</h2>
      <div class="chart-panel">
        <canvas id="prediction-scatter-chart" aria-label="Actual versus predicted formation energy"></canvas>
      </div>
      <h2>Live metrics</h2>
      <div id="metrics-grid" class="metrics-grid">
        <p class="muted">Loading metrics…</p>
      </div>
      <h2>Tracking</h2>
      <p class="muted">
        Runs are logged with MLflow (<code>mlruns/</code> and <code>mlflow.db</code>).
        Metrics are stored in <code>models/*_metrics.json</code>.
      </p>`,
  },
  5: {
    title: "Prediction API",
    eyebrow: "Step 05",
    lead: "The service exposes four domain endpoints. All are protected with a bearer token.",
    body: `
      <h2>Endpoints</h2>
      <div class="panel">
        <div class="kv">
          <div><span><code>POST /predict/material</code></span><strong>Formation energy from 12 DS1 features</strong></div>
          <div><span><code>POST /predict/commodity</code></span><strong>Commodity risk from price and supplier risk</strong></div>
          <div><span><code>POST /predict/bridge</code></span><strong>Bridge risk from load, exposure and material quality</strong></div>
          <div><span><code>POST /predict/risk</code></span><strong>Cross-domain risk from usage and maintenance</strong></div>
        </div>
      </div>
      <h2>Example request</h2>
      <pre class="code">curl -X POST http://127.0.0.1:8000/predict/material \\
  -H "Authorization: Bearer alice" \\
  -H "Content-Type: application/json" \\
  -d '{
    "n_elements": 2,
    "spacegroup_number": 194,
    "energy_above_hull_eV": 0.0,
    "band_gap_eV": 0.04,
    "density": 7.4,
    "poisson_ratio": 0.31,
    "volume": 46.2,
    "num_sites": 4
  }'</pre>
      <p class="muted">
        The service rejects a request that leaves out a required material
        feature. It returns HTTP 400 and names the missing fields. Predictions
        are never built from filled-in or guessed values.
      </p>
      <p class="muted">
        Interactive schema: <a href="/docs" target="_blank" rel="noopener" style="color:var(--accent)">/docs</a>.
      </p>`,
  },
};

async function mountDatasets() {
  const grid = document.getElementById("dataset-grid");
  if (!grid) return;
  try {
    const res = await fetch("/data/catalog");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const items = await res.json();
    grid.innerHTML = items.map((d) => `
      <article class="dataset-card" id="card-${d.key}">
        <div class="tag-row"><span class="tag">${d.key}</span></div>
        <h3>${escapeHtml(d.title)}</h3>
        <p>${escapeHtml(d.description)}</p>
        <div class="dataset-meta">
          <span>${d.rows.toLocaleString("en-US")} rows</span>
          <span>5 columns shown</span>
        </div>
        <button class="small-btn" data-dataset="${d.key}">Preview existing data</button>
        <div class="data-panel" id="preview-${d.key}"></div>
      </article>`).join("");

    grid.querySelectorAll("button[data-dataset]").forEach((btn) => {
      btn.addEventListener("click", () => togglePreview(btn));
    });
  } catch (err) {
    grid.innerHTML = `<p class="error-text">Could not load the dataset list (${escapeHtml(err.message)}).</p>`;
  }
}

async function togglePreview(btn) {
  const key = btn.dataset.dataset;
  const box = document.getElementById(`preview-${key}`);
  const showing = btn.dataset.open === "1";

  if (showing) {
    box.innerHTML = "";
    btn.dataset.open = "0";
    btn.textContent = "Preview existing data";
    return;
  }

  btn.disabled = true;
  btn.textContent = "Loading…";
  try {
    const res = await fetch(`/data/preview/${key}?limit=8`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const head = data.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
    const rows = data.rows.map((row) => `
      <tr>${data.columns.map((c) => `<td>${escapeHtml(fmt(row[c]))}</td>`).join("")}</tr>`).join("");
    box.innerHTML = `
      <table class="data-table">
        <thead><tr>${head}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <p class="panel-note">
        Showing ${data.rows.length} rows · ${data.total_columns} columns in the file
      </p>`;
    btn.dataset.open = "1";
    btn.textContent = "Hide data preview";
  } catch (err) {
    box.innerHTML = `<p class="error-text">Preview failed: ${escapeHtml(err.message)}</p>`;
    btn.textContent = "Try again";
  } finally {
    btn.disabled = false;
  }
}

function renderStep(n) {
  n = Number(n);
  const step = STEPS[n];
  if (!step) { location.hash = "#/"; return; }
  redrawDashboardCharts = null;
  home.classList.add("hidden");
  stepView.classList.remove("hidden");
  stepView.innerHTML = `
    <div class="step-page">
      <a class="back-link" href="#/">← Back to home</a>
      <header class="step-header">
        <p class="eyebrow">${step.eyebrow}</p>
        <h1>${step.title}</h1>
        <p>${step.lead}</p>
      </header>
      <div class="step-body">${step.body}</div>
    </div>`;
  window.scrollTo({ top: 0 });
  loadMetrics();
  loadDashboardCharts().then((chartData) => {
    if (!chartData) return;
    const renderCharts = () => {
      if (location.hash !== `#/step/${n}`) return;
      if (n === 1) {
        const canvas = document.getElementById("dataset-volume-chart");
        if (canvas) {
          drawBarChart(canvas, chartData.datasets.map((item) => ({
            label: item.key,
            value: item.rows,
            color: item.key === "DS1" ? "#38e0c4" : "#8b7bff",
          })));
        }
      }
      if (n === 4) {
        const errorCanvas = document.getElementById("model-error-chart");
        const r2Canvas = document.getElementById("model-r2-chart");
        const scatterCanvas = document.getElementById("prediction-scatter-chart");
        if (errorCanvas) {
          drawBarChart(errorCanvas, chartData.model_metrics.flatMap((item) => [
            { label: `${item.name} RMSE`, value: item.rmse, color: "#38e0c4" },
            { label: `${item.name} MAE`, value: item.mae, color: "#ffb86b" },
          ]), { height: 280 });
        }
        if (r2Canvas) {
          drawBarChart(r2Canvas, chartData.model_metrics.map((item) => ({
            label: item.name,
            value: item.r2,
            color: "#8b7bff",
          })), { height: 280 });
        }
        if (scatterCanvas) {
          drawScatterChart(scatterCanvas, chartData.predictions);
        }
      }
    };
    redrawDashboardCharts = renderCharts;
    requestAnimationFrame(() => requestAnimationFrame(renderCharts));
    setTimeout(renderCharts, 100);
    setTimeout(renderCharts, 500);
  });
  if (step.mount) step.mount();
}

/* ---------------------------------------------------------------- router */

function route() {
  const match = location.hash.match(/^#\/step\/(\d+)$/);
  if (match) {
    renderStep(match[1]);
  } else {
    stepView.classList.add("hidden");
    stepView.innerHTML = "";
    home.classList.remove("hidden");
    loadMetrics();
  }
}

window.addEventListener("resize", () => {
  if (!redrawDashboardCharts || chartResizeFrame !== null) return;
  chartResizeFrame = requestAnimationFrame(() => {
    chartResizeFrame = null;
    redrawDashboardCharts();
  });
});

document.addEventListener("click", (event) => {
  const link = event.target.closest?.('a[href^="#"]');
  if (!link) return;
  event.preventDefault();
  location.hash = link.getAttribute("href");
});

window.addEventListener("hashchange", route);
route();
