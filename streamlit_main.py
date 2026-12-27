from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import html as st_html

st.set_page_config(page_title="MatRisk AI", page_icon="M", layout="wide")


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

DATASETS = {
    "DS1": ("Material properties", "DS1_material_properties.csv"),
    "DS2": ("Commodity prices", "DS2_commodity_prices_10yr.csv"),
    "DS3": ("Infrastructure bridges", "DS3_infrastructure_bridges.csv"),
    "DS4": ("Cross-domain features", "DS4_crossdomain_features_daily.csv"),
    "DS5": ("Element prices", "DS5_element_prices_monthly.csv"),
    "DS6": ("Historical failures", "DS6_historical_failures.csv"),
}

UI_DIR = ROOT / "src" / "ui"

# Dataset cards shown on the static UI step 1 (same fields as /data/catalog).
UI_CATALOG = {
    "DS1": {
        "title": "DS1 — Material properties",
        "description": "Crystal structure, chemistry and mechanical properties of inorganic materials from the Materials Project.",
        "columns": ["material_id", "formula", "crystal_system", "formation_energy_per_atom_eV", "band_gap_eV", "density"],
    },
    "DS2": {
        "title": "DS2 — Commodity prices (10 years)",
        "description": "Daily open, close and volume for industrial commodities, with derived returns and volatility.",
        "columns": ["date", "commodity", "close", "daily_return", "volatility_21d_ann"],
    },
    "DS3": {
        "title": "DS3 — Infrastructure bridges",
        "description": "Bridge inventory with age, corrosion, condition rating and financial exposure.",
        "columns": ["bridge_id", "material", "year_built", "condition_rating", "corrosion_rate_mm_yr"],
    },
    "DS4": {
        "title": "DS4 — Cross-domain features",
        "description": "Daily material quality index, supply disruption risk, substitution elasticity and carbon metrics.",
        "columns": ["date", "commodity", "mqi", "supply_disruption_prob", "green_premium_per_kg"],
    },
    "DS5": {
        "title": "DS5 — Element prices (monthly)",
        "description": "Monthly price per kilogram for chemical elements, with base price and return.",
        "columns": ["date", "element", "price_usd_per_kg", "monthly_return"],
    },
    "DS6": {
        "title": "DS6 — Historical failures",
        "description": "Past structural failures with material, failure mode, severity and loss ratio.",
        "columns": ["event_id", "event_year", "structure_type", "failure_mode", "severity", "loss_ratio"],
    },
}


@st.cache_data(show_spinner=False)
def load_dataset(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    return pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_metrics() -> pd.DataFrame:
    rows = []
    metric_files = [
        ("XGBoost", "xgboost_metrics.json", "rmse", "mae", "r2"),
        ("LightGBM", "lightgbm_metrics.json", "rmse", "mae", "r2"),
        ("Meta Ridge", "meta_optuna_summary.json", "final_rmse", "final_mae", "final_r2"),
    ]
    for model, filename, rmse_key, mae_key, r2_key in metric_files:
        path = MODEL_DIR / filename
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "Model": model,
            "RMSE": data.get(rmse_key),
            "MAE": data.get(mae_key),
            "R²": data.get(r2_key),
            "Rows": data.get("n_rows"),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_outcomes() -> pd.DataFrame:
    path = MODEL_DIR / "meta_oof.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if not {"target", "pred"}.issubset(frame.columns):
        return pd.DataFrame()
    frame = frame[["target", "pred"]].apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame.rename(columns={"target": "Actual", "pred": "Predicted"})
    frame["Residual"] = frame["Predicted"] - frame["Actual"]
    return frame


def dataset_counts() -> pd.DataFrame:
    rows = []
    for key, (title, filename) in DATASETS.items():
        frame = load_dataset(filename)
        rows.append({"Dataset": key, "Name": title, "Rows": len(frame)})
    return pd.DataFrame(rows)


def show_overview() -> None:
    st.title("MatRisk AI")
    st.caption("Material, commodity, and infrastructure risk analytics")

    counts = dataset_counts()
    metrics = load_metrics()
    total_rows = int(counts["Rows"].sum()) if not counts.empty else 0
    best_r2 = metrics["R²"].max() if not metrics.empty else None
    left, middle, right = st.columns(3)
    left.metric("Datasets", len(DATASETS))
    middle.metric("Existing records", f"{total_rows:,}")
    right.metric("Best saved R²", f"{best_r2:.4f}" if pd.notna(best_r2) else "Not available")

    st.subheader("Data volume")
    chart = px.bar(
        counts,
        x="Dataset",
        y="Rows",
        color="Dataset",
        hover_data={"Name": True, "Rows": ":,", "Dataset": False},
        color_discrete_sequence=["#0d9488", "#e76f51", "#4d8698", "#e9c46a", "#6d8d68", "#8c6f9e"],
    )
    chart.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Rows", margin=dict(t=20, b=10))
    st.plotly_chart(chart, use_container_width=True)
    st.caption("Counts are read from the existing CSVs in the repository's data folder.")

    st.subheader("Model snapshot")
    if metrics.empty:
        st.info("No saved model metrics are available.")
    else:
        cols = st.columns(len(metrics))
        for column, row in zip(cols, metrics.to_dict("records")):
            with column:
                score = row["R²"]
                st.metric(row["Model"], f"R² {score:.4f}" if pd.notna(score) else "R² unavailable")
                st.caption(f"RMSE {row['RMSE']:.4f} · MAE {row['MAE']:.4f}")


def show_data_explorer() -> None:
    st.title("Data explorer")
    st.caption("Inspect the existing project CSVs, their coverage, and selected feature relationships.")
    key = st.selectbox("Dataset", list(DATASETS), format_func=lambda value: f"{value} · {DATASETS[value][0]}")
    title, filename = DATASETS[key]
    frame = load_dataset(filename)
    if frame.empty:
        st.warning(f"{filename} is missing or empty.")
        return

    left, middle, right = st.columns(3)
    left.metric("Rows", f"{len(frame):,}")
    middle.metric("Columns", len(frame.columns))
    missing = float(frame.isna().mean().mean() * 100)
    right.metric("Missing cells", f"{missing:.1f}%")

    st.subheader(title)
    st.dataframe(frame.head(500), use_container_width=True, hide_index=True)
    st.caption(f"Showing up to 500 of {len(frame):,} existing rows.")

    missing_by_column = (
        frame.isna().mean().mul(100).sort_values(ascending=False).head(15)
        .rename_axis("Column").reset_index(name="Missing %")
    )
    st.subheader("Column completeness")
    chart = px.bar(
        missing_by_column.sort_values("Missing %"),
        x="Missing %",
        y="Column",
        orientation="h",
        color="Missing %",
        color_continuous_scale=["#0d9488", "#e9c46a", "#e76f51"],
    )
    chart.update_layout(yaxis_title=None, margin=dict(l=20, r=20, t=20, b=20), coloraxis_showscale=False)
    st.plotly_chart(chart, use_container_width=True)

    date_columns = [column for column in frame if "date" in column.lower()]
    numeric_columns = frame.select_dtypes(include="number").columns.tolist()
    if date_columns and numeric_columns:
        st.subheader("Time-series view")
        date_column = date_columns[0]
        value_column = st.selectbox("Numeric field", numeric_columns, key=f"series-{key}")
        series = frame[[date_column, value_column]].copy()
        series[date_column] = pd.to_datetime(series[date_column], errors="coerce")
        series = series.dropna().sort_values(date_column).tail(3000)
        if not series.empty:
            st.plotly_chart(px.line(series, x=date_column, y=value_column), use_container_width=True)


def show_evaluation() -> None:
    st.title("Model evaluation and outcomes")
    st.caption("Saved evaluation artifacts and out-of-fold predictions currently present in models/.")
    metrics = load_metrics()
    if metrics.empty:
        st.info("No model metrics are available.")
    else:
        error_frame = metrics.melt(
            id_vars="Model", value_vars=["RMSE", "MAE"], var_name="Metric", value_name="Error"
        )
        error_chart = px.bar(
            error_frame, x="Model", y="Error", color="Metric", barmode="group",
            color_discrete_map={"RMSE": "#0d9488", "MAE": "#e76f51"},
        )
        error_chart.update_layout(yaxis_title="Error (eV/atom)", legend_title=None)
        score_chart = px.bar(
            metrics, x="Model", y="R²", color="Model",
            color_discrete_sequence=["#0d9488", "#e76f51", "#4d8698"],
        )
        score_chart.update_yaxes(range=[0, 1])
        score_chart.update_layout(showlegend=False, yaxis_title="R²")
        left, right = st.columns(2)
        left.plotly_chart(error_chart, use_container_width=True)
        right.plotly_chart(score_chart, use_container_width=True)
        st.dataframe(metrics, use_container_width=True, hide_index=True)

    outcomes = load_outcomes()
    if outcomes.empty:
        st.info("No Meta Ridge OOF predictions are available for outcome plots.")
        return

    st.subheader("Meta Ridge: actual vs predicted")
    st.caption(f"Showing {len(outcomes):,} saved out-of-fold predictions. The dashed line marks perfect agreement.")
    scatter = px.scatter(
        outcomes,
        x="Actual",
        y="Predicted",
        opacity=0.55,
        color_discrete_sequence=["#0d9488"],
        hover_data={"Residual": ":.4f"},
    )
    low = min(outcomes["Actual"].min(), outcomes["Predicted"].min())
    high = max(outcomes["Actual"].max(), outcomes["Predicted"].max())
    scatter.add_trace(go.Scatter(
        x=[low, high], y=[low, high], mode="lines", name="Ideal",
        line={"dash": "dash", "color": "#e76f51"},
    ))
    scatter.update_layout(xaxis_title="Actual formation energy (eV/atom)", yaxis_title="Predicted formation energy (eV/atom)")
    st.plotly_chart(scatter, use_container_width=True)

    residual_chart = px.histogram(outcomes, x="Residual", nbins=40, color_discrete_sequence=["#4d8698"])
    residual_chart.update_layout(xaxis_title="Prediction error (eV/atom)", yaxis_title="Count")
    st.plotly_chart(residual_chart, use_container_width=True)
    st.warning("These charts summarize saved model artifacts; they do not indicate that the current DS1 CSV has been used to retrain these models.")


@st.cache_resource(show_spinner="Loading prediction models...")
def load_service():
    """Load the existing inference service once. Return the error on failure."""
    try:
        from src.inference.inference_service import InferenceService
        return InferenceService()
    except Exception as exc:  # optional ML packages or artifacts missing
        return exc


def models_available() -> bool:
    return any((MODEL_DIR / name).exists() for name in ("xgboost.pkl", "lightgbm.pkl", "meta_ridge.pkl"))


def show_prediction() -> None:
    st.title("Material prediction")
    st.caption("Predict material properties with the saved XGBoost, LightGBM and meta Ridge models.")

    if not models_available():
        st.warning(
            "No saved model files were found in models/. "
            "Model files (*.pkl) are ignored by git, so add them to the deployment to enable this page."
        )
        return

    service = load_service()
    if isinstance(service, Exception):
        st.error(f"The prediction service could not start: {service}")
        return

    with st.form("material-form"):
        st.subheader("Required features")
        left, right, third = st.columns(3)
        n_elements = left.number_input("Number of elements", min_value=1, max_value=12, value=4, step=1)
        spacegroup_number = right.number_input("Space group number", min_value=1, max_value=230, value=14, step=1)
        num_sites = third.number_input("Number of sites", min_value=0.1, value=20.0, step=1.0)
        energy_above_hull = left.number_input("Energy above hull (eV)", min_value=0.0, value=0.02, step=0.01, format="%.4f")
        band_gap = right.number_input("Band gap (eV)", min_value=0.0, value=1.5, step=0.1, format="%.4f")
        density = third.number_input("Density (g/cm3)", min_value=0.0, value=2.85, step=0.1, format="%.4f")
        poisson_ratio = left.number_input("Poisson ratio", min_value=-1.0, max_value=1.0, value=0.29, step=0.01, format="%.4f")
        volume = right.number_input("Volume (A3)", min_value=0.0, value=214.4, step=1.0, format="%.4f")

        st.subheader("Optional elastic features")
        st.caption("These fields are empty in the training data. Leave them off for a prediction that matches training.")
        use_optional = st.checkbox("Include optional elastic features")
        opt = st.columns(4)
        bulk_modulus = opt[0].number_input("Bulk modulus (GPa)", value=0.0, step=1.0)
        shear_modulus = opt[1].number_input("Shear modulus (GPa)", value=0.0, step=1.0)
        youngs_modulus = opt[2].number_input("Young's modulus (GPa)", value=0.0, step=1.0)
        anisotropy = opt[3].number_input("Elastic anisotropy", value=0.0, step=0.1)

        submitted = st.form_submit_button("Predict")

    if not submitted:
        return

    payload = {
        "n_elements": int(n_elements),
        "spacegroup_number": int(spacegroup_number),
        "energy_above_hull_eV": float(energy_above_hull),
        "band_gap_eV": float(band_gap),
        "density": float(density),
        "poisson_ratio": float(poisson_ratio),
        "volume": float(volume),
        "num_sites": float(num_sites),
    }
    if use_optional:
        payload.update({
            "bulk_modulus_GPa": float(bulk_modulus),
            "shear_modulus_GPa": float(shear_modulus),
            "youngs_modulus_GPa": float(youngs_modulus),
            "elastic_anisotropy": float(anisotropy),
        })

    try:
        result = service.predict_material(payload)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    prediction = result["prediction"]
    rows = [
        {"Target": target, "Value": value}
        for target, value in prediction.items()
        if target != "material_id" and pd.notna(value)
    ]
    left, right = st.columns(2)
    left.metric("Confidence", f"{result['confidence_score']:.2f}")
    right.metric("Model", result["model_used"])
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("The models loaded, but no target value could be computed. Check that the model files match the training features.")


def _saved_metrics() -> list:
    rows = []
    for model, filename, rmse_key, mae_key, r2_key in (
        ("XGBoost", "xgboost_metrics.json", "rmse", "mae", "r2"),
        ("LightGBM", "lightgbm_metrics.json", "rmse", "mae", "r2"),
        ("Meta Ridge", "meta_optuna_summary.json", "final_rmse", "final_mae", "final_r2"),
    ):
        path = MODEL_DIR / filename
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "name": model,
            "rmse": round(data.get(rmse_key, 0), 4),
            "mae": round(data.get(mae_key, 0), 4),
            "r2": round(data.get(r2_key, 0), 4),
        })
    return rows


@st.cache_data(show_spinner=False)
def ui_payload() -> dict:
    """Data for the static UI in src/ui, shaped like the FastAPI /data endpoints."""
    catalog, chart_datasets, previews = [], [], {}
    for key, meta in UI_CATALOG.items():
        frame = load_dataset(DATASETS[key][1])
        available = [c for c in meta["columns"] if c in frame.columns]
        rows = json.loads(frame.head(8)[available].to_json(orient="records")) if len(frame) and available else []
        catalog.append({
            "key": key,
            "title": meta["title"],
            "description": meta["description"],
            "columns": available,
            "rows": len(frame),
        })
        chart_datasets.append({"key": key, "label": meta["title"], "rows": len(frame)})
        previews[key] = {
            "key": key,
            "title": meta["title"],
            "total_columns": len(frame.columns),
            "columns": available,
            "rows": rows,
        }

    predictions = []
    oof_path = MODEL_DIR / "meta_oof.csv"
    if oof_path.exists():
        oof = pd.read_csv(oof_path)
        if {"target", "pred"}.issubset(oof.columns):
            valid = oof[["target", "pred"]].apply(pd.to_numeric, errors="coerce").dropna().head(250)
            predictions = [
                {"target": float(target), "predicted": float(pred)}
                for target, pred in valid.itertuples(index=False)
            ]

    metrics = {"models": _saved_metrics()}
    summary = MODEL_DIR / "meta_optuna_summary.json"
    if summary.exists():
        metrics["meta_trials"] = json.loads(summary.read_text(encoding="utf-8")).get("n_trials", 0)

    return {
        "catalog": catalog,
        "metrics": metrics,
        "charts": {"datasets": chart_datasets, "model_metrics": _saved_metrics(), "predictions": predictions},
        "previews": previews,
    }


def _image_data_uri(path: Path, max_width: int = 720) -> str | None:
    try:
        from PIL import Image, ImageFile
    except Exception:
        return None
    if not path.exists():
        return None
    # Two asset files are missing their end marker; decode what is present.
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.width > max_width:
                height = round(image.height * max_width / image.width)
                image = image.resize((max_width, height))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=72, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return None
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous


# Runs inside the embedded UI before app.js. It answers the /data/* fetches
# from the payload above, because Streamlit has no FastAPI routes.
_FETCH_SHIM = """
(function () {
  const DATA = __PAYLOAD__;
  const ok = (data) => ({ ok: true, status: 200, json: () => Promise.resolve(data) });
  const realFetch = window.fetch ? window.fetch.bind(window) : null;
  window.fetch = function (url, options) {
    const path = String(url);
    if (path.indexOf("/data/catalog") === 0) return Promise.resolve(ok(DATA.catalog));
    if (path.indexOf("/data/metrics") === 0) return Promise.resolve(ok(DATA.metrics));
    if (path.indexOf("/data/charts") === 0) return Promise.resolve(ok(DATA.charts));
    const match = path.match(/^\\/data\\/preview\\/([A-Za-z0-9]+)/);
    if (match) {
      const entry = DATA.previews[match[1].toUpperCase()];
      if (entry) return Promise.resolve(ok(entry));
      return Promise.resolve({ ok: false, status: 404, json: () => Promise.resolve({ detail: "Unknown dataset" }) });
    }
    return realFetch ? realFetch(url, options) : Promise.resolve({ ok: false, status: 404, json: () => Promise.resolve({}) });
  };

})();
"""


@st.cache_data(show_spinner="Loading project UI...")
def ui_html() -> str:
    """Build one HTML page from the files in src/ui (CSS, JS and images inlined)."""
    if not UI_DIR.exists():
        return ""
    index = (UI_DIR / "index.html").read_text(encoding="utf-8")
    styles = (UI_DIR / "styles.css").read_text(encoding="utf-8")
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")

    index = re.sub(r"\s*<link[^>]+fonts\.(?:googleapis|gstatic)\.com[^>]*>", "", index)
    images = {}
    for name in ("materials", "commodities", "infrastructure", "industry"):
        data_uri = _image_data_uri(UI_DIR / "assets" / f"{name}.jpg")
        if data_uri:
            images[name] = data_uri
            index = index.replace(f'src="assets/{name}.jpg"', f'src="{data_uri}"')
    for name, data_uri in images.items():
        styles = styles.replace(f'url("assets/{name}.jpg")', f'url("{data_uri}")')
    # The page runs inside a fixed-height frame, so the hero must not use frame viewport units.
    styles += "\n.hero { min-height: min(88vh, 620px); }\n"
    index = index.replace('<link rel="stylesheet" href="styles.css" />', "<style>\n" + styles + "\n</style>")

    payload = json.dumps(ui_payload()).replace("</", "<\\/")
    shim = "<script>" + _FETCH_SHIM.replace("__PAYLOAD__", payload) + "</script>"
    script = script.replace("</script", "<\\/script")
    index = index.replace('<script src="app.js"></script>', shim + "\n<script>\n" + script + "\n</script>")
    frame_resize = """
<script>
(() => {
  const frame = window.frameElement;
  if (!frame) return;
  const resizeFrame = () => {
    frame.style.height = `${document.body.scrollHeight}px`;
  };
  const observer = new ResizeObserver(resizeFrame);
  observer.observe(document.documentElement);
  observer.observe(document.body);
  window.addEventListener("load", resizeFrame);
  window.addEventListener("hashchange", resizeFrame);
  requestAnimationFrame(resizeFrame);
})();
</script>
"""
    index = index.replace("</body>", frame_resize + "\n</body>")
    return index


def show_project_ui() -> None:
    page = ui_html()
    if not page:
        st.warning("The UI folder src/ui was not found.")
        return
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"],
        section.main > div.block-container {
            width: 100%;
            max-width: none;
            padding: 0 !important;
        }
        [data-testid="stIFrame"] {
            width: 100%;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st_html(page, height=1500, scrolling=True)


def run_app() -> None:
    st.sidebar.title("MatRisk AI")
    page = st.sidebar.radio(
        "Navigate",
        ["Project UI", "Overview", "Data explorer", "Model evaluation", "Material prediction"],
    )
    if page == "Project UI":
        show_project_ui()
    elif page == "Overview":
        show_overview()
    elif page == "Data explorer":
        show_data_explorer()
    elif page == "Model evaluation":
        show_evaluation()
    else:
        show_prediction()


if __name__ == "__main__":
    run_app()
