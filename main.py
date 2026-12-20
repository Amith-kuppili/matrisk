from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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


st.sidebar.title("MatRisk AI")
page = st.sidebar.radio("Navigate", ["Overview", "Data explorer", "Model evaluation"])
if page == "Overview":
    show_overview()
elif page == "Data explorer":
    show_data_explorer()
else:
    show_evaluation()
