"""
Level‑3 feature engineering helpers
===================================

This module provides **stubs** for the advanced features requested in the
original specification.  The functions are intentionally lightweight so
that the main pipeline (`feature_engineering.py`) can run without having a
pre‑trained model or an external data source.  When a user provides a
model or data file the function will load it and apply the prediction.

The design pattern follows the principle of *dependency inversion* –
the caller can decide at runtime whether to supply a model/path,
.  If a model or reference is missing the functions will **return NaN**
values for the new column while logging a warning.

Only the columns required by the downstream MLFLOW/DVC reporting are
returned.  Users may extend or replace any of these helpers with more
accurate physics‑based or data‑driven formulas as the project evolves.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# Optional imports for model loading – imported lazily in helper functions.
try:
    from joblib import load as joblib_load
except Exception:  # pragma: no cover
    joblib_load = None

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Generic helper
# ---------------------------------------------------------------------------

def _safe_maybe_load(path: Optional[str]):
    """Load a model if *path* is provided and the loader exists.

    Returns ``None`` if the loader is unavailable or the path is not a string.
    """
    if not path or not isinstance(path, str):
        return None
    try:
        return joblib_load(path)
    except Exception as exc:  # pragma: no cover – defensive
        logger.warning("Failed to load model from %s: %s", path, exc)
        return None

# ---------------------------------------------------------------------------
# Supply Disruption Probability
# ---------------------------------------------------------------------------

def get_supply_disruption_probability(
    df: pd.DataFrame,
    model_path: Optional[str] = None,
) -> pd.DataFrame:
    """Return a DataFrame with a new column ``SupplyDisruptionProbability``.

    Parameters
    ----------
    df:
        Input data containing at least the features usable by the model.
    model_path:
        Path to a pickle/.joblib model capable of predicting a probability.

    Returns
    -------
    DataFrame:
        Original data with an extra column.  When *model_path* is ``None`` or
        the model cannot be loaded the column values will be ``np.nan``.
    """
    col = "SupplyDisruptionProbability"
    if model_path:
        model = _safe_maybe_load(model_path)
        if model:
            try:
                probs = model.predict_proba(df.drop(columns=[col], errors="ignore"))[:, 1]
                df[col] = probs
                return df
            except Exception as exc:  # pragma: no cover – defensive
                logger.warning("Model prediction failed: %s", exc)
    df[col] = np.nan
    logger.info("SupplyDisruptionProbability column added with NaN placeholder")
    return df

# ---------------------------------------------------------------------------
# Green Premium
# ---------------------------------------------------------------------------

def calculate_green_premium(df: pd.DataFrame, ref_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Estimate a Green Premium column.

    The simplest implementation uses a *price difference* between a
    virgin and a recycled material.  If *ref_df* is supplied it should
    contain a ``MaterialID``‑mapping from virgin to recycled with
    columns ``PriceVirgin`` and ``PriceRecycled``.  The function
    performs a left‑join and computes ``(PriceRecycled - PriceVirgin) /
    PriceVirgin``.
    """
    col = "GreenPremium"
    if ref_df is not None:
        try:
            merged = df.merge(
                ref_df[["MaterialID", "PriceVirgin", "PriceRecycled"],],
                on="MaterialID",
                how="left",
            )
            merged[col] = (merged["PriceRecycled"] - merged["PriceVirgin"]) / merged["PriceVirgin"]
            df[col] = merged[col]
            return df
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to calculate GreenPremium from reference: %s", exc)
    df[col] = np.nan
    logger.info("GreenPremium column added with NaN placeholder")
    return df

# ---------------------------------------------------------------------------
# Substitution Elasticity
# ---------------------------------------------------------------------------

def compute_substitution_elasticity(df: pd.DataFrame, similarity_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Compute a Substitution Elasticity Score.

    Current placeholder uses a similarity metric of 1 / (1 + |value|) where
    ``value`` is a structural similarity score supplied in *similarity_df*
    under column ``SimilarityScore``.
    """
    col = "SubstitutionElasticityScore"
    if similarity_df is not None:
        try:
            merged = df.merge(similarity_df[["MaterialID", "SimilarityScore"]], on="MaterialID", how="left")
            merged[col] = 1 / (1 + merged["SimilarityScore"])  # naive normalization
            df[col] = merged[col]
            return df
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to compute SubstitutionElasticityScore: %s", exc)
    df[col] = np.nan
    logger.info("SubstitutionElasticityScore column added with NaN placeholder")
    return df

# ---------------------------------------------------------------------------
# Predictive Models
# ---------------------------------------------------------------------------

def predict_tensile_strength(df: pd.DataFrame, model_path: Optional[str] = None) -> pd.DataFrame:
    """Predict ``TensileStrength`` if a model is supplied.

    The model is expected to accept the same feature set as the
    prediction function.  Missing predictions are set to ``NaN``.
    """
    col = "PredictedTensileStrength"
    if model_path:
        model = _safe_maybe_load(model_path)
        if model:
            try:
                preds = model.predict(df.drop(columns=[col], errors="ignore"))
                df[col] = preds
                return df
            except Exception as exc:  # pragma: no cover
                logger.warning("Tensile strength prediction failed: %s", exc)
    df[col] = np.nan
    logger.info("PredictedTensileStrength column added with NaN placeholder")
    return df


def predict_defect_density(df: pd.DataFrame, model_path: Optional[str] = None) -> pd.DataFrame:
    """Predict ``DefectDensity`` with an optional model.
    """
    col = "PredictedDefectDensity"
    if model_path:
        model = _safe_maybe_load(model_path)
        if model:
            try:
                preds = model.predict(df.drop(columns=[col], errors="ignore"))
                df[col] = preds
                return df
            except Exception as exc:  # pragma: no cover
                logger.warning("Defect density prediction failed: %s", exc)
    df[col] = np.nan
    logger.info("PredictedDefectDensity column added with NaN placeholder")
    return df

# End of level3_features.py
