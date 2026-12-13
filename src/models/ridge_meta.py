"""Ridge Regression meta‑learner for stacking ensemble.

This module defines a simple wrapper around scikit‑learn's Ridge
regressor to learn optimal linear weights over the four base model
predictions (CGCNN, PINN, XGBoost, LightGBM).  The class exposes a
``fit`` / ``predict`` interface and a ``save`` / ``load`` API using
``joblib`` so that the trained meta‑learner can be persisted.

The default Ridge parameters are chosen to provide a flexible
regularisation strength; user‑defined parameters can be passed via the
``params`` argument.
"""

from __future__ import annotations

import joblib
from typing import Any, Dict

import pandas as pd
from sklearn.linear_model import Ridge


class RidgeMetaModel:
    """Wrap an sklearn Ridge regressor as a stacking meta‑learner.

    Parameters
    ----------
    params : Dict[str, Any] | None, optional
        Hyper‑parameters for ``Ridge``. If ``None`` defaults are used.
    """

    def __init__(self, params: Dict[str, Any] | None = None):
        default_params = {
            "alpha": 1.0,
            "fit_intercept": True,
            "solver": "auto",
            "random_state": 42,
        }
        if params is not None:
            default_params.update(params)
        self.model = Ridge(**default_params)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit the Ridge meta‑learner.

        Parameters
        ----------
        X : pd.DataFrame
            Dataframe containing four columns – one prediction from each
            base model – for each material.
        y : pd.Series
            Ground‑truth target property.
        """
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X)

    def save(self, path: str):
        """Persist the underlying estimator with joblib."""
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str) -> "RidgeMetaModel":
        obj = cls()
        obj.model = joblib.load(path)
        return obj

# Demo usage if executed directly
if __name__ == "__main__":
    import os
    from sklearn.datasets import make_regression

    X, y = make_regression(n_samples=200, n_features=4, noise=0.1)
    df = pd.DataFrame(X, columns=["cgnn", "pinn", "xgb", "lgbm"])
    target = pd.Series(y)
    meta = RidgeMetaModel()
    meta.fit(df, target)
    preds = meta.predict(df)
    print("First 5 predictions:", preds[:5])
    meta.save("ridge_meta.pkl")
    loaded = RidgeMetaModel.load("ridge_meta.pkl")
    print("Loaded predictions match:", all(abs(loaded.predict(df) - preds) < 1e-6))
