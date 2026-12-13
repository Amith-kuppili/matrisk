"""XGBoost model wrapper for material property prediction.

This module defines a simple class `XGBoostModel` that encapsulates an XGBoost
Regressor with configurable hyper‑parameters.  The class provides
`fit` and `predict` methods and exposes a `save`/`load` API using
`joblib` so it can be consumed by the training scripts.

The following default hyper‑parameters are used as a starting point and
match the specification in the task description:

```
n_estimators = 500
max_depth = 6
learning_rate = 0.05
subsample = 0.8
colsample_bytree = 0.8
reg_alpha = 0.1
reg_lambda = 1.0
```
"""

import joblib
from typing import Any, Dict

import pandas as pd
from xgboost import XGBRegressor


class XGBoostModel:
    """Wrap an XGBRegressor for easy persistence.

    Parameters
    ----------
    params : Dict[str, Any], optional
        Hyper‑parameters for XGBRegressor.  If ``None`` default values are
        used as defined in the class docstring.
    """

    def __init__(self, params: Dict[str, Any] | None = None):
        default_params = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "verbosity": 0,
        }
        if params is not None:
            default_params.update(params)
        self.model = XGBRegressor(**default_params)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit the XGBoost model."""
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X)

    def save(self, path: str):
        """Persist the underlying estimator with joblib."""
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str) -> "XGBoostModel":
        """Load a persisted XGBoostModel wrapper."""
        obj = cls()
        obj.model = joblib.load(path)
        return obj

# If run as a script, perform a tiny demo
if __name__ == "__main__":
    import os
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=100, n_features=10, noise=0.1)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    target = pd.Series(y)
    eg = XGBoostModel()
    eg.fit(df, target)
    predictions = eg.predict(df)
    print("Sample predictions:", predictions[:5])
    # Save to disk
    eg.save("xgboost_demo.pkl")
    # Load back
    loaded = XGBoostModel.load("xgboost_demo.pkl")
    print("Loaded predictions match:", all(abs(loaded.predict(df) - predictions) < 1e-6))
