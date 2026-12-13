"""LightGBM model wrapper for material property prediction.

This module defines a simple class `LightGBMModel` that encapsulates a LightGBM
Regressor with configurable hyper‑parameters.  The class provides
`fit` and `predict` methods and exposes a `save`/`load` API using
`joblib` so it can be consumed by the training scripts.

The following default hyper‑parameters are used as a starting point and
match the specification in the task description:

```
num_leaves = 63
max_depth = 8
learning_rate = 0.03
feature_fraction = 0.75
bagging_fraction = 0.75
bagging_freq = 5
```
"""

import joblib
from typing import Any, Dict

import pandas as pd
from lightgbm import LGBMRegressor


class LightGBMModel:
    """Wrap an LGBMRegressor for easy persistence.

    Parameters
    ----------
    params : Dict[str, Any], optional
        Hyper‑parameters for LGBMRegressor.  If ``None`` default values are
        used as defined in the class docstring.
    """

    def __init__(self, params: Dict[str, Any] | None = None):
        default_params = {
            "n_estimators": 1000,
            "num_leaves": 63,
            "max_depth": 8,
            "learning_rate": 0.03,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.75,
            "bagging_freq": 5,
            "random_state": 42,
            "verbosity": -1,
        }
        if params is not None:
            default_params.update(params)
        self.model = LGBMRegressor(**default_params)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit the LightGBM model."""
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X)

    def save(self, path: str):
        """Persist the underlying estimator with joblib."""
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str) -> "LightGBMModel":
        """Load a persisted LightGBMModel wrapper."""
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
    eg = LightGBMModel()
    eg.fit(df, target)
    predictions = eg.predict(df)
    print("Sample predictions:", predictions[:5])
    # Save to disk
    eg.save("lgbm_demo.pkl")
    # Load back
    loaded = LightGBMModel.load("lgbm_demo.pkl")
    print("Loaded predictions match:", all(abs(loaded.predict(df) - predictions) < 1e-6))
