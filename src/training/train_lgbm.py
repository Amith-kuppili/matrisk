# src/training/train_lgbm.py
"""
Training script for LightGBM regressor baseline.

Uses 5-fold K-fold out-of-fold predictions over the full training set, so the
OOF CSV covers every row and can be stacked by the meta-learner.
"""

import json
import logging
import os

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold

CONFIG = {
    "random_state": 42,
    "n_splits": 5,
    "n_estimators": 2000,
    "num_leaves": 63,
    "max_depth": 8,
    "learning_rate": 0.03,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.75,
    "bagging_freq": 5,
    "objective": "regression",
    "eval_metric": "rmse",
    "patience": 50,
    "save_path": "models/lightgbm.pkl",
    "feature_file": "data/DS1_material_features.csv",
    "mlflow_experiment": "Material_Intelligence_LightGBM",
}


def main():
    df = pd.read_csv(CONFIG["feature_file"])
    target_col = "formation_energy"
    X = df.drop(columns=[target_col, "material_id"])
    y = df[target_col]

    param_keys = (
        "num_leaves", "max_depth", "learning_rate", "feature_fraction",
        "bagging_fraction", "bagging_freq", "objective", "eval_metric",
    )
    params = {k: CONFIG[k] for k in param_keys}
    params["num_threads"] = 1
    params["verbose"] = -1

    # K-Fold out-of-fold predictions over the full dataset
    kf = KFold(n_splits=CONFIG["n_splits"], shuffle=True,
               random_state=CONFIG["random_state"])
    oof = np.empty(len(df))
    best_iterations = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        dtrain = lgb.Dataset(X.iloc[train_idx], label=y.iloc[train_idx])
        dval = lgb.Dataset(X.iloc[val_idx], label=y.iloc[val_idx], reference=dtrain)
        bst = lgb.train(
            params,
            dtrain,
            num_boost_round=CONFIG["n_estimators"],
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(CONFIG["patience"], verbose=False)],
        )
        oof[val_idx] = bst.predict(X.iloc[val_idx], num_iteration=bst.best_iteration)
        best_iterations.append(int(bst.best_iteration))
        logging.info("Fold %d/%d best_iteration=%d", fold, CONFIG["n_splits"], bst.best_iteration)

    # Persist model fitted on the full dataset
    full_rounds = max(1, int(np.mean(best_iterations)))
    bst = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=full_rounds)
    bst.save_model(CONFIG["save_path"])

    # Persist OOF predictions for every row
    oof_df = pd.DataFrame({
        "material_id": df["material_id"].values,
        "target": y.values,
        "pred": oof,
    })
    oof_df.to_csv("models/lightgbm_oof.csv", index=False)

    # Evaluation metrics on out-of-fold predictions
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
    metrics = {
        "model": "lightgbm",
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "rmse": float(root_mean_squared_error(y, oof)),
        "mae": float(mean_absolute_error(y, oof)),
        "r2": float(r2_score(y, oof)),
    }
    with open("models/lightgbm_metrics.json", "w") as fp:
        json.dump(metrics, fp, indent=2)
    print(f"[lightgbm] n={metrics['n_rows']} features={metrics['n_features']} "
          f"RMSE={metrics['rmse']:.4f} MAE={metrics['mae']:.4f} R2={metrics['r2']:.4f}")

    # Logging to mlflow if available
    try:
        import mlflow
        mlflow.set_experiment(CONFIG["mlflow_experiment"])
        with mlflow.start_run():
            mlflow.log_params(params)
            mlflow.log_metric("mean_best_iteration", float(np.mean(best_iterations)))
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(CONFIG["save_path"])
    except Exception as exc:
        logging.warning("MLflow logging failed: %s", exc)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
    main()
