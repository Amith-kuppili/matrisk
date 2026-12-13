# src/training/train_xgb.py
"""
Training script for XGBoost regressor baseline.
"""

import logging, json, os
from sklearn.model_selection import train_test_split
import pandas as pd
import xgboost as xgb

CONFIG = {
    "random_state": 42,
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "patience": 20,
    "save_path": "models/xgboost.pkl",
    "feature_file": "data/DS1_material_features.csv",
    "mlflow_experiment": "Material_Intelligence_XGBoost",
}


def main():
    import numpy as np
    from sklearn.model_selection import KFold
    df = pd.read_csv(CONFIG["feature_file"])
    target_col = "formation_energy"
    X = df.drop(columns=[target_col, "material_id"])
    y = df[target_col]
    param_keys = (
        "n_estimators", "max_depth", "learning_rate", "subsample",
        "colsample_bytree", "reg_alpha", "reg_lambda", "objective", "eval_metric",
    )
    params = {k: CONFIG[k] for k in param_keys}
    params["objective"] = "reg:squarederror"
    params["eval_metric"] = "rmse"

    # K-Fold out-of-fold predictions so the meta-learner can be stacked correctly
    kf = KFold(n_splits=5, shuffle=True, random_state=CONFIG["random_state"])
    oof = np.empty(len(df))
    for train_idx, val_idx in kf.split(X):
        dtrain = xgb.DMatrix(X.iloc[train_idx], label=y.iloc[train_idx])
        dval = xgb.DMatrix(X.iloc[val_idx], label=y.iloc[val_idx])
        bst = xgb.train(
            params,
            dtrain,
            num_boost_round=CONFIG["n_estimators"],
            evals=[(dval, "eval")],
            early_stopping_rounds=CONFIG["patience"],
        )
        oof[val_idx] = bst.predict(
            xgb.DMatrix(X.iloc[val_idx]),
            iteration_range=(0, bst.best_iteration + 1),
        )

    # Persist model fitted on the full dataset
    bst = xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=CONFIG["n_estimators"])
    bst.save_model(CONFIG["save_path"])

    # Persist OOF predictions
    oof_df = pd.DataFrame({
        "material_id": df["material_id"].values,
        "target": y.values,
        "pred": oof,
    })
    oof_df.to_csv("models/xgboost_oof.csv", index=False)

    # Evaluation metrics on out-of-fold predictions
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
    metrics = {
        "model": "xgboost",
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "rmse": float(root_mean_squared_error(y, oof)),
        "mae": float(mean_absolute_error(y, oof)),
        "r2": float(r2_score(y, oof)),
    }
    with open("models/xgboost_metrics.json", "w") as fp:
        json.dump(metrics, fp, indent=2)
    print(f"[xgboost] n={metrics['n_rows']} features={metrics['n_features']} "
          f"RMSE={metrics['rmse']:.4f} MAE={metrics['mae']:.4f} R2={metrics['r2']:.4f}")

    # Log to mlflow if available
    try:
        import mlflow
        mlflow.set_experiment(CONFIG["mlflow_experiment"])
        mlflow.start_run()
        mlflow.log_params(params)
        mlflow.log_metric("best_iteration", bst.best_iteration)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(CONFIG["save_path"])
        mlflow.end_run()
    except Exception:
        pass

if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
    main()
