# src/training/train_meta.py
"""
Training script for Ridge‑Regression stacking meta‑learner with Optuna hyperparameter optimization.
Optimizes alpha and solver parameters for maximum prediction accuracy.
"""

import logging, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)

CONFIG = {
    "n_splits": 5,
    "random_state": 42,
    "save_path": "models/meta_ridge.pkl",
    "oof_save_path": "models/meta_oof.csv",
    "optuna_db": "sqlite:///models/meta_optuna.db",
    "optuna_n_trials": 50,
    "optuna_timeout": 3600,  # 1 hour
    "mlflow_experiment": "Material_Intelligence_Meta",
}

# ---------------------------------------------------------------------------
# Helper: load OOF predictions from the four base models
# ---------------------------------------------------------------------------

def load_oof(pred_path: str) -> pd.DataFrame:
    """Return DataFrame with columns: material_id, target, pred"""
    return pd.read_csv(pred_path)

# ---------------------------------------------------------------------------
# Objective function for Optuna
# ---------------------------------------------------------------------------

def objective(trial: optuna.Trial, X_oof: np.ndarray, y: np.ndarray) -> float:
    """
    Objective function for Optuna to optimize Ridge Regression hyperparameters.
    Minimizes RMSE using K-Fold cross-validation.
    """
    # Suggest hyperparameters
    alpha = trial.suggest_float("alpha", 1e-5, 1e3, log=True)
    # solver choice
    solver = trial.suggest_categorical("solver", ["auto", "svd", "cholesky", "lsqr", "lbfgs"])
    
    kf = KFold(n_splits=CONFIG["n_splits"], shuffle=True, random_state=CONFIG["random_state"])
    scores = []
    
    for train_idx, val_idx in kf.split(X_oof):
        try:
            ridge = Ridge(alpha=alpha, solver=solver, max_iter=5000)
            ridge.fit(X_oof[train_idx], y[train_idx])
            y_pred = ridge.predict(X_oof[val_idx])
            rmse = root_mean_squared_error(y[val_idx], y_pred)
            scores.append(rmse)
            
            # Prune if RMSE is too high
            trial.report(rmse, len(scores) - 1)
            if trial.should_prune():
                raise optuna.TrialPruned()
        except Exception as e:
            logging.warning(f"Trial failed: {e}")
            return float('inf')
    
    return np.mean(scores)

# ---------------------------------------------------------------------------
# Main training with Optuna optimization
# ---------------------------------------------------------------------------

def main():
    # List of OOF CSVs expected to be in models/; keep only the ones that exist
    candidate_paths = [
        "models/cgnn_oof.csv",
        "models/pinn_oof.csv",
        "models/xgboost_oof.csv",
        "models/lightgbm_oof.csv",
    ]
    paths = [p for p in candidate_paths if os.path.exists(p)]
    if len(paths) < 2:
        logging.warning("Fewer than 2 base OOF files available — skipping meta training. Found: %s", paths)
        return
    
    logging.info(f"Loading OOF predictions from: {paths}")
    
    # Load and align on material_id so rows line up regardless of file order/length
    frames = []
    for p in paths:
        df = load_oof(p)
        if not {"material_id", "pred", "target"}.issubset(df.columns):
            raise ValueError(f"{p} is missing material_id/pred/target columns")
        name = os.path.splitext(os.path.basename(p))[0]
        frames.append(df[df["pred"].notna()][["material_id", "pred", "target"]].rename(columns={"pred": name}))
    
    merged = frames[0]
    for fr in frames[1:]:
        merged = merged.merge(fr.drop(columns=["target"]), on="material_id", how="inner")
    merged = merged.dropna().reset_index(drop=True)
    
    if len(merged) < 2:
        logging.warning("Not enough aligned rows for meta-training — check the base OOF files")
        return
    
    logging.info(f"Meta-learner training set size: {len(merged)}")
    
    model_cols = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    X_oof = merged[model_cols].values
    y = merged["target"].values
    mat_ids = merged["material_id"].values
    
    # ---------------------------------------------------------------------------
    # Optuna Study for hyperparameter optimization
    # ---------------------------------------------------------------------------
    logging.info("Starting Optuna hyperparameter optimization...")
    
    sampler = TPESampler(seed=CONFIG["random_state"])
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        study_name="Meta_Ridge_Optimization",
        storage=CONFIG["optuna_db"],
        load_if_exists=True,
    )
    
    study.optimize(
        lambda trial: objective(trial, X_oof, y),
        n_trials=CONFIG["optuna_n_trials"],
        timeout=CONFIG["optuna_timeout"],
        show_progress_bar=True,
    )
    
    # Get best trial
    best_trial = study.best_trial
    best_params = best_trial.params
    logging.info(f"Best trial CV RMSE: {best_trial.value:.4f}")
    logging.info(f"Best hyperparameters: {best_params}")
    
    # ---------------------------------------------------------------------------
    # Train final model with best hyperparameters
    # ---------------------------------------------------------------------------
    ridge_final = Ridge(
        alpha=best_params["alpha"],
        solver=best_params["solver"],
        max_iter=5000
    )
    
    kf = KFold(n_splits=CONFIG["n_splits"], shuffle=True, random_state=CONFIG["random_state"])
    out_of_fold = np.empty(len(y))
    
    for train_idx, val_idx in kf.split(X_oof):
        ridge_final.fit(X_oof[train_idx], y[train_idx])
        out_of_fold[val_idx] = ridge_final.predict(X_oof[val_idx])
    
    # Calculate final metrics
    rmse = root_mean_squared_error(y, out_of_fold)
    mae = mean_absolute_error(y, out_of_fold)
    r2 = r2_score(y, out_of_fold)
    
    logging.info(f"Meta‑ridge OOF RMSE: {rmse:.4f}")
    logging.info(f"Meta‑ridge OOF MAE: {mae:.4f}")
    logging.info(f"Meta‑ridge OOF R²: {r2:.4f}")
    
    # Fit on full data for final model
    ridge_final.fit(X_oof, y)
    
    # Persist model
    import pickle
    with open(CONFIG["save_path"], "wb") as f:
        pickle.dump(ridge_final, f)
    logging.info(f"Saved meta model to {CONFIG['save_path']}")
    
    # Persist OOF for later usage
    oof_df = pd.DataFrame({
        "material_id": mat_ids,
        "target": y,
        "pred": out_of_fold,
    })
    oof_df.to_csv(CONFIG["oof_save_path"], index=False)
    logging.info(f"Saved meta OOF predictions to {CONFIG['oof_save_path']}")
    
    # Save optimization summary
    optuna_summary = {
        "best_rmse": float(best_trial.value),
        "best_params": best_params,
        "final_rmse": float(rmse),
        "final_mae": float(mae),
        "final_r2": float(r2),
        "n_trials": len(study.trials),
        "model_columns": model_cols,
    }
    
    with open("models/meta_optuna_summary.json", "w") as f:
        json.dump(optuna_summary, f, indent=2)
    logging.info("Saved Optuna optimization summary")
    
    # MLflow logging
    try:
        import mlflow
        mlflow.set_experiment(CONFIG["mlflow_experiment"])
        with mlflow.start_run():
            mlflow.log_params(best_params)
            mlflow.log_metric("best_trial_cv_rmse", best_trial.value)
            mlflow.log_metric("final_oof_rmse", rmse)
            mlflow.log_metric("final_oof_mae", mae)
            mlflow.log_metric("final_oof_r2", r2)
            mlflow.log_metric("n_trials", len(study.trials))
            mlflow.log_artifact(CONFIG["save_path"])
            mlflow.log_artifact("models/meta_optuna_summary.json")
        logging.info("MLflow logging completed")
    except Exception as e:
        logging.warning(f"MLflow logging failed: {e}")
    
    return study, best_params, rmse


if __name__ == "__main__":
    main()
