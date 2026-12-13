"""Inference pipeline for the Material Intelligence Engine.

This script demonstrates how the trained base models and the stacking meta‑learner can be
used together to generate a table of material property predictions.

Expected directory layout
------------------------
* ``data/DS1_material_features.csv`` – tabular input features with columns
  * ``material_id`` – unique material identifier.
  * ``cif_path`` – optional relative path to the CIF file for CGCNN.
* All model artifacts in ``models/`` (``cgnn.pt``, ``pinn.pt``, ``xgboost.pkl``, ``lightgbm.pkl``, ``ridge_meta.pkl``).

Output
------
The predictions are written to ``data/model_outputs/material_predictions.csv``.
Each row contains ``material_id`` and a prediction column for every target defined in the task.

The script can be executed directly or imported as a module.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.models.cgnn import CGCNN
from src.models.pinn import PINN
from src.models.xgboost_model import XGBoostModel
from src.models.lightgbm_model import LightGBMModel
from src.models.ridge_meta import RidgeMetaModel
from src.utils.graph_utils import structure_to_graph

# Config paths
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = DATA_DIR / "model_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Enable logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# List of target columns as per specification
TARGETS = [
    "formation_energy",
    "band_gap",
    "bulk_modulus",
    "shear_modulus",
    "young_modulus",
    "density",
    "poisson_ratio",
    "thermal_conductivity",
    "magnetic_moment",
    "elastic_anisotropy",
    "hardness",
    "yield_strength",
    "stability_score",
    "corrosion_susceptibility",
]

# Helper to load models

def load_models():
    logger.info("Loading pretrained models")
    cgnn = CGCNN(0)  # dummy dim; will be re‑initialised after loading state_list
    cgnn.load_state_dict(torch.load(MODEL_DIR / "cgnn.pt"))
    cgnn.eval()

    pinn = PINN(input_dim=len(TARGETS))
    pinn.load_state_dict(torch.load(MODEL_DIR / "pinn.pt"))
    pinn.eval()

    xgb = XGBoostModel.load(MODEL_DIR / "xgboost.pkl")
    lgbm = LightGBMModel.load(MODEL_DIR / "lightgbm.pkl")
    ridge = RidgeMetaModel.load(MODEL_DIR / "meta_ridge.pkl")

    return cgnn, pinn, xgb, lgbm, ridge

# Main inference function

def predict():
    df = pd.read_csv(DATA_DIR / "DS1_material_features.csv")
    if "material_id" not in df.columns:
        raise ValueError("Input CSV must contain 'material_id' column")

    # Prepare tabular features for tree‑based models
    tab_features = df.drop(columns=["material_id"], errors="ignore")
    # Ensure only numeric columns
    tab_features = tab_features.select_dtypes(include=[np.number])

    cgnn, pinn, xgb, lgbm, ridge = load_models()

    preds: list[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        mat_id = row["material_id"]
        # 1. CGCNN prediction
        cif_path = Path(row.get("cif_path", "")) if "cif_path" in row else None
        if pd.isna(cif_path) or not Path(DATA_DIR / cif_path).exists():
            logger.warning("Missing CIF for %s; skipping CGCNN", mat_id)
            cgnn_pred = np.full(len(TARGETS), np.nan)
        else:
            structure = torch.load(DATA_DIR / cif_path)  # placeholder: replace with pymatgen
            # For simplicity, assume structure object is here
            data_graph = structure_to_graph(structure)
            data_graph.batch = torch.zeros(data_graph.num_nodes, dtype=torch.long)
            with torch.no_grad():
                out = cgnn(data_graph)
                cgnn_pred = out.squeeze().numpy()
        # 2. PINN correction
        if np.isnan(cgnn_pred).all():
            pinn_pred = np.full(len(TARGETS), np.nan)
            loss_phys = None
        else:
            with torch.no_grad():
                p, loss_phys = pinn(torch.tensor(cgnn_pred, dtype=torch.float))
                pinn_pred = p.numpy()
        # 3-4. Tree models
        tab_row = tab_features.iloc[idx:idx+1]
        xgb_pred = xgb.predict(tab_row)
        lgbm_pred = lgbm.predict(tab_row)
        # 5. Meta learner
        meta_input = pd.DataFrame({
            "cgnn": cgnn_pred,
            "pinn": pinn_pred,
            "xgb": xgb_pred,
            "lgbm": lgbm_pred,
        })
        meta_pred = ridge.predict(meta_input)

        pred_dict = {
            "material_id": mat_id,
        }
        for col, val in zip(TARGETS, meta_pred):
            pred_dict[col] = float(val)
        preds.append(pred_dict)

    out_df = pd.DataFrame(preds)
    out_path = OUTPUT_DIR / "material_predictions.csv"
    out_df.to_csv(out_path, index=False)
    logger.info("Predictions written to %s", out_path)

if __name__ == "__main__":
    predict()
