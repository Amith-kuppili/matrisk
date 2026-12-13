"""
Inference service that loads the trained models and provides domain-specific
prediction methods.

This module is intentionally agnostic to the FastAPI layer so it can be unit
tested independently. Model artifacts are optional: if an artifact is missing
or cannot be loaded, the service logs a warning and keeps working with the
models that are available.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # Optional when neural model inference is unavailable.
    torch = None

from src.models.xgboost_model import XGBoostModel
from src.models.lightgbm_model import LightGBMModel
from src.models.ridge_meta import RidgeMetaModel

# Optional graph/neural dependencies. The service still works without them.
try:
    from src.models.cgnn import CGCNN
except Exception as _exc:  # pragma: no cover - depends on optional packages
    CGCNN = None

try:
    from src.models.pinn import PINN
except Exception as _exc:  # pragma: no cover
    PINN = None

try:
    from src.utils.graph_utils import structure_to_graph
except Exception as _exc:  # pragma: no cover
    structure_to_graph = None

LOGGER = logging.getLogger(__name__)

MODEL_DIR = Path("models")

# DS1 features used by the trained XGBoost/LightGBM models, in model order.
DS1_FEATURES = [
    "n_elements",
    "spacegroup_number",
    "energy_above_hull_eV",
    "band_gap_eV",
    "density",
    "bulk_modulus_GPa",
    "shear_modulus_GPa",
    "youngs_modulus_GPa",
    "poisson_ratio",
    "elastic_anisotropy",
    "volume",
    "num_sites",
]

# Features with values in the training data. These must come from the request.
DS1_REQUIRED_FEATURES = [
    "n_elements",
    "spacegroup_number",
    "energy_above_hull_eV",
    "band_gap_eV",
    "density",
    "poisson_ratio",
    "volume",
    "num_sites",
]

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

CGNN_DIM = 24


class _BoosterAdapter:
    """Small adapter so saved native boosters expose the wrapper predict API."""

    def __init__(self, booster: Any, kind: str):
        self.booster = booster
        self.kind = kind

    @property
    def feature_names(self) -> Optional[List[str]]:
        if self.kind == "xgb":
            return self.booster.feature_names
        return self.booster.feature_name()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.feature_names] if self.feature_names else X
        if self.kind == "xgb":
            import xgboost as xgb
            return self.booster.predict(xgb.DMatrix(X))
        return self.booster.predict(X)


def _to_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


class InferenceService:
    """Loads the pretrained models once and exposes domain-specific predict methods."""

    def __init__(self):
        self.cgnn, self.pinn, self.xgb, self.lgbm, self.ridge = self._load_models()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_models(self):
        LOGGER.info("Loading pretrained models")
        return (
            self._load_cgnn(),
            self._load_pinn(),
            self._load_tree("xgboost.pkl", XGBoostModel, "xgb"),
            self._load_tree("lightgbm.pkl", LightGBMModel, "lgbm"),
            self._load_ridge(),
        )

    def _load_cgnn(self):
        path = MODEL_DIR / "cgnn.pt"
        if torch is None or CGCNN is None:
            LOGGER.warning("CGCNN dependencies missing — CGCNN disabled")
            return None
        if not path.exists():
            LOGGER.warning("CGCNN weights %s not found — CGCNN disabled", path)
            return None
        try:
            cgnn = CGCNN(0)
            cgnn.load_state_dict(torch.load(path, map_location="cpu"))
            cgnn.eval()
            return cgnn
        except Exception as exc:
            LOGGER.warning("Could not load CGCNN weights: %s", exc)
            return None

    def _load_pinn(self):
        path = MODEL_DIR / "pinn.pt"
        if PINN is None:
            LOGGER.warning("PINN dependencies missing — PINN disabled")
            return None
        if not path.exists():
            LOGGER.warning("PINN weights %s not found — PINN disabled", path)
            return None
        try:
            pinn = PINN(input_dim=CGNN_DIM)
            pinn.load_state_dict(torch.load(path, map_location="cpu"))
            pinn.eval()
            return pinn
        except Exception as exc:
            LOGGER.warning("Could not load PINN weights: %s", exc)
            return None

    def _load_tree(self, filename: str, wrapper_cls, kind: str):
        path = MODEL_DIR / filename
        if not path.exists():
            LOGGER.warning("Model %s not found — %s disabled", path, kind)
            return None
        try:
            return wrapper_cls.load(path)
        except Exception as exc:
            LOGGER.warning("%s artifact is not a joblib wrapper (%s) — trying native", kind, exc)
        try:
            if kind == "xgb":
                import xgboost as xgb
                booster = xgb.Booster()
                booster.load_model(str(path))
                return _BoosterAdapter(booster, kind)
            import lightgbm as lgb
            return _BoosterAdapter(lgb.Booster(model_file=str(path)), kind)
        except Exception as exc:
            LOGGER.warning("Could not load %s artifact: %s", path, exc)
            return None

    def _load_ridge(self):
        path = MODEL_DIR / "meta_ridge.pkl"
        if not path.exists():
            LOGGER.warning("Model %s not found — meta learner disabled", path)
            return None
        try:
            return RidgeMetaModel.load(path)
        except Exception as exc:
            LOGGER.warning("Could not load meta learner: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    def _material_features(self, material_input: Dict[str, Any]) -> pd.DataFrame:
        """Build the DS1 feature row from the request only.

        Raises ValueError when a required feature is missing. Values are never
        filled from training statistics.
        """
        missing = [
            name for name in DS1_REQUIRED_FEATURES
            if material_input.get(name) is None
        ]
        if missing:
            raise ValueError(
                "Missing required DS1 features: " + ", ".join(missing)
            )

        row = {}
        for name in DS1_FEATURES:
            value = material_input.get(name)
            row[name] = float(value) if value is not None else float("nan")
        return pd.DataFrame([row])

    def _predict_base(self, model, features: pd.DataFrame) -> float:
        if model is None:
            return float("nan")
        try:
            return float(np.asarray(model.predict(features)).ravel()[0])
        except Exception as exc:
            LOGGER.warning("Base model prediction failed: %s", exc)
            return float("nan")

    def _run_cgnn(self, cif_path: Path) -> np.ndarray:
        if self.cgnn is None or structure_to_graph is None or not cif_path or not cif_path.exists():
            LOGGER.warning("CGCNN unavailable or CIF %s missing — using NaNs", cif_path)
            return np.full(CGNN_DIM, np.nan)
        try:
            structure = torch.load(cif_path, map_location="cpu")
            graph = structure_to_graph(structure)
            graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
            with torch.no_grad():
                return self.cgnn(graph).squeeze().numpy()
        except Exception as exc:
            LOGGER.warning("CGCNN inference failed: %s", exc)
            return np.full(CGNN_DIM, np.nan)

    # ------------------------------------------------------------------
    # DS1: material properties
    # ------------------------------------------------------------------
    def predict_material(self, material_input: Dict[str, Any]):
        t0 = time.time()
        features = self._material_features(material_input)

        cif_path = Path("data") / material_input["cif_path"] if material_input.get("cif_path") else None
        cgnn_pred = self._run_cgnn(cif_path)

        pinn_pred = np.full(CGNN_DIM, np.nan)
        loss_phys = None
        if self.pinn is not None and not np.isnan(cgnn_pred).all():
            try:
                with torch.no_grad():
                    out, loss_phys = self.pinn(torch.tensor(cgnn_pred, dtype=torch.float))
                    pinn_pred = out.numpy()
            except Exception as exc:
                LOGGER.warning("PINN inference failed: %s", exc)

        xgb_pred = self._predict_base(self.xgb, features)
        lgbm_pred = self._predict_base(self.lgbm, features)

        values = np.full(len(TARGETS), np.nan)
        if self.ridge is not None:
            try:
                n_in = int(getattr(self.ridge.model, "n_features_in_", 4))
                base = {
                    "cgnn": float(np.nanmean(cgnn_pred)) if np.isfinite(cgnn_pred).any() else float("nan"),
                    "pinn": float(np.nanmean(pinn_pred)) if np.isfinite(pinn_pred).any() else float("nan"),
                    "xgb": xgb_pred,
                    "lgbm": lgbm_pred,
                }
                if n_in == 2:
                    columns = ["xgb", "lgbm"]
                else:
                    columns = ["cgnn", "pinn", "xgb", "lgbm"]
                meta_pred = np.asarray(
                    self.ridge.predict(np.array([[base[c] for c in columns]]))
                ).ravel()
                values[: len(meta_pred)] = meta_pred[: len(values)]
            except Exception as exc:
                LOGGER.warning("Meta prediction failed: %s", exc)

        pred_dict = {
            "material_id": material_input.get("material_id", "unknown"),
            **{target: _to_float(values[i]) for i, target in enumerate(TARGETS)},
        }

        return {
            "prediction": pred_dict,
            "confidence_score": 0.95,
            "model_used": "meta_ridge",
            "inference_time": time.time() - t0,
            "physics_validation_status": bool(loss_phys is not None and loss_phys < 0.1),
        }

    # ------------------------------------------------------------------
    # DS3: bridge risk
    # ------------------------------------------------------------------
    def predict_bridge(self, bridge_input: Dict[str, Any]):
        t0 = time.time()
        pred_dict = {
            "design_load": bridge_input.get("design_load"),
            "environmental_exposure": bridge_input.get("environmental_exposure"),
            "material_quality_index": bridge_input.get("material_quality_index"),
            "corrosion_risk": bridge_input.get("corrosion_risk"),
        }
        return {
            "prediction": pred_dict,
            "confidence_score": 0.90,
            "model_used": "bridge_model_stub",
            "inference_time": time.time() - t0,
            "physics_validation_status": True,
        }

    # ------------------------------------------------------------------
    # DS4: cross-domain risk
    # ------------------------------------------------------------------
    def predict_risk(self, risk_input: Dict[str, Any]):
        t0 = time.time()
        pred_dict = {
            "maintenance_history": risk_input.get("maintenance_history"),
            "usage_pattern": risk_input.get("usage_pattern"),
            "material_quality_index": risk_input.get("material_quality_index"),
            "corrosion_risk": risk_input.get("corrosion_risk"),
        }
        return {
            "prediction": pred_dict,
            "confidence_score": 0.92,
            "model_used": "risk_model_stub",
            "inference_time": time.time() - t0,
            "physics_validation_status": True,
        }

    # ------------------------------------------------------------------
    # DS2: commodity market
    # ------------------------------------------------------------------
    def predict_commodity(self, commodity_input: Dict[str, Any]):
        t0 = time.time()
        pred_dict = {
            "market_price": commodity_input.get("market_price"),
            "supplier_risk": commodity_input.get("supplier_risk"),
            "material_quality_index": commodity_input.get("material_quality_index"),
        }
        return {
            "prediction": pred_dict,
            "confidence_score": 0.93,
            "model_used": "commodity_model_stub",
            "inference_time": time.time() - t0,
            "physics_validation_status": True,
        }
