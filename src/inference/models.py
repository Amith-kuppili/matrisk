from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

# Request models for each domain
class MaterialRequest(BaseModel):
    """Input features for material property prediction (DS1 fields)."""
    material_id: Optional[str] = None

    # Required DS1 features (present in the training data)
    n_elements: int = Field(..., ge=0, description="Number of distinct elements")
    spacegroup_number: int = Field(..., description="Space group number")
    energy_above_hull_eV: float
    band_gap_eV: float
    density: float
    poisson_ratio: float
    volume: float
    num_sites: float

    # Optional DS1 features (missing in the training data; the model handles
    # them as NaN, so they are not required here)
    bulk_modulus_GPa: Optional[float] = None
    shear_modulus_GPa: Optional[float] = None
    youngs_modulus_GPa: Optional[float] = None
    elastic_anisotropy: Optional[float] = None

    cif_path: Optional[str] = Field(None, description="Path to CIF file relative to data dir")

class BridgeRequest(BaseModel):
    """Input features for bridge risk prediction"""
    design_load: float
    environmental_exposure: str
    material_quality_index: float
    corrosion_risk: float

class RiskRequest(BaseModel):
    """Input features for cross‑domain risk prediction"""
    maintenance_history: str
    usage_pattern: str
    material_quality_index: float
    corrosion_risk: float

class CommodityRequest(BaseModel):
    """Input features for commodity market prediction"""
    market_price: float
    supplier_risk: str
    material_quality_index: float

# Response model used by all endpoints
class PredictionResponse(BaseModel):
    prediction: Dict[str, Any]
    confidence_score: float
    model_used: str
    inference_time: float
    physics_validation_status: bool

# Optional: base response containing common fields
# class BaseResponse(BaseModel):
#     prediction: dict
#     confidence_score: float
#     model_used: str
#     inference_time: float
#     physics_validation_status: bool
