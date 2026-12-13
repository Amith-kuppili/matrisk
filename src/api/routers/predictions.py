from fastapi import APIRouter, Depends, Body, HTTPException

from src.api.utils.jwt import JWTBearer
from src.inference.inference_service import InferenceService
from src.inference.models import (
    BridgeRequest,
    CommodityRequest,
    MaterialRequest,
    PredictionResponse,
    RiskRequest,
)

router = APIRouter()

# Router for the per-dataset prediction endpoints (/predict/...)
domain_router = APIRouter()

# Initialize the inference service (cached singleton)
service = InferenceService()


@router.post("/", dependencies=[Depends(JWTBearer())])
async def make_predictions(data: dict = Body(...)):
    """Endpoint to perform material prediction.
    The request body must contain the material features expected by the inference service.
    Returns the prediction dictionary, confidence score, model used, inference time and physics validation status.
    """
    try:
        result = service.predict_material(data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return result


@domain_router.post(
    "/material",
    response_model=PredictionResponse,
    dependencies=[Depends(JWTBearer())],
)
async def predict_material(payload: MaterialRequest):
    """Predict DS1 material properties from a composition and optional CIF file."""
    try:
        return service.predict_material(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@domain_router.post(
    "/commodity",
    response_model=PredictionResponse,
    dependencies=[Depends(JWTBearer())],
)
async def predict_commodity(payload: CommodityRequest):
    """Predict DS2 commodity market values."""
    try:
        return service.predict_commodity(payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@domain_router.post(
    "/bridge",
    response_model=PredictionResponse,
    dependencies=[Depends(JWTBearer())],
)
async def predict_bridge(payload: BridgeRequest):
    """Predict DS3 bridge corrosion and design risk."""
    try:
        return service.predict_bridge(payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@domain_router.post(
    "/risk",
    response_model=PredictionResponse,
    dependencies=[Depends(JWTBearer())],
)
async def predict_risk(payload: RiskRequest):
    """Predict DS4 cross-domain risk."""
    try:
        return service.predict_risk(payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
