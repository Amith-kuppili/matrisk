from fastapi import APIRouter, Depends
from src.api.utils.jwt import JWTBearer

router = APIRouter()

# Dummy simulation state endpoint
@router.get("/", dependencies=[Depends(JWTBearer())])
async def get_simulation_state():
    return {"status": "simulation state endpoint not yet implemented"}

# Endpoint to trigger simulation run
@router.post("/run", dependencies=[Depends(JWTBearer())])
async def run_simulation():
    return {"status": "simulation run endpoint not yet implemented"}
