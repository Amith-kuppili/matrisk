from fastapi import APIRouter, Depends
from src.api.utils.jwt import JWTBearer

router = APIRouter()

# Dummy scenarios endpoint
@router.post("/run", dependencies=[Depends(JWTBearer())])
async def run_scenarios():
    return {"status": "scenarios endpoint not yet implemented"}

@router.get("/list", dependencies=[Depends(JWTBearer())])
async def list_scenarios():
    return {"status": "list scenarios endpoint not yet implemented"}
