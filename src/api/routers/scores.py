from fastapi import APIRouter, Depends
from src.api.utils.jwt import JWTBearer

router = APIRouter()

# Dummy scores endpoint
@router.get("/", dependencies=[Depends(JWTBearer())])
async def get_scores():
    return {"status": "scores endpoint not yet implemented"}

@router.post("/submit", dependencies=[Depends(JWTBearer())])
async def submit_scores():
    return {"status": "submit scores endpoint not yet implemented"}