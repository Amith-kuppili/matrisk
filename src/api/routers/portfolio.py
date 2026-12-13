from fastapi import APIRouter, Depends
from src.api.utils.jwt import JWTBearer

router = APIRouter()

# Dummy response types

@router.get("/", dependencies=[Depends(JWTBearer())])
async def get_portfolio():
    # TODO: return portfolio snapshot
    return {"status": "portfolio endpoint not yet implemented"}

@router.post("/", dependencies=[Depends(JWTBearer())])
async def apply_actions():
    # TODO: process action payload
    return {"status": "apply actions not yet implemented"}


