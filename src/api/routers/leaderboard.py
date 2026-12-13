from fastapi import APIRouter, Depends
from src.api.utils.jwt import JWTBearer

router = APIRouter()

# Dummy leaderboard endpoint
@router.get("/", dependencies=[Depends(JWTBearer())])
async def get_leaderboard():
    return {"status": "leaderboard endpoint not yet implemented"}

@router.get("/top", dependencies=[Depends(JWTBearer())])
async def get_top_leaderboard():
    return {"status": "top leaderboard endpoint not yet implemented"}