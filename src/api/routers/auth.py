from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

router = APIRouter()

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")

# Dummy user store
USERS = {"alice": "secret"}

@router.post("/token")
async def token(username: str, password: str):
    if USERS.get(username) != password:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    # For demo, plain token
    return {"access_token": username, "token_type": "bearer"}

@router.get("/me")
async def me(token: str = Depends(oauth2_scheme)):
    return {"user": token}
