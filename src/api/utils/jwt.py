"""Utility for JWT authentication.

This module provides a FastAPI dependency that verifies incoming Bearer
tokens.  For the purposes of this demo the token is simply the username
stored in the :data:`USERS` dictionary of the auth router.  In a real
deployment the token would be a signed JWT and verification would involve
public keys or a symmetric secret.
"""

from typing import Dict

from fastapi import HTTPException, Security, status
from fastapi.security import OAuth2PasswordBearer

# Expose the same places in the auth router for consistency.
# Importing here is safe as auth imports OAuth2PasswordBearer.
from src.api.routers.auth import USERS, oauth2_scheme


class JWTBearer(OAuth2PasswordBearer):
    """OAuth2PasswordBearer that validates tokens against the demo user store."""

    def __init__(self, auto_error: bool = True):
        super().__init__(tokenUrl="/auth/token", auto_error=auto_error)

    async def __call__(self, token: str = Security(oauth2_scheme)) -> str:
        if token not in USERS:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return token
