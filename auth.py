from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from config import settings

# Request ke Authorization header se Bearer token nikalne ke liye security scheme
security = HTTPBearer()


async def verify_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    # Header se actual token string nikaali (e.g., "Bearer <token>" mein se <token>)
    token = credentials.credentials

    # Token ko .env / settings wali api_key se match kar rahe hain
    if token != settings.api_key:
        # Match na kare ya missing ho toh 401 Unauthorized error throw karo
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Sab sahi hai toh token return kar do
    return token