from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from config import settings
from agents.router import router as agent_router
import uvicorn

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(agent_router)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "env": settings.env}

