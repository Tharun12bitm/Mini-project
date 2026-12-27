from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from photo_studio import router as studio_router
from pricing_engine import router as pricing_router
from voice_catalog import router as catalog_router

app = FastAPI(
    title="Artisan AI Microservice",
    description="Python 3.11 FastAPI service for studio photo processing, voice cataloging, and fair-wage pricing.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(studio_router)
app.include_router(catalog_router)
app.include_router(pricing_router)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "artisan-ai-microservice"}
    