"""
Health Routes
==============
GET /api/v1/health  — Liveness probe
GET /api/v1/ready   — Readiness probe (model loaded?)
GET /api/v1/info    — Version and config info
"""

from __future__ import annotations

import time
from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health", tags=["Health"], summary="Liveness probe")
async def health() -> dict:
    return {"status": "ok"}


@router.get("/ready", tags=["Health"], summary="Readiness probe")
async def ready(request: Request) -> dict:
    model    = getattr(request.app.state, "model", None)
    mode     = getattr(request.app.state, "mode", "static")
    is_ready = mode == "static" or (model is not None and model.is_loaded)
    return {
        "status":       "ready" if is_ready else "not_ready",
        "mode":         mode,
        "model_loaded": model.is_loaded if model else False,
    }


@router.get("/info", tags=["Health"], summary="System information")
async def info(request: Request) -> dict:
    start_time = getattr(request.app.state, "start_time", time.time())
    uptime     = round(time.time() - start_time, 1)
    model      = getattr(request.app.state, "model", None)
    return {
        "service":      "LLM Code Review Assistant",
        "version":      "1.0.0",
        "mode":         getattr(request.app.state, "mode", "static"),
        "model_loaded": model.is_loaded if model else False,
        "uptime_sec":   uptime,
        "endpoints": {
            "analyze_pr": "POST /api/v1/analyze_pr",
            "get_review": "GET  /api/v1/reviews/{review_id}",
            "feedback":   "POST /api/v1/feedback",
            "webhook":    "POST /api/v1/webhook/github",
        },
    }
