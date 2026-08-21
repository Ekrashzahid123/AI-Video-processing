import os
import sys
import time
from datetime import datetime, timezone
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.utils.logger import setup_logger, get_request_id
from app.utils.file_utils import ensure_directories
from app.services.detector import YOLODetector
from app.middleware.request_id import RequestContextMiddleware
from app.exceptions import APIException
from app.routes.video import router as video_router

logger = setup_logger("app.main")
START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan setup: directory creation & model warm-up."""
    logger.info("=" * 60)
    logger.info("Starting AI Video Processing API Service (Production Mode)...")
    ensure_directories()
    
    # Pre-warm YOLO detector so first request has zero cold-start delay
    try:
        detector = YOLODetector()
        logger.info(f"YOLO model loaded: Model ready with {len(detector.class_names)} classes.")
    except Exception as e:
        logger.warning(f"Could not pre-warm YOLO model during startup: {e}")
    logger.info("=" * 60)
    
    yield
    logger.info("Shutting down AI Video Processing API Service...")


app = FastAPI(
    title="AI Video Processing API",
    description="""
Production-ready Asynchronous Video Processing API using YOLO with comprehensive validation, structured logging, and robust error handling.

### Features:
- **Strict Validation**: Video format, file size, integrity checks, and parameter bounds.
- **Structured Error Handling**: Unified JSON error envelope with unique `request_id`.
- **Production Logging**: Detailed event tracing stored in `logs/app.log` and console.
- **Asynchronous Inference**: Background worker for frame-by-frame object detection.
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# 1. Register Request Context & Logging Middleware
app.add_middleware(RequestContextMiddleware)

# 2. CORS Middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Global Exception Handlers

@app.exception_handler(APIException)
async def api_exception_handler(request: Request, exc: APIException):
    """Handles all custom application exceptions."""
    req_id = getattr(request.state, "request_id", get_request_id())
    logger.warning(f"APIException [{exc.status_code}] {exc.error}: {exc.detail}")
    
    response_content = {
        "success": False,
        "error": exc.error,
        "detail": exc.detail,
        "error_code": exc.error_code,
        "request_id": req_id,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
    if exc.extra:
        response_content.update(exc.extra)
        
    return JSONResponse(status_code=exc.status_code, content=response_content)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handles Pydantic request / query parameter validation errors (422)."""
    req_id = getattr(request.state, "request_id", get_request_id())
    
    errors_list = []
    for err in exc.errors():
        field = " -> ".join(str(loc) for loc in err.get("loc", []))
        msg = err.get("msg", "Invalid value")
        errors_list.append(f"{field}: {msg}")
    
    clean_error_msg = "; ".join(errors_list)
    logger.warning(f"Request parameter validation failed: {clean_error_msg}")
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "success": False,
            "error": "Validation error",
            "detail": clean_error_msg,
            "error_code": "REQUEST_VALIDATION_ERROR",
            "errors": exc.errors(),
            "request_id": req_id,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handles standard HTTPExceptions."""
    req_id = getattr(request.state, "request_id", get_request_id())
    logger.warning(f"HTTPException [{exc.status_code}]: {exc.detail}")
    
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": "HTTP Error",
            "detail": str(exc.detail),
            "error_code": f"HTTP_{exc.status_code}",
            "request_id": req_id,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Catch-all handler for unhandled internal exceptions (500)."""
    req_id = getattr(request.state, "request_id", get_request_id())
    logger.error(f"Unhandled Server Error: {str(exc)}", exc_info=True)
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": "Internal Server Error",
            "detail": "An unexpected error occurred while processing your request. Please try again later.",
            "error_code": "INTERNAL_SERVER_ERROR",
            "request_id": req_id,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )


# 4. Register Route Blueprints
app.include_router(video_router)


@app.get("/", tags=["General"])
async def root(request: Request):
    """API Root with service overview and endpoint catalog."""
    req_id = getattr(request.state, "request_id", get_request_id())
    return {
        "success": True,
        "service": "AI Video Processing API",
        "version": "1.0.0",
        "status": "online",
        "documentation": "/docs",
        "redoc": "/redoc",
        "request_id": req_id,
        "endpoints": {
            "health_check": "GET /health",
            "process_video": "POST /video/process",
            "check_status": "GET /video/status/{job_id}",
            "download_result": "GET /video/result/{job_id}",
            "list_all_jobs": "GET /video/jobs",
            "delete_job": "DELETE /video/jobs/{job_id}"
        }
    }


@app.get("/health", tags=["General"])
async def health_check(request: Request):
    """
    Comprehensive Health Check endpoint returning:
    - API status
    - Model status & details
    - Application version
    - System uptime
    """
    req_id = getattr(request.state, "request_id", get_request_id())
    uptime_seconds = round(time.time() - START_TIME, 2)

    detector = YOLODetector()
    model_loaded = detector._initialized and detector.model is not None
    model_classes = list(detector.class_names.values()) if detector.class_names else []

    return {
        "success": True,
        "api_status": "healthy",
        "version": "1.0.0",
        "uptime_seconds": uptime_seconds,
        "model": {
            "status": "loaded" if model_loaded else "uninitialized",
            "model_path": detector.model_path,
            "device": detector.device,
            "num_classes": len(model_classes),
            "classes": model_classes
        },
        "logging": {
            "log_file": "logs/app.log",
            "level": "INFO"
        },
        "request_id": req_id,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"Starting server on {host}:{port}...")
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
