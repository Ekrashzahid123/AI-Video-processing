import os
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.utils.file_utils import ensure_directories
from app.services.detector import YOLODetector
from app.routes.video import router as video_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan setup: directory creation & model warm-up."""
    print("=" * 60)
    print("🚀 Starting AI Video Processing API Service...")
    ensure_directories()
    
    # Pre-warm YOLO detector so first request has zero cold-start delay
    try:
        detector = YOLODetector()
        print(f"✅ YOLO Model loaded successfully with {len(detector.class_names)} classes.")
    except Exception as e:
        print(f"⚠️ Warning: Could not pre-warm YOLO model: {e}")
    print("=" * 60)
    
    yield
    print("🛑 Shutting down AI Video Processing API...")


app = FastAPI(
    title="AI Video Processing API",
    description="""
Asynchronous video processing API using custom YOLO model trained on 3 classes: `cup`, `hand`, and `phone`.

### Endpoints:
- `POST /video/process` : Upload video & start asynchronous background detection
- `GET /video/status/{job_id}` : Get live processing status, progress percentage, and detection metrics
- `GET /video/result/{job_id}` : Download the processed video with individual bounding boxes
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(video_router)


@app.get("/", tags=["General"])
async def root():
    """API Root with service health, endpoints guide, and links."""
    return {
        "status": "online",
        "service": "AI Video Processing API (FastAPI + YOLO)",
        "version": "1.0.0",
        "documentation": "/docs",
        "redoc": "/redoc",
        "endpoints": {
            "process_video": "POST /video/process",
            "check_status": "GET /video/status/{job_id}",
            "download_result": "GET /video/result/{job_id}",
            "list_all_jobs": "GET /video/jobs",
            "delete_job": "DELETE /video/jobs/{job_id}",
            "health_check": "GET /health"
        }
    }


@app.get("/health", tags=["General"])
async def health_check():
    """Health check endpoint for Render/Kubernetes probes."""
    return {
        "status": "healthy",
        "timestamp": os.path.exists("models/best.pt") or os.path.exists("model/best.pt")
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"Starting server on {host}:{port}...")
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
