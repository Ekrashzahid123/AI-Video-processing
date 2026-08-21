import os
import uuid
from typing import Optional, Dict, Any, List
from fastapi import APIRouter, UploadFile, File, Query, BackgroundTasks, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.utils.file_utils import (
    save_upload_file,
    validate_video_integrity,
    remove_file_safely,
    OUTPUT_DIR
)
from app.exceptions import (
    JobNotFoundException,
    CorruptedVideoException,
    APIException
)
from app.utils.logger import setup_logger, get_request_id
from app.services.job_manager import job_manager
from app.services.video_processor import process_video_task

logger = setup_logger("app.routes.video")

router = APIRouter(prefix="/video", tags=["Video Processing"])


# Pydantic Schemas
class VideoProcessResponse(BaseModel):
    success: bool = Field(True, example=True)
    job_id: str = Field(..., example="e5b6c8f2a1b2")
    status: str = Field("processing", example="processing")
    filename: str = Field(..., example="traffic.mp4")
    message: str = Field(..., example="Video queued for YOLO object detection.")
    request_id: str = Field(..., example="req_a1b2c3d4e5")


class JobStatusResponse(BaseModel):
    success: bool = Field(True, example=True)
    job_id: str
    status: str = Field(..., description="queued, processing, completed, or failed")
    progress: float = Field(..., description="Progress percentage from 0 to 100")
    filename: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    statistics: Optional[Dict[str, Any]] = None
    request_id: Optional[str] = None


@router.post(
    "/process",
    response_model=VideoProcessResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload video and start YOLO detection background task",
    description="Upload an MP4, AVI, MOV, MKV, or WEBM video file. Validates format, size, and integrity before queuing for background inference."
)
async def process_video(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Video file to upload and process"),
    conf: float = Query(0.25, ge=0.01, le=1.0, description="YOLO detection confidence threshold (0.01 to 1.0)"),
    iou: float = Query(0.45, ge=0.01, le=1.0, description="YOLO NMS IOU threshold (0.01 to 1.0)")
):
    req_id = getattr(request.state, "request_id", get_request_id())
    job_id = uuid.uuid4().hex[:12]

    # 1. Stream upload & validate format and file size
    upload_path, original_filename, file_size = await save_upload_file(file, job_id)

    # 2. Validate Video Integrity via OpenCV
    try:
        video_meta = validate_video_integrity(upload_path)
    except Exception as e:
        remove_file_safely(upload_path)
        raise e

    # 3. Prepare Output Destination
    base_name = os.path.splitext(original_filename)[0]
    output_filename = f"processed_{job_id}_{base_name}.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    # 4. Register Job in JobManager
    job_manager.create_job(
        job_id=job_id,
        filename=original_filename,
        input_path=upload_path,
        output_path=output_path,
        file_size_bytes=file_size
    )

    # 5. Queue Background Task with Request ID
    background_tasks.add_task(
        process_video_task,
        job_id=job_id,
        conf_threshold=conf,
        iou_threshold=iou,
        request_id=req_id
    )

    logger.info(f"Video queued successfully: Job '{job_id}' for file '{original_filename}'")

    return VideoProcessResponse(
        success=True,
        job_id=job_id,
        status="processing",
        filename=original_filename,
        message="Video uploaded successfully and queued for YOLO processing.",
        request_id=req_id
    )


@router.get(
    "/status/{job_id}",
    response_model=JobStatusResponse,
    summary="Get video processing job status and statistics",
    description="Check real-time progress and live/final metrics for a given `job_id`."
)
async def get_job_status(request: Request, job_id: str):
    req_id = getattr(request.state, "request_id", get_request_id())
    job = job_manager.get_job(job_id)
    if not job:
        logger.warning(f"Job status requested for non-existent job ID: '{job_id}'")
        raise JobNotFoundException(job_id)

    stats = dict(job.get("statistics", {}))
    if "processing_time_sec" in stats:
        stats["processing_time"] = f"{stats['processing_time_sec']} sec"

    return JobStatusResponse(
        success=True,
        job_id=job["job_id"],
        status=job["status"],
        progress=job["progress"],
        filename=job.get("filename"),
        created_at=job.get("created_at"),
        started_at=job.get("started_at"),
        completed_at=job.get("completed_at"),
        error=job.get("error"),
        statistics=stats,
        request_id=req_id
    )


@router.get(
    "/result/{job_id}",
    summary="Download the processed video",
    description="Returns the processed video file with bounding boxes and HUD annotations once processing is completed."
)
async def get_job_result(request: Request, job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        logger.warning(f"Job result requested for non-existent job ID: '{job_id}'")
        raise JobNotFoundException(job_id)

    job_status = job.get("status")
    if job_status in ("queued", "processing"):
        raise APIException(
            status_code=status.HTTP_400_BAD_REQUEST,
            error="Video still processing",
            detail=f"Video processing is still in progress (Current progress: {job.get('progress', 0)}%). Please check back in a moment.",
            error_code="PROCESSING_IN_PROGRESS"
        )
    elif job_status == "failed":
        raise APIException(
            status_code=status.HTTP_400_BAD_REQUEST,
            error="Video processing failed",
            detail=f"Video processing failed: {job.get('error', 'Internal engine error')}",
            error_code="PROCESSING_FAILED"
        )

    output_path = job.get("output_path")
    if not output_path or not os.path.exists(output_path):
        raise APIException(
            status_code=status.HTTP_404_NOT_FOUND,
            error="Result file missing",
            detail="Processed video file was not found on server storage.",
            error_code="OUTPUT_FILE_MISSING"
        )

    download_name = f"processed_{job.get('filename', 'video.mp4')}"
    if not download_name.endswith(".mp4"):
        download_name += ".mp4"

    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=download_name,
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'}
    )


@router.get(
    "/jobs",
    summary="List all tracked video jobs",
    description="Returns a list of all active, completed, and failed video processing jobs."
)
async def list_jobs(request: Request):
    req_id = getattr(request.state, "request_id", get_request_id())
    jobs = job_manager.list_jobs()
    return {
        "success": True,
        "total_jobs": len(jobs),
        "jobs": jobs,
        "request_id": req_id
    }


@router.delete(
    "/jobs/{job_id}",
    summary="Delete a job and its associated files",
    description="Removes the job from manager memory and deletes uploaded & processed video files from disk."
)
async def delete_job(request: Request, job_id: str):
    req_id = getattr(request.state, "request_id", get_request_id())
    job = job_manager.get_job(job_id)
    if not job:
        logger.warning(f"Delete requested for non-existent job ID: '{job_id}'")
        raise JobNotFoundException(job_id)

    remove_file_safely(job.get("input_path"))
    remove_file_safely(job.get("output_path"))
    job_manager.delete_job(job_id)

    return {
        "success": True,
        "job_id": job_id,
        "message": "Job record and associated video files removed successfully.",
        "request_id": req_id
    }
