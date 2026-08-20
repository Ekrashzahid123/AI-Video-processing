import os
import uuid
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, Query, BackgroundTasks, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.utils.file_utils import (
    is_allowed_file,
    save_upload_file,
    validate_video_integrity,
    remove_file_safely,
    OUTPUT_DIR
)
from app.services.job_manager import job_manager
from app.services.video_processor import process_video_task

router = APIRouter(prefix="/video", tags=["Video Processing"])


# Pydantic Schemas for Swagger Documentation
class VideoProcessResponse(BaseModel):
    job_id: str = Field(..., example="e5b6c8f2")
    status: str = Field(..., example="processing")
    filename: str = Field(..., example="traffic.mp4")
    message: str = Field(..., example="Video queued for YOLO object detection.")


class JobStatusResponse(BaseModel):
    job_id: str
    status: str = Field(..., description="queued, processing, completed, or failed")
    progress: float = Field(..., description="Progress percentage from 0 to 100")
    filename: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    statistics: Optional[dict] = None


@router.post(
    "/process",
    response_model=VideoProcessResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload video and start YOLO detection background task",
    description="Upload an MP4, AVI, MOV, MKV, or WEBM video file. The API queues the video for frame-by-frame object detection and returns a unique `job_id`."
)
async def process_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Video file to upload and process"),
    conf: float = Query(0.25, ge=0.01, le=1.0, description="YOLO detection confidence threshold"),
    iou: float = Query(0.45, ge=0.01, le=1.0, description="YOLO NMS IOU threshold")
):
    # 1. Validate File Existence & Format
    if not file or not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing file. Please provide a valid video file in the upload payload."
        )

    if not is_allowed_file(file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format. Allowed formats: .mp4, .avi, .mov, .mkv, .webm, .m4v"
        )

    # 2. Generate Unique Job ID
    job_id = uuid.uuid4().hex[:12]
    
    # 3. Stream Upload to Disk
    upload_path, original_filename, file_size = await save_upload_file(file, job_id)

    # 4. Validate Video Integrity via OpenCV
    try:
        video_meta = validate_video_integrity(upload_path)
    except HTTPException as e:
        remove_file_safely(upload_path)
        raise e
    except Exception as e:
        remove_file_safely(upload_path)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupted or unreadable video file: {str(e)}"
        )

    # 5. Prepare Output Destination
    base_name = os.path.splitext(original_filename)[0]
    output_filename = f"processed_{job_id}_{base_name}.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    # 6. Register Job in JobManager
    job_manager.create_job(
        job_id=job_id,
        filename=original_filename,
        input_path=upload_path,
        output_path=output_path,
        file_size_bytes=file_size
    )

    # 7. Queue Background Task
    background_tasks.add_task(
        process_video_task,
        job_id=job_id,
        conf_threshold=conf,
        iou_threshold=iou
    )

    return VideoProcessResponse(
        job_id=job_id,
        status="processing",
        filename=original_filename,
        message="Video uploaded successfully and queued for YOLO processing."
    )


@router.get(
    "/status/{job_id}",
    response_model=JobStatusResponse,
    summary="Get video processing job status and statistics",
    description="Check the real-time processing progress and live/final metrics for a given `job_id`."
)
async def get_job_status(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' was not found."
        )

    # Include formatted human-readable fields in statistics
    stats = dict(job.get("statistics", {}))
    if "processing_time_sec" in stats:
        stats["processing_time"] = f"{stats['processing_time_sec']} sec"

    return JobStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        progress=job["progress"],
        filename=job.get("filename"),
        created_at=job.get("created_at"),
        started_at=job.get("started_at"),
        completed_at=job.get("completed_at"),
        error=job.get("error"),
        statistics=stats
    )


@router.get(
    "/result/{job_id}",
    summary="Download the processed video",
    description="Returns the processed video file with bounding boxes and HUD annotations once processing is completed."
)
async def get_job_result(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' was not found."
        )

    job_status = job.get("status")
    if job_status in ("queued", "processing"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Video processing is still in progress (Current progress: {job.get('progress', 0)}%). Please check back in a moment."
        )
    elif job_status == "failed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Video processing failed: {job.get('error', 'Unknown internal error')}"
        )

    output_path = job.get("output_path")
    if not output_path or not os.path.exists(output_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processed video file not found on server storage."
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
async def list_jobs():
    jobs = job_manager.list_jobs()
    return {
        "total_jobs": len(jobs),
        "jobs": jobs
    }


@router.delete(
    "/jobs/{job_id}",
    summary="Delete a job and its associated files",
    description="Removes the job from manager memory and deletes uploaded & processed video files from disk."
)
async def delete_job(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' was not found."
        )

    remove_file_safely(job.get("input_path"))
    remove_file_safely(job.get("output_path"))
    job_manager.delete_job(job_id)

    return {
        "job_id": job_id,
        "message": "Job record and associated video files removed successfully."
    }
