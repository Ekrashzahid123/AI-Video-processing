import os
import shutil
import uuid
import cv2
from typing import Tuple, Optional
from fastapi import UploadFile, HTTPException, status

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB limit
CHUNK_SIZE = 1024 * 1024  # 1 MB chunk for streaming write

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def ensure_directories():
    """Ensure upload, output, and models directories exist."""
    for folder in [UPLOAD_DIR, OUTPUT_DIR, MODELS_DIR]:
        os.makedirs(folder, exist_ok=True)


def is_allowed_file(filename: str) -> bool:
    """Check if the uploaded file has a supported video extension."""
    if not filename or "." not in filename:
        return False
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


async def save_upload_file(upload_file: UploadFile, job_id: str) -> Tuple[str, str, int]:
    """
    Stream upload file to disk in chunks to handle large files efficiently.
    Returns (saved_filepath, sanitized_original_filename, total_bytes).
    """
    ensure_directories()
    original_name = upload_file.filename or f"video_{job_id}.mp4"
    ext = os.path.splitext(original_name)[1].lower()
    if not ext:
        ext = ".mp4"
    
    saved_filename = f"{job_id}_{os.path.basename(original_name)}"
    destination_path = os.path.join(UPLOAD_DIR, saved_filename)
    
    total_bytes = 0
    try:
        with open(destination_path, "wb") as buffer:
            while chunk := await upload_file.read(CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
                    )
                buffer.write(chunk)
    except Exception as e:
        if os.path.exists(destination_path):
            os.remove(destination_path)
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {str(e)}"
        )
    finally:
        await upload_file.close()

    if total_bytes == 0:
        if os.path.exists(destination_path):
            os.remove(destination_path)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes)."
        )

    return destination_path, original_name, total_bytes


def validate_video_integrity(file_path: str) -> dict:
    """
    Validates that the file is a readable video using OpenCV.
    Returns metadata dict (fps, frame_count, width, height, duration_sec) or raises HTTPException.
    """
    if not os.path.exists(file_path):
        raise HTTPException(status_code=400, detail="Video file does not exist on disk.")

    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        cap.release()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted video file. OpenCV could not open the video container."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Read the first frame to verify stream decode
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Corrupted video file. Failed to decode initial video frame."
        )

    if total_frames <= 0 or width <= 0 or height <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format or invalid dimensions ({width}x{height}, frames: {total_frames})."
        )

    # Safe FPS fallback if header has 0 or NaN FPS
    if fps <= 0 or fps > 240:
        fps = 25.0

    duration_sec = round(total_frames / fps, 2)

    return {
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }


def remove_file_safely(file_path: Optional[str]) -> bool:
    """Safely removes a file if it exists."""
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
            return True
        except Exception:
            return False
    return False
