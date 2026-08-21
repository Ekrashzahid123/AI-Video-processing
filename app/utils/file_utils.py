import os
import shutil
import uuid
import cv2
from typing import Tuple, Optional, Dict, Any
from fastapi import UploadFile

from app.utils.logger import setup_logger
from app.exceptions import (
    UnsupportedVideoFormatException,
    FileTooLargeException,
    CorruptedVideoException,
    EmptyFileException
)

logger = setup_logger("app.utils.file_utils")

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_FILE_SIZE_MB = int(os.environ.get("MAX_FILE_SIZE_MB", "200"))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
CHUNK_SIZE = 1024 * 1024  # 1 MB chunk for streaming write

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")


def ensure_directories() -> None:
    """Ensure upload, output, models, and logs directories exist."""
    for folder in [UPLOAD_DIR, OUTPUT_DIR, MODELS_DIR, LOGS_DIR]:
        os.makedirs(folder, exist_ok=True)


def is_allowed_file(filename: Optional[str]) -> bool:
    """Check if the uploaded file has a supported video extension."""
    if not filename or "." not in filename:
        return False
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_file_extension(filename: Optional[str]) -> str:
    """Validate file extension, raising UnsupportedVideoFormatException if invalid."""
    if not filename or not is_allowed_file(filename):
        ext = os.path.splitext(filename or "")[1].lower() if filename else "None"
        logger.warning(f"Unsupported file format: received extension '{ext}' for file '{filename}'")
        raise UnsupportedVideoFormatException(
            detail=f"Unsupported video format '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            filename=filename
        )
    return os.path.splitext(filename)[1].lower()


async def save_upload_file(upload_file: UploadFile, job_id: str) -> Tuple[str, str, int]:
    """
    Stream upload file to disk in chunks to handle large files efficiently and safely.
    Validates file format, size limits, and non-empty content.
    Returns (saved_filepath, sanitized_original_filename, total_bytes).
    """
    ensure_directories()
    original_name = upload_file.filename or f"video_{job_id}.mp4"
    
    # 1. Format validation
    validate_file_extension(original_name)

    logger.info(f"Video upload received: '{original_name}' (Job ID: {job_id})")

    saved_filename = f"{job_id}_{os.path.basename(original_name)}"
    destination_path = os.path.join(UPLOAD_DIR, saved_filename)
    
    total_bytes = 0
    try:
        with open(destination_path, "wb") as buffer:
            while chunk := await upload_file.read(CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    logger.warning(
                        f"Video file size exceeds limit: {total_bytes / (1024*1024):.2f} MB > {MAX_FILE_SIZE_MB} MB limit for '{original_name}'"
                    )
                    raise FileTooLargeException(
                        detail=f"Uploaded file exceeds maximum allowed size of {MAX_FILE_SIZE_MB} MB.",
                        max_size_mb=MAX_FILE_SIZE_MB,
                        received_size_mb=total_bytes / (1024 * 1024)
                    )
                buffer.write(chunk)
    except Exception as e:
        remove_file_safely(destination_path)
        if isinstance(e, FileTooLargeException):
            raise e
        logger.error(f"Error saving uploaded file '{original_name}': {str(e)}")
        raise e
    finally:
        await upload_file.close()

    # 2. Empty payload check
    if total_bytes == 0:
        remove_file_safely(destination_path)
        logger.warning(f"Rejected empty upload (0 bytes): '{original_name}'")
        raise EmptyFileException(detail="Uploaded video file is empty (0 bytes).")

    logger.info(f"Saved upload successfully: '{original_name}' ({total_bytes / (1024*1024):.2f} MB) -> {destination_path}")
    return destination_path, original_name, total_bytes


def validate_video_integrity(file_path: str) -> Dict[str, Any]:
    """
    Validates that the file is a valid, readable video using OpenCV.
    Ensures container can be opened, video has positive dimensions, and first frame can be decoded.
    Returns metadata dict or raises CorruptedVideoException.
    """
    if not os.path.exists(file_path):
        logger.warning(f"Video file validation failed: file not found at '{file_path}'")
        raise CorruptedVideoException(detail="Video file does not exist on server storage.")

    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        cap.release()
        logger.warning(f"Corrupted video file: OpenCV could not open container for '{os.path.basename(file_path)}'")
        raise CorruptedVideoException(
            detail="Corrupted or invalid video container. OpenCV could not parse the video stream.",
            filename=os.path.basename(file_path)
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Read the first frame to verify stream decode
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        logger.warning(f"Corrupted video file: failed to decode initial video frame for '{os.path.basename(file_path)}'")
        raise CorruptedVideoException(
            detail="Corrupted video stream. Unable to decode initial video frame.",
            filename=os.path.basename(file_path)
        )

    if total_frames <= 0 or width <= 0 or height <= 0:
        logger.warning(f"Invalid video metadata: dimensions={width}x{height}, frames={total_frames} for '{os.path.basename(file_path)}'")
        raise CorruptedVideoException(
            detail=f"Invalid video stream dimensions ({width}x{height}) or frame count ({total_frames}).",
            filename=os.path.basename(file_path)
        )

    # Safe FPS fallback if header has 0 or invalid FPS
    if fps <= 0 or fps > 240:
        fps = 25.0

    duration_sec = round(total_frames / fps, 2)

    logger.info(
        f"Video integrity verified: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames ({duration_sec}s)"
    )

    return {
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }


def remove_file_safely(file_path: Optional[str]) -> bool:
    """Safely removes a file if it exists without raising exceptions."""
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
            return True
        except Exception as e:
            logger.warning(f"Could not remove temporary file '{file_path}': {e}")
            return False
    return False
