import time
from datetime import datetime, timezone
from typing import Dict, Optional, Any, List
import threading

from app.utils.logger import setup_logger

logger = setup_logger("app.services.job_manager")


class JobManager:
    """
    Thread-safe in-memory job state manager for asynchronous video processing tasks.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(JobManager, cls).__new__(cls)
                cls._instance._jobs: Dict[str, Dict[str, Any]] = {}
        return cls._instance

    def create_job(
        self,
        job_id: str,
        filename: str,
        input_path: str,
        output_path: str,
        file_size_bytes: int = 0
    ) -> Dict[str, Any]:
        """Initialize a new video processing job."""
        now = datetime.now(timezone.utc).isoformat()
        job_data = {
            "job_id": job_id,
            "filename": filename,
            "file_size_bytes": file_size_bytes,
            "status": "queued",
            "progress": 0.0,
            "input_path": input_path,
            "output_path": output_path,
            "created_at": now,
            "started_at": None,
            "completed_at": None,
            "error": None,
            "statistics": {
                "total_frames": 0,
                "processed_frames": 0,
                "total_detections": 0,
                "average_fps": 0.0,
                "processing_time_sec": 0.0,
                "class_counts": {},
                "input_resolution": "N/A",
                "video_duration_sec": 0.0
            }
        }
        with self._lock:
            self._jobs[job_id] = job_data
            
        logger.info(f"Job registered in queue: '{job_id}' (file: '{filename}', size: {file_size_bytes/(1024*1024):.2f} MB)")
        return job_data

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve job data by job_id."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                return dict(job)
            return None

    def update_job_progress(
        self,
        job_id: str,
        processed_frames: int,
        total_frames: int,
        total_detections: int,
        current_fps: float,
        elapsed_time: float,
        class_counts: Dict[str, int]
    ):
        """Update live progress and running statistics for a job."""
        with self._lock:
            if job_id not in self._jobs:
                return
            job = self._jobs[job_id]
            job["status"] = "processing"
            progress = round((processed_frames / max(1, total_frames)) * 100, 1)
            job["progress"] = min(100.0, progress)
            job["statistics"]["processed_frames"] = processed_frames
            job["statistics"]["total_frames"] = total_frames
            job["statistics"]["total_detections"] = total_detections
            job["statistics"]["average_fps"] = round(current_fps, 2)
            job["statistics"]["processing_time_sec"] = round(elapsed_time, 2)
            job["statistics"]["class_counts"] = dict(class_counts)

    def mark_started(self, job_id: str, total_frames: int, resolution: str, duration_sec: float):
        """Mark job as started/processing."""
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "processing"
                self._jobs[job_id]["started_at"] = datetime.now(timezone.utc).isoformat()
                self._jobs[job_id]["statistics"]["total_frames"] = total_frames
                self._jobs[job_id]["statistics"]["input_resolution"] = resolution
                self._jobs[job_id]["statistics"]["video_duration_sec"] = duration_sec

        logger.info(f"Job started: '{job_id}' ({resolution}, {total_frames} frames, {duration_sec}s duration)")

    def mark_completed(self, job_id: str, final_statistics: Dict[str, Any]):
        """Mark job as completed with final metrics."""
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "completed"
                self._jobs[job_id]["progress"] = 100.0
                self._jobs[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
                self._jobs[job_id]["statistics"].update(final_statistics)

        logger.info(
            f"Processing completed: Job '{job_id}' in {final_statistics.get('processing_time_sec', 0)}s "
            f"(Avg FPS: {final_statistics.get('average_fps', 0)}, Detections: {final_statistics.get('total_detections', 0)})"
        )

    def mark_failed(self, job_id: str, error_message: str):
        """Mark job as failed with error details."""
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
                self._jobs[job_id]["error"] = str(error_message)

        logger.error(f"Video processing failed: Job '{job_id}' encountered error: {error_message}")

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List all tracked jobs sorted by created_at descending."""
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
        return jobs[:limit]

    def delete_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Remove a job from manager."""
        with self._lock:
            removed = self._jobs.pop(job_id, None)
        if removed:
            logger.info(f"Job '{job_id}' removed from job manager.")
        return removed


# Global singleton instance
job_manager = JobManager()
