import os
import time
import cv2
import traceback
from typing import Dict, Any

from app.utils.logger import setup_logger, set_request_id
from app.services.detector import YOLODetector
from app.services.job_manager import job_manager

logger = setup_logger("app.services.video_processor")


def process_video_task(
    job_id: str,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    skip_frames: int = 1,
    request_id: str = "-"
):
    """
    Background worker function for asynchronous frame-by-frame video inference.
    Reads input video, applies YOLO object detection, renders visual boxes and HUD,
    and writes the annotated video to output destination.
    """
    if request_id != "-":
        set_request_id(request_id)

    job = job_manager.get_job(job_id)
    if not job:
        logger.error(f"Job '{job_id}' not found in JobManager upon background task start.")
        return

    input_path = job["input_path"]
    output_path = job["output_path"]

    cap = None
    out = None
    start_time = time.time()

    try:
        logger.info(f"Job started: Processing video for job '{job_id}' (input: '{input_path}', conf={conf_threshold}, iou={iou_threshold})")
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file stream: '{input_path}'")

        # Video metadata
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps > 240:
            fps = 25.0
            
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = 1

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = round(total_frames / fps, 2)
        resolution_str = f"{width}x{height}"

        job_manager.mark_started(
            job_id=job_id,
            total_frames=total_frames,
            resolution=resolution_str,
            duration_sec=duration_sec
        )

        # Output Video Writer setup (FourCC 'mp4v')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            fourcc_fallback = cv2.VideoWriter_fourcc(*'avc1')
            out = cv2.VideoWriter(output_path, fourcc_fallback, fps, (width, height))

        if not out.isOpened():
            raise RuntimeError(f"OpenCV VideoWriter failed to initialize output at: '{output_path}'")

        # Initialize detector
        detector = YOLODetector()

        processed_frames = 0
        total_detections = 0
        cumulative_class_counts: Dict[str, int] = {}
        last_progress_update = time.time()
        fps_smoothing = fps

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            processed_frames += 1
            frame_start = time.time()

            # Detect & Annotate Frame
            annotated_frame, detections, frame_class_counts = detector.detect_and_annotate(
                frame=frame,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                frame_idx=processed_frames,
                total_frames=total_frames,
                cumulative_detections=total_detections,
                fps_display=fps_smoothing
            )

            # Update detection statistics
            total_detections += len(detections)
            for cls_name, count in frame_class_counts.items():
                cumulative_class_counts[cls_name] = cumulative_class_counts.get(cls_name, 0) + count

            # Write annotated frame
            out.write(annotated_frame)

            # Frame processing time and FPS estimation
            frame_duration = max(1e-5, time.time() - frame_start)
            instant_fps = 1.0 / frame_duration
            fps_smoothing = 0.9 * fps_smoothing + 0.1 * instant_fps

            # Update job progress periodically
            now = time.time()
            if processed_frames % 10 == 0 or processed_frames == total_frames or (now - last_progress_update > 0.5):
                elapsed = now - start_time
                avg_fps = processed_frames / max(1e-5, elapsed)
                job_manager.update_job_progress(
                    job_id=job_id,
                    processed_frames=processed_frames,
                    total_frames=total_frames,
                    total_detections=total_detections,
                    current_fps=avg_fps,
                    elapsed_time=elapsed,
                    class_counts=cumulative_class_counts
                )
                last_progress_update = now

        # Finalize and record statistics
        total_elapsed = max(1e-5, time.time() - start_time)
        final_avg_fps = round(processed_frames / total_elapsed, 2)
        
        final_stats = {
            "total_frames": total_frames,
            "processed_frames": processed_frames,
            "total_detections": total_detections,
            "average_fps": final_avg_fps,
            "processing_time_sec": round(total_elapsed, 2),
            "class_counts": cumulative_class_counts,
            "input_resolution": resolution_str,
            "video_duration_sec": duration_sec
        }

        job_manager.mark_completed(job_id, final_stats)
        logger.info(
            f"Processing completed: Job '{job_id}' finished in {total_elapsed:.2f}s "
            f"({processed_frames} frames @ {final_avg_fps} FPS, {total_detections} total objects detected)"
        )

    except Exception as e:
        error_msg = f"{str(e)}"
        logger.error(f"Video processing failed: Job '{job_id}' failed: {error_msg}\n{traceback.format_exc()}")
        job_manager.mark_failed(job_id, str(e))

    finally:
        if cap is not None:
            cap.release()
        if out is not None:
            out.release()
