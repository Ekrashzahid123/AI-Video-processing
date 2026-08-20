# AI Video Processing API with FastAPI & Custom YOLO (3 Classes: Cup, Hand, Phone)

A high-performance, asynchronous REST API for AI-powered video processing. The service performs frame-by-frame object detection using a custom YOLO model trained to detect **`cup`**, **`hand`**, and **`phone`** with individual bounding box visualization, telemetry overlays, and background task management.

---

## Project Structure

```
Day-42/
│
├── app/
│   ├── main.py                  # FastAPI application entrypoint & lifecycle
│   ├── routes/
│   │   └── video.py             # API routes (/process, /status, /result, /jobs)
│   ├── services/
│   │   ├── detector.py          # YOLO detector with individual bounding boxes
│   │   ├── video_processor.py   # Async frame-by-frame processing worker
│   │   └── job_manager.py       # Thread-safe in-memory job state tracker
│   └── utils/
│       └── file_utils.py        # Streaming upload handler & video integrity validator
│
├── models/
│   └── best.pt                  # Custom trained YOLO model (cup, hand, phone)
│
├── outputs/                     # Processed video outputs
├── uploads/                     # Temporary storage for incoming video uploads
├── render.yaml                  # Render Infrastructure-as-Code deployment config
├── Procfile                     # Process file for cloud container deployment
├── requirements.txt             # Production dependencies (headless OpenCV)
└── README.md                    # Documentation
```

---

## How Video Processing Works

The video processing pipeline follows a structured asynchronous workflow:

1. **Upload & Streaming**: Video files are received via HTTP multipart upload and written to disk in 1 MB chunks to handle large files efficiently without exhausting RAM.
2. **Container & Stream Validation**: The backend validates the video container using OpenCV to ensure headers, dimensions, and initial frames are fully readable.
3. **Job Creation**: A unique `job_id` is generated, and a job record is stored in memory with an initial status of `processing` and progress at `0%`.
4. **Frame-by-Frame Processing**:
   - The background worker opens the video and iterates through each frame.
   - For every frame, the custom YOLO model performs inference to detect `cup`, `hand`, and `phone` objects.
   - Separate bounding boxes, class labels, and confidence percentages are drawn for each detected instance.
   - A clean telemetry overlay is rendered onto the frame showing frame count, current FPS, and detections.
   - The annotated frame is written to an output video container using the `mp4v` codec.
5. **Real-time Status Updates**: Progress percentage (`0% - 100%`), FPS, and detection counts are updated throughout the loop.
6. **Result Delivery**: Once completed, the processed video is finalized and made available for download via `GET /video/result/{job_id}`.

---

## Why Background Processing is Essential for AI Video

1. **Prevents HTTP Request Timeouts**: Deep learning video inference on multi-frame video takes seconds or minutes. Synchronous requests would trigger gateway timeouts (e.g., 504 Gateway Timeout or Cloudflare 30s limits).
2. **Non-Blocking Architecture**: Clients receive an immediate response with a `job_id` and can poll progress or render a live progress bar.
3. **Resource Management**: Background task execution allows controlled server concurrency without blocking standard incoming API requests.

---

## API Endpoints

### 1. Upload Video & Start Processing
- **Endpoint**: `POST /video/process`
- **Content-Type**: `multipart/form-data`
- **Query Parameters**:
  - `conf` (optional, default `0.25`): Confidence threshold
  - `iou` (optional, default `0.45`): IOU threshold
- **Sample Request**:
  ```bash
  curl -X POST "http://localhost:8000/video/process?conf=0.25&iou=0.45" \
       -F "file=@sample_video.mp4"
  ```
- **Response (202 Accepted)**:
  ```json
  {
    "job_id": "7f97da51bab0",
    "status": "processing",
    "filename": "sample_video.mp4",
    "message": "Video uploaded successfully and queued for YOLO processing."
  }
  ```

---

### 2. Check Job Status & Live Metrics
- **Endpoint**: `GET /video/status/{job_id}`
- **Sample Request**:
  ```bash
  curl -X GET "http://localhost:8000/video/status/7f97da51bab0"
  ```
- **Response while processing (200 OK)**:
  ```json
  {
    "job_id": "7f97da51bab0",
    "status": "processing",
    "progress": 60.0,
    "filename": "sample_video.mp4",
    "statistics": {
      "total_frames": 50,
      "processed_frames": 30,
      "total_detections": 30,
      "average_fps": 5.39,
      "processing_time": "5.56 sec",
      "class_counts": { "cup": 30 }
    }
  }
  ```
- **Response when completed (200 OK)**:
  ```json
  {
    "job_id": "7f97da51bab0",
    "status": "completed",
    "progress": 100,
    "filename": "sample_video.mp4",
    "statistics": {
      "total_frames": 50,
      "processed_frames": 50,
      "total_detections": 50,
      "average_fps": 6.37,
      "processing_time": "7.85 sec",
      "processing_time_sec": 7.85,
      "class_counts": { "cup": 50 },
      "input_resolution": "1080x1920",
      "video_duration_sec": 2.0
    },
    "error": null
  }
  ```

---

### 3. Download Processed Video
- **Endpoint**: `GET /video/result/{job_id}`
- **Sample Request**:
  ```bash
  curl -X GET "http://localhost:8000/video/result/7f97da51bab0" --output processed_video.mp4
  ```
- **Response**: `video/mp4` binary file download.

---

### 4. General Endpoints
- `GET /`: API welcome message, documentation links, and route index.
- `GET /health`: Health check endpoint for monitoring uptime and readiness.
- `GET /video/jobs`: Returns all active, completed, and failed job records.
- `DELETE /video/jobs/{job_id}`: Deletes job record and purges files from disk.

---

## Average Processing Performance

Performance benchmarks measured with custom model on standard hardware:

| Scenario | Input Frames | Resolution | Total Detections | Processing Time | Average FPS | Output File Size |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Short Video** | 50 | 1080x1920 | 50 (`cup`) | **7.85 sec** | **6.37 FPS** | 1.4 MB |
| **Longer Video** | 194 | 1080x1920 | 194 (`cup`) | **16.81 sec** | **11.54 FPS** | 5.4 MB |
| **Multi-Object Video** | 100 | 1080x1920 | **200 (2 cups / frame)** | **11.87 sec** | **8.42 FPS** | 3.1 MB |

*Note: For scenes containing multiple items (e.g., 2 cups side-by-side), the detector applies separate, non-overlapping bounding boxes with distinct confidence tags to each object.*

---

## Problems Faced and Solutions

1. **Multiple Objects of the Same Class (e.g. 2 Cups)**:
   - *Problem*: In close proximity, multiple instances can easily get grouped or suppressed.
   - *Solution*: Iterated through all predicted bounding box instances from YOLO and applied individual bounding box rendering and label tags with a tuned NMS IOU threshold (`0.45`).
2. **Cloud Deployment Shared Library Error (`libGL.so.1`)**:
   - *Problem*: Default OpenCV GUI package fails on headless cloud servers like Render due to missing X11/GL libraries.
   - *Solution*: Configured `opencv-python-headless` in `requirements.txt`.
3. **Large Video Memory Consumption**:
   - *Problem*: Reading entire video uploads into memory causes high RAM usage.
   - *Solution*: Implemented chunked streaming in `file_utils.py` and sequential frame reading with `cv2.VideoCapture`.
4. **Cross-Platform Video Encoding**:
   - *Problem*: Codec incompatibility across Windows and Linux environments.
   - *Solution*: Utilized `mp4v` codec with automated fallback to `avc1`.

---

## Deployment on Render

1. Push your code to your GitHub repository.
2. Log in to [Render](https://render.com) and create a **New Web Service**.
3. Select your repository.
4. Set the configuration:
   - **Environment**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Alternatively, deploy directly using the included `render.yaml` blueprint.

---

## Local Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Open API Documentation
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
