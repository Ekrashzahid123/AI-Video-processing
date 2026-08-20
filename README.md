# AI Video Processing API with FastAPI & Custom YOLO (3 Classes: Cup, Hand, Phone)

A high-performance, asynchronous REST API for AI-powered video processing. The service performs frame-by-frame object detection using a custom YOLO model trained to detect **`cup`**, **`hand`**, and **`phone`** with individual bounding box visualization, telemetry overlays, and background task management.

---

## 📁 Project Structure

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

## 🚀 How Video Processing Works

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as FastAPI Router (/video/process)
    participant Validator as OpenCV Validator
    participant JM as JobManager (State Store)
    participant Worker as Background Video Processor
    participant YOLO as YOLO Custom Detector (cup, hand, phone)
    participant FS as File Storage (outputs/)

    Client->>API: POST /video/process (multipart video file)
    API->>API: Stream chunks to uploads/
    API->>Validator: Validate video stream & frames
    API->>JM: Create job record (status: "queued")
    API->>Worker: Launch BackgroundTask(job_id)
    API-->>Client: 202 Accepted { "job_id": "abc123", "status": "processing" }
    
    loop While Processing
        Worker->>YOLO: Detect objects on Frame N (conf=0.20, iou=0.45)
        YOLO->>YOLO: Draw separate box per object (cup #1, cup #2)
        Worker->>Worker: Write annotated frame to outputs/
        Worker->>JM: Update progress %, FPS, live stats
        Client->>API: GET /video/status/abc123
        API-->>Client: 200 OK { "progress": 45.0%, "status": "processing" }
    end

    Worker->>JM: Mark status "completed" with final metrics
    Client->>API: GET /video/status/abc123
    API-->>Client: 200 OK { "progress": 100, "status": "completed", "statistics": {...} }
    Client->>API: GET /video/result/abc123
    API->>FS: Fetch processed video
    API-->>Client: 200 OK (video/mp4 file download)
```

1. **Upload & Streaming**: Video files are streamed to disk in 1 MB chunks, preventing server memory spikes.
2. **OpenCV Integrity Validation**: Before queueing, OpenCV checks that the video container can be decoded, dimensions are valid, and frames are readable.
3. **Asynchronous Worker**: The background worker loops frame-by-frame:
   - Passes the raw frame to the YOLO inference engine.
   - Extracts individual bounding boxes for each detected instance (e.g. 2 cups get 2 distinct bounding boxes and confidence badges).
   - Renders a clean telemetry banner (Frame X/Y, Instantaneous/Average FPS, Detection count).
   - Encodes frames into an MP4 video using OpenCV `VideoWriter`.
4. **State Tracking**: `JobManager` maintains thread-safe status, progress percentage (0–100%), and cumulative class statistics.

---

## 🧠 Why Background Processing is Essential for AI Video

1. **Prevents HTTP Request Timeouts**: Video inference takes seconds or minutes. Standard HTTP connections often timeout (e.g. Cloudflare / Nginx 30s limit, Render 100s limit).
2. **Non-Blocking User Experience**: The client receives an immediate `job_id` (within milliseconds) and can display a real-time progress bar.
3. **Resource Management**: Background workers allow controlled concurrency, preventing out-of-memory (OOM) crashes under high upload volume.

---

## 🌐 API Endpoints Specification

### 1. Upload Video & Start Processing
- **Endpoint**: `POST /video/process`
- **Content-Type**: `multipart/form-data`
- **Query Parameters**:
  - `conf` (optional, default `0.25`): YOLO detection confidence threshold.
  - `iou` (optional, default `0.45`): Non-Maximum Suppression (NMS) IOU threshold.
- **Request**:
  ```bash
  curl -X POST "http://localhost:8000/video/process?conf=0.20&iou=0.45" \
       -F "file=@test_videos/test_short.mp4"
  ```
- **Response (202 Accepted)**:
  ```json
  {
    "job_id": "7f97da51bab0",
    "status": "processing",
    "filename": "test_short.mp4",
    "message": "Video uploaded successfully and queued for YOLO processing."
  }
  ```

---

### 2. Check Job Status & Live Metrics
- **Endpoint**: `GET /video/status/{job_id}`
- **Request**:
  ```bash
  curl -X GET "http://localhost:8000/video/status/7f97da51bab0"
  ```
- **Response while processing (200 OK)**:
  ```json
  {
    "job_id": "7f97da51bab0",
    "status": "processing",
    "progress": 60.0,
    "filename": "test_short.mp4",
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
    "filename": "test_short.mp4",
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
- **Request**:
  ```bash
  curl -X GET "http://localhost:8000/video/result/7f97da51bab0" --output processed_video.mp4
  ```
- **Response**: `video/mp4` binary stream with `Content-Disposition: attachment`.

---

### 4. Helper Endpoints
- `GET /`: Service metadata, API health status, and links.
- `GET /health`: Health check probe for container orchestrators.
- `GET /video/jobs`: List all tracked processing jobs.
- `DELETE /video/jobs/{job_id}`: Delete a job record and wipe its upload/output files.

---

## 📊 Benchmark Test Results (3 Test Videos)

Tested with custom YOLO model (`models/best.pt`) on 3 distinct scenarios:

| Test Video Scenario | Input Frames | Resolution | Total Detections | Processing Time | Average FPS | Output File Size |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Short Video** (`test_short.mp4`) | 50 | 1080x1920 | 50 (cup) | **7.85 sec** | **6.37 FPS** | 1.4 MB |
| **2. Longer Video** (`test_medium.mp4`) | 194 | 1080x1920 | 194 (cup) | **16.81 sec** | **11.54 FPS** | 5.4 MB |
| **3. Multi-Object Video** (`test_multiple_objects.mp4`) | 100 | 1080x1920 | **200 (2 cups per frame)** | **11.87 sec** | **8.42 FPS** | 3.1 MB |

> **Multiple Object Support**: In Scenario 3, each of the 2 cups in the frame is assigned its **own individual bounding box and confidence tag** rather than merging into a single box.

---

## 🛠️ Problems Faced & Solutions

1. **Handling Multiple Objects of the Same Class (e.g. 2 Cups)**:
   - *Problem*: If bounding boxes overlap slightly or are in proximity, naive grouping might blend them.
   - *Solution*: Iterated directly over YOLO predicted boxes (`result.boxes`) and applied exact per-box coordinate rendering `(x1, y1, x2, y2)` with an optimal NMS IOU threshold (`0.45`), guaranteeing separate bounding boxes and labels for every single instance.
2. **Cloud Deployment Missing Shared Libraries (`libGL.so.1`)**:
   - *Problem*: Standard `opencv-python` requires X11/GL system libraries not present on headless cloud platforms like Render.
   - *Solution*: Configured `opencv-python-headless` in `requirements.txt` and `render.yaml`.
3. **High Memory Overhead During Video Uploads**:
   - *Problem*: Uploading large video files directly into memory causes RAM spikes.
   - *Solution*: Implemented chunked streaming in `file_utils.py` with a 500MB size limit and immediate OpenCV container integrity validation.
4. **Video Codec Compatibility Across Operating Systems**:
   - *Problem*: Some FourCC codecs fail silently across Linux/Windows.
   - *Solution*: Used `mp4v` codec with automated fallback to `avc1` ensuring cross-platform video rendering.

---

## 🚢 Deployment Ready on Render

### Deploying to Render:
1. Push your repository to GitHub.
2. Log in to [Render](https://render.com) and click **New + > Web Service**.
3. Connect your GitHub repository.
4. Set the following settings:
   - **Environment**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Alternatively, use the included `render.yaml` for 1-click blueprint deployment.

---

## 💻 Local Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Open Interactive Swagger UI
Visit [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) in your browser.
