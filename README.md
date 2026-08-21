# Day-43: Production-Ready AI Video Processing API
## API Validation, Error Handling, & Structured Logging

A production-grade, asynchronous REST API for AI video processing built with **FastAPI** and **YOLOv8** (custom trained for `cup`, `hand`, and `phone`). 

This release elevates the backend from a prototype to a resilient, production-ready microservice with **Pydantic parameter validation**, **file format and size safeguards**, **video stream integrity verification**, **centralized error handling**, and **contextual logging with correlation IDs** to `logs/app.log`.

---

## 📑 Table of Contents
- [Architecture & Workflow](#architecture--workflow)
- [Key Features Added in Day-43](#key-features-added-in-day-43)
- [Project Directory Structure](#project-directory-structure)
- [Validation & Error Handling Matrix](#validation--error-handling-matrix)
- [Structured Logging System](#structured-logging-system)
- [API Endpoints & Specifications](#api-endpoints--specifications)
- [Health Check & Model Telemetry](#health-check--model-telemetry)
- [Coding Challenge & Edge-Case Test Suite](#coding-challenge--edge-case-test-suite)
- [Installation & Quickstart](#installation--quickstart)



## ✨ Key Features Added in Day-43

1. **Request & Parameter Validation**:
   - Pydantic models for request bodies and response schemas.
   - Bounded queries: Confidence threshold `conf` strictly within `[0.01, 1.0]`, IOU threshold `iou` strictly within `[0.01, 1.0]`.
   - Rejects empty uploads, malformed query params, and missing fields with clean `422 Unprocessable Entity` or `400 Bad Request`.

2. **File Format & Size Guardrails**:
   - Allowed video extensions: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v`.
   - Streaming multipart file consumer with real-time byte tracking preventing memory exhaustion.
   - Configurable maximum file size (default: 200 MB, configurable via `MAX_FILE_SIZE_MB`). Rejects oversized payloads with `413 Payload Too Large`.

3. **OpenCV Video Stream Integrity Check**:
   - Verifies container validity and checks that video headers, positive frame count, FPS, and initial frame decodes succeed before queueing jobs.
   - Catches corrupted or non-video files renamed with `.mp4` extensions.

4. **Structured Error Handling with Unique Request IDs**:
   - Standardized JSON error envelope across all endpoints:
     ```json
     {
       "success": false,
       "error": "Unsupported video format",
       "detail": "Unsupported video format '.txt'. Allowed formats: .avi, .m4v, .mkv, .mov, .mp4, .webm",
       "error_code": "UNSUPPORTED_FORMAT",
       "request_id": "req_12815cb627",
       "timestamp": "2026-08-21T10:35:41.353967+00:00"
     }
     ```
   - Custom exceptions: `UnsupportedVideoFormatException`, `FileTooLargeException`, `CorruptedVideoException`, `EmptyFileException`, `JobNotFoundException`, and `InvalidParameterException`.

5. **Production Logging System (`logs/app.log`)**:
   - Logs to both console and rotating file `logs/app.log`.
   - Request-scoped correlation ID tracking via Python `contextvars`.
   - Explicitly records critical events:
     - `INFO  - Video upload received`
     - `INFO  - Job started`
     - `INFO  - YOLO model loaded`
     - `INFO  - Processing completed`
     - `WARNING - Unsupported file format`
     - `ERROR - Video processing failed`
     - `WARNING - Video file size exceeds limit`
     - `WARNING - Corrupted video file`

---

## 📁 Project Directory Structure

```
Day-43/
├── app/
│   ├── __init__.py
│   ├── main.py                  # Application entrypoint & global exception handlers
│   ├── exceptions.py            # Custom domain exception hierarchy
│   ├── middleware/
│   │   ├── __init__.py
│   │   └── request_id.py        # Request ID propagation & execution timer middleware
│   ├── routes/
│   │   ├── __init__.py
│   │   └── video.py             # Video processing & job management endpoints
│   ├── services/
│   │   ├── __init__.py
│   │   ├── detector.py          # YOLO model wrapper with structured event logging
│   │   ├── job_manager.py       # Thread-safe in-memory job state tracker
│   │   └── video_processor.py   # Asynchronous background video inference engine
│   └── utils/
│       ├── __init__.py
│       ├── file_utils.py        # Stream writer, size checks, & OpenCV integrity validator
│       └── logger.py            # ContextVar-based structured logger writing to logs/app.log
│
├── logs/
│   └── app.log                  # Structured production event log file
├── models/
│   └── best.pt                  # Custom trained YOLO model (cup, hand, phone)
├── outputs/                     # Processed video output files
├── uploads/                     # Validated uploaded video temporary storage
├── tests/
│   ├── __init__.py
│   └── test_validation.py      # Automated unittest validation suite (11 test cases)
├── run_validation_suite.py      # Standalone verification runner with live report table
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 🛡️ Validation & Error Handling Matrix

| Scenario / Edge Case | Trigger / Condition | HTTP Status | Error Code | Response Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Unsupported File Extension** | Uploading `.txt`, `.pdf`, `.exe`, `.jpg` | `400 Bad Request` | `UNSUPPORTED_FORMAT` | Rejects payload immediately before disk write. |
| **File Exceeds Max Size** | Upload size > `MAX_FILE_SIZE_MB` (e.g. >200MB) | `413 Payload Too Large` | `FILE_TOO_LARGE` | Aborts stream, deletes partial upload, logs warning. |
| **Corrupted Video Stream** | Broken video container / bad header | `400 Bad Request` | `CORRUPTED_VIDEO` | OpenCV validation fails, deletes temp file, logs warning. |
| **Empty File Upload** | 0-byte uploaded file payload | `400 Bad Request` | `EMPTY_PAYLOAD` | Cleans up empty file, returns clean 400 error. |
| **Confidence Out of Bounds** | `conf > 1.0` or `conf < 0.01` | `422 Unprocessable Entity` | `REQUEST_VALIDATION_ERROR` | FastAPI parameter validation rejects query param. |
| **Non-Numeric Parameter** | `conf=abc` or `iou=high` | `422 Unprocessable Entity` | `REQUEST_VALIDATION_ERROR` | Schema type enforcement rejects request with details. |
| **Non-Existent Job ID** | Querying `/video/status/invalid_id` | `404 Not Found` | `JOB_NOT_FOUND` | Returns structured 404 with missing `job_id`. |
| **Missing Request Payload** | `POST /video/process` with no body | `422 Unprocessable Entity` | `REQUEST_VALIDATION_ERROR` | Identifies missing `file` multipart key. |
| **Internal Processing Crash** | Video stream read error during task | Handled internally | `PROCESSING_FAILED` | Job marked `failed`, detailed error logged to `logs/app.log`. |

---

## 📜 Structured Logging System

Logs are formatted cleanly with date, log level, logger namespace, correlation `request_id`, and event message:

```
YYYY-MM-DD HH:MM:SS | LEVEL   | [namespace] | [ReqID: req_xxxxxx] | Message
```

### Sample `logs/app.log` Excerpt:
```log
2026-08-21 15:36:32 | INFO    | [api.middleware] | [ReqID: req_0608438531] | Incoming request: GET /health from testclient
2026-08-21 15:36:32 | INFO    | [app.services.detector] | [ReqID: req_0608438531] | YOLO model loaded: 'models/best.pt' on device 'cpu' with 3 classes (['cup', 'hand', 'phone'])
2026-08-21 15:36:32 | INFO    | [api.middleware] | [ReqID: req_0608438531] | Completed request: GET /health -> 200 (317.4ms)
2026-08-21 15:36:32 | INFO    | [api.middleware] | [ReqID: req_df6472e47d] | Incoming request: POST /video/process from testclient
2026-08-21 15:36:32 | WARNING | [app.utils.file_utils] | [ReqID: req_df6472e47d] | Unsupported file format: received extension '.txt' for file 'notes.txt'
2026-08-21 15:36:32 | WARNING | [app.main] | [ReqID: req_df6472e47d] | APIException [400] Unsupported video format: Unsupported video format '.txt'. Allowed formats: .avi, .m4v, .mkv, .mov, .mp4, .webm
2026-08-21 15:36:32 | INFO    | [api.middleware] | [ReqID: req_df6472e47d] | Completed request: POST /video/process -> 400 (11.4ms)
2026-08-21 15:36:33 | INFO    | [app.utils.file_utils] | [ReqID: req_1195862f44] | Video upload received: 'sample_test_video.mp4' (Job ID: 640f4c75f9d8)
2026-08-21 15:36:33 | INFO    | [app.utils.file_utils] | [ReqID: req_1195862f44] | Video integrity verified: 320x240 @ 20.0 FPS, 25 frames (1.25s)
2026-08-21 15:36:33 | INFO    | [app.services.job_manager] | [ReqID: req_1195862f44] | Job registered in queue: '640f4c75f9d8' (file: 'sample_test_video.mp4', size: 0.02 MB)
2026-08-21 15:36:33 | INFO    | [app.services.video_processor] | [ReqID: req_1195862f44] | Job started: Processing video for job '640f4c75f9d8' (input: 'uploads/640f4c75f9d8_sample_test_video.mp4', conf=0.25, iou=0.45)
2026-08-21 15:36:40 | INFO    | [app.services.job_manager] | [ReqID: req_1195862f44] | Processing completed: Job '640f4c75f9d8' in 6.93s (Avg FPS: 3.61, Detections: 25)
2026-08-21 15:36:40 | ERROR   | [app.services.video_processor] | [ReqID: req_fail_simulation] | Video processing failed: Job 'fail_test_job_123' failed: Failed to open video file stream
```

---

## 📡 API Endpoints & Specifications

### 1. Health Check (`GET /health`)
Returns live application status, model telemetry, and environment information.

```bash
curl -X GET "http://localhost:8000/health"
```

**Response (200 OK):**
```json
{
  "success": true,
  "api_status": "healthy",
  "version": "1.0.0",
  "uptime_seconds": 12.45,
  "model": {
    "status": "loaded",
    "model_path": "E:\\AI Video processing\\models\\best.pt",
    "device": "cpu",
    "num_classes": 3,
    "classes": ["cup", "hand", "phone"]
  },
  "logging": {
    "log_file": "logs/app.log",
    "level": "INFO"
  },
  "request_id": "req_0608438531",
  "timestamp": "2026-08-21T10:36:32.515379+00:00"
}
```

---

### 2. Upload Video & Queue Processing (`POST /video/process`)
Uploads a video file, performs validation, and enqueues a background inference task.

```bash
curl -X POST "http://localhost:8000/video/process?conf=0.25&iou=0.45" \
     -F "file=@sample_video.mp4"
```

**Response (202 Accepted):**
```json
{
  "success": true,
  "job_id": "640f4c75f9d8",
  "status": "processing",
  "filename": "sample_video.mp4",
  "message": "Video uploaded successfully and queued for YOLO processing.",
  "request_id": "req_1195862f44"
}
```

---

### 3. Check Job Status & Live Metrics (`GET /video/status/{job_id}`)
Polls real-time progress and aggregated detection metrics for a job.

```bash
curl -X GET "http://localhost:8000/video/status/640f4c75f9d8"
```

**Response (200 OK):**
```json
{
  "success": true,
  "job_id": "640f4c75f9d8",
  "status": "completed",
  "progress": 100.0,
  "filename": "sample_video.mp4",
  "created_at": "2026-08-21T10:36:33.168398+00:00",
  "started_at": "2026-08-21T10:36:33.176418+00:00",
  "completed_at": "2026-08-21T10:36:40.104109+00:00",
  "error": null,
  "statistics": {
    "total_frames": 25,
    "processed_frames": 25,
    "total_detections": 25,
    "average_fps": 3.61,
    "processing_time_sec": 6.93,
    "class_counts": {
      "cup": 25
    },
    "input_resolution": "320x240",
    "video_duration_sec": 1.25,
    "processing_time": "6.93 sec"
  },
  "request_id": "req_a0fdec5d76"
}
```

---

### 4. Download Processed Video (`GET /video/result/{job_id}`)
Downloads the annotated video file with bounding boxes and telemetry overlay.

```bash
curl -X GET "http://localhost:8000/video/result/640f4c75f9d8" --output processed_video.mp4
```

---

### 5. List All Jobs (`GET /video/jobs`) & Delete Job (`DELETE /video/jobs/{job_id}`)
- `GET /video/jobs` returns all tracked jobs.
- `DELETE /video/jobs/{job_id}` cleans up in-memory records and disk video files.

---

## 🧪 Coding Challenge & Edge-Case Test Suite

To guarantee backend stability under adverse conditions, the project includes an automated test runner (`run_validation_suite.py`) and standard unittests (`tests/test_validation.py`).

### Executing the Validation Suite:
```bash
python run_validation_suite.py
```

### Verified Test Results:

```
================================================================================
📊 TEST SUMMARY RESULTS
================================================================================
Test Scenario                              | Got Status | Expected | Result
--------------------------------------------------------------------------------
Health Check (/health)                     | 200        | 200      | ✅ PASS
Unsupported File Format (.txt)             | 400        | 400      | ✅ PASS
File Too Large (> limit)                   | 413        | 413      | ✅ PASS
Corrupted Video Stream                     | 400        | 400      | ✅ PASS
Empty File Upload (0 bytes)                | 400        | 400      | ✅ PASS
Invalid Confidence Value (conf=2.5)        | 422        | 422      | ✅ PASS
Non-numeric Confidence (conf=string)       | 422        | 422      | ✅ PASS
Non-existent Job ID (/status/invalid)      | 404        | 404      | ✅ PASS
Missing Upload Payload                     | 422        | 422      | ✅ PASS
Valid Video Upload (202 Accepted)          | 202        | 202      | ✅ PASS
Background Inference Completion            | 200        | 200      | ✅ PASS
Video Processing Failure Handled           | 500        | 500      | ✅ PASS
================================================================================
🎉 ALL TEST CASES PASSED (100% SUCCESS RATE)
================================================================================
```

---

## 🚀 Installation & Quickstart

### 1. Clone & Navigate to Repository
```bash
git clone https://github.com/Ekrashzahid123/AI-Video-processing.git
cd AI-Video-processing
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the FastAPI Service
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Interactive API Documentation
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **Health Check**: [http://localhost:8000/health](http://localhost:8000/health)

---

## 📌 Summary of Deliverables
- ✅ Production-ready FastAPI project with modular routing, services, and utilities.
- ✅ Validation code for file format, size limits, and bounded parameters.
- ✅ Global exception handlers with structured JSON envelopes.
- ✅ Rotating contextual logging system with Request ID injection (`logs/app.log`).
- ✅ `/health` status and telemetry endpoint.
- ✅ Automated edge-case challenge testing suite.
- ✅ Complete documentation and sample logs.
