import os
import sys
import time
import json
import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.utils.file_utils import MAX_FILE_SIZE_MB, MAX_FILE_SIZE_BYTES
import app.utils.file_utils as file_utils

client = TestClient(app)

def create_synthetic_video(frames=20, width=320, height=240, filename="synthetic_test.mp4"):
    """Create a temporary video file for testing."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, 20.0, (width, height))
    for i in range(frames):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.circle(img, (50 + i * 8, 100), 25, (0, 255, 255), -1)
        cv2.putText(img, f"Frame {i+1}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        out.write(img)
    out.release()
    with open(filename, "rb") as f:
        data = f.read()
    if os.path.exists(filename):
        os.remove(filename)
    return data


def run_all_challenges():
    print("=" * 80)
    print("🧪 DAY-43: PRODUCTION-READY AI API VALIDATION & ERROR HANDLING TEST SUITE")
    print("=" * 80)

    results = []

    # Scenario 1: Health Check Endpoint
    print("\n[Test 1] Testing /health endpoint...")
    res = client.get("/health")
    status_ok = res.status_code == 200 and res.json().get("api_status") == "healthy"
    results.append(("Health Check (/health)", res.status_code, 200, status_ok, res.json()))
    print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")

    # Scenario 2: Unsupported File Format (.txt / .pdf)
    print("\n[Test 2] Testing Unsupported File Format (.txt)...")
    res = client.post("/video/process", files={"file": ("notes.txt", b"plain text data", "text/plain")})
    status_ok = res.status_code == 400 and res.json().get("error_code") == "UNSUPPORTED_FORMAT"
    results.append(("Unsupported File Format (.txt)", res.status_code, 400, status_ok, res.json()))
    print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")

    # Scenario 3: Very Large File (> Limit)
    print("\n[Test 3] Testing File Exceeding Max Size Limit...")
    original_max = file_utils.MAX_FILE_SIZE_BYTES
    file_utils.MAX_FILE_SIZE_BYTES = 5000  # Set limit to 5KB for test
    try:
        large_data = b"X" * 15000  # 15KB
        res = client.post("/video/process", files={"file": ("giant_video.mp4", large_data, "video/mp4")})
        status_ok = res.status_code == 413 and res.json().get("error_code") == "FILE_TOO_LARGE"
        results.append(("File Too Large (> limit)", res.status_code, 413, status_ok, res.json()))
        print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")
    finally:
        file_utils.MAX_FILE_SIZE_BYTES = original_max

    # Scenario 4: Corrupted Video File (.mp4 extension with garbage payload)
    print("\n[Test 4] Testing Corrupted Video File...")
    res = client.post("/video/process", files={"file": ("corrupted.mp4", b"NOT_A_VALID_MP4_HEADER_GARBAGE", "video/mp4")})
    status_ok = res.status_code == 400 and res.json().get("error_code") == "CORRUPTED_VIDEO"
    results.append(("Corrupted Video Stream", res.status_code, 400, status_ok, res.json()))
    print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")

    # Scenario 5: Empty File Upload (0 bytes)
    print("\n[Test 5] Testing Empty File Upload (0 Bytes)...")
    res = client.post("/video/process", files={"file": ("empty.mp4", b"", "video/mp4")})
    status_ok = res.status_code == 400 and res.json().get("error_code") == "EMPTY_PAYLOAD"
    results.append(("Empty File Upload (0 bytes)", res.status_code, 400, status_ok, res.json()))
    print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")

    # Scenario 6: Invalid Confidence Threshold (> 1.0)
    print("\n[Test 6] Testing Invalid Confidence Value (> 1.0)...")
    synthetic_vid = create_synthetic_video(10)
    res = client.post("/video/process?conf=2.5", files={"file": ("test.mp4", synthetic_vid, "video/mp4")})
    status_ok = res.status_code == 422 and res.json().get("error_code") == "REQUEST_VALIDATION_ERROR"
    results.append(("Invalid Confidence Value (conf=2.5)", res.status_code, 422, status_ok, res.json()))
    print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")

    # Scenario 7: Non-numeric Confidence Parameter
    print("\n[Test 7] Testing Non-numeric Confidence Value (conf=super_high)...")
    res = client.post("/video/process?conf=super_high", files={"file": ("test.mp4", synthetic_vid, "video/mp4")})
    status_ok = res.status_code == 422 and res.json().get("error_code") == "REQUEST_VALIDATION_ERROR"
    results.append(("Non-numeric Confidence (conf=string)", res.status_code, 422, status_ok, res.json()))
    print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")

    # Scenario 8: Non-existent Job ID
    print("\n[Test 8] Testing Non-existent Job ID Status Request...")
    res = client.get("/video/status/invalid_job_999999")
    status_ok = res.status_code == 404 and res.json().get("error_code") == "JOB_NOT_FOUND"
    results.append(("Non-existent Job ID (/status/invalid)", res.status_code, 404, status_ok, res.json()))
    print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")

    # Scenario 9: Missing Request Payload
    print("\n[Test 9] Testing Missing Payload on POST /video/process...")
    res = client.post("/video/process")
    status_ok = res.status_code == 422
    results.append(("Missing Upload Payload", res.status_code, 422, status_ok, res.json()))
    print(f"Status: {res.status_code} | Response: {json.dumps(res.json(), indent=2)}")

    # Scenario 10: Valid Video Upload & Asynchronous Inference Lifecycle
    print("\n[Test 10] Testing Valid Video Upload & Asynchronous Inference...")
    synthetic_valid = create_synthetic_video(25)
    upload_res = client.post("/video/process?conf=0.25&iou=0.45", files={"file": ("sample_test_video.mp4", synthetic_valid, "video/mp4")})
    upload_data = upload_res.json()
    job_id = upload_data.get("job_id")
    status_ok = upload_res.status_code == 202 and upload_data.get("success") is True and job_id is not None
    results.append(("Valid Video Upload (202 Accepted)", upload_res.status_code, 202, status_ok, upload_data))
    print(f"Upload Status: {upload_res.status_code} | Job ID: {job_id}")

    # Poll until job completes
    print(f"Polling job status for '{job_id}'...")
    max_wait = 20
    start = time.time()
    final_status = {}
    while time.time() - start < max_wait:
        poll_res = client.get(f"/video/status/{job_id}")
        final_status = poll_res.json()
        if final_status.get("status") in ("completed", "failed"):
            break
        time.sleep(0.5)

    lifecycle_ok = final_status.get("status") == "completed" and final_status.get("progress") == 100
    results.append(("Background Inference Completion", 200, 200, lifecycle_ok, final_status))
    print(f"Final Job Status: {json.dumps(final_status, indent=2)}")

    # Scenario 11: Video Processing Failure Simulation
    print("\n[Test 11] Testing Background Video Processing Failure Handling & Logging...")
    from app.services.video_processor import process_video_task
    from app.services.job_manager import job_manager
    fail_job_id = "fail_test_job_123"
    job_manager.create_job(
        job_id=fail_job_id,
        filename="nonexistent_video.mp4",
        input_path="uploads/nonexistent_file_path_12345.mp4",
        output_path="outputs/nonexistent_output.mp4"
    )
    process_video_task(job_id=fail_job_id, request_id="req_fail_simulation")
    fail_job = job_manager.get_job(fail_job_id)
    failed_ok = fail_job.get("status") == "failed" and fail_job.get("error") is not None
    results.append(("Video Processing Failure Handled", 500, 500, failed_ok, fail_job))
    print(f"Failed Job Record: {json.dumps(fail_job, indent=2)}")

    # Summary Table
    print("\n" + "=" * 80)
    print("📊 TEST SUMMARY RESULTS")
    print("=" * 80)
    print(f"{'Test Scenario':<42} | {'Got Status':<10} | {'Expected':<8} | {'Result':<6}")
    print("-" * 80)
    all_passed = True
    for name, got, exp, passed, _ in results:
        res_str = "✅ PASS" if passed else "❌ FAIL"
        if not passed:
            all_passed = False
        print(f"{name:<42} | {got:<10} | {exp:<8} | {res_str:<6}")
    print("=" * 80)
    
    if all_passed:
        print("🎉 ALL 10 TEST CASES PASSED SUCCESSFULLY!")
    else:
        print("⚠️ SOME TEST CASES FAILED.")
    print("=" * 80)

    # Inspect logs
    print("\n📜 Inspecting generated logs in 'logs/app.log':")
    log_path = os.path.join("logs", "app.log")
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        print(f"Total log lines recorded: {len(lines)}")
        print("\nLast 25 log entries:")
        print("".join(lines[-25:]))
    else:
        print("Warning: logs/app.log not found.")

    return all_passed


if __name__ == "__main__":
    success = run_all_challenges()
    sys.exit(0 if success else 1)
