import os
import io
import time
import json
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.utils.file_utils import MAX_FILE_SIZE_MB, MAX_FILE_SIZE_BYTES
import app.utils.file_utils as file_utils

client = TestClient(app)


def create_dummy_video(duration_frames: int = 15, width: int = 320, height: int = 240) -> bytes:
    """Create a minimal valid MP4 video in memory."""
    temp_path = "temp_test_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_path, fourcc, 15.0, (width, height))
    
    for i in range(duration_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame, (30 + i * 5, 30), (120 + i * 5, 120), (0, 255, 0), -1)
        cv2.putText(frame, f"F:{i}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out.write(frame)
        
    out.release()
    
    with open(temp_path, "rb") as f:
        data = f.read()
    if os.path.exists(temp_path):
        os.remove(temp_path)
    return data


class TestAPIValidationAndErrorHandling(unittest.TestCase):

    def test_health_check(self):
        """Test 1: /health endpoint returns API and model status."""
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["api_status"], "healthy")
        self.assertEqual(data["version"], "1.0.0")
        self.assertIn("model", data)
        self.assertEqual(data["model"]["status"], "loaded")
        self.assertTrue(data["request_id"].startswith("req_"))

    def test_unsupported_file_format(self):
        """Test 2: Unsupported file format returns 400 Bad Request."""
        text_content = b"This is a plain text file, not a video."
        files = {"file": ("document.txt", text_content, "text/plain")}
        response = client.post("/video/process", files=files)
        
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"], "Unsupported video format")
        self.assertEqual(data["error_code"], "UNSUPPORTED_FORMAT")
        self.assertTrue(data["request_id"].startswith("req_"))

    def test_large_file_size_validation(self):
        """Test 3: File exceeding max allowed size returns 413 Payload Too Large."""
        original_max = file_utils.MAX_FILE_SIZE_BYTES
        file_utils.MAX_FILE_SIZE_BYTES = 1024  # 1 KB
        try:
            large_content = b"A" * 5000  # 5KB > 1KB limit
            files = {"file": ("large_video.mp4", large_content, "video/mp4")}
            response = client.post("/video/process", files=files)
            
            self.assertEqual(response.status_code, 413)
            data = response.json()
            self.assertFalse(data["success"])
            self.assertEqual(data["error"], "File size exceeds limit")
            self.assertEqual(data["error_code"], "FILE_TOO_LARGE")
            self.assertTrue(data["request_id"].startswith("req_"))
        finally:
            file_utils.MAX_FILE_SIZE_BYTES = original_max

    def test_corrupted_video_file(self):
        """Test 4: Corrupted video file returns 400 Bad Request."""
        corrupted_data = b"NOT_A_VALID_MP4_HEADER_CORRUPTED_STREAM_DATA_xyz123"
        files = {"file": ("corrupted.mp4", corrupted_data, "video/mp4")}
        response = client.post("/video/process", files=files)
        
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"], "Corrupted video file")
        self.assertEqual(data["error_code"], "CORRUPTED_VIDEO")
        self.assertTrue(data["request_id"].startswith("req_"))

    def test_empty_file_upload(self):
        """Test 5: Empty 0-byte file returns 400 Bad Request."""
        empty_content = b""
        files = {"file": ("empty.mp4", empty_content, "video/mp4")}
        response = client.post("/video/process", files=files)
        
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"], "Empty file")
        self.assertEqual(data["error_code"], "EMPTY_PAYLOAD")

    def test_invalid_confidence_high(self):
        """Test 6: Confidence > 1.0 returns 422 Unprocessable Entity."""
        video_bytes = create_dummy_video(5)
        files = {"file": ("valid.mp4", video_bytes, "video/mp4")}
        response = client.post("/video/process?conf=1.5", files=files)
        
        self.assertEqual(response.status_code, 422)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"], "Validation error")

    def test_invalid_confidence_low(self):
        """Test 7: Confidence < 0.01 returns 422 Unprocessable Entity."""
        video_bytes = create_dummy_video(5)
        files = {"file": ("valid.mp4", video_bytes, "video/mp4")}
        response = client.post("/video/process?conf=-0.2", files=files)
        
        self.assertEqual(response.status_code, 422)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"], "Validation error")

    def test_non_numeric_confidence(self):
        """Test 8: Non-numeric confidence returns 422 Unprocessable Entity."""
        video_bytes = create_dummy_video(5)
        files = {"file": ("valid.mp4", video_bytes, "video/mp4")}
        response = client.post("/video/process?conf=high_confidence", files=files)
        
        self.assertEqual(response.status_code, 422)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"], "Validation error")

    def test_invalid_job_id(self):
        """Test 9: Non-existent Job ID returns 404 Not Found."""
        response = client.get("/video/status/non_existent_job_12345")
        self.assertEqual(response.status_code, 404)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"], "Job not found")
        self.assertEqual(data["error_code"], "JOB_NOT_FOUND")

    def test_missing_payload(self):
        """Test 10: Missing body in POST /video/process returns 422."""
        response = client.post("/video/process")
        self.assertEqual(response.status_code, 422)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["error"], "Validation error")

    def test_valid_video_processing_lifecycle(self):
        """Test 11: Valid video upload and asynchronous job registration."""
        video_bytes = create_dummy_video(10)
        files = {"file": ("sample_test.mp4", video_bytes, "video/mp4")}
        
        upload_res = client.post("/video/process?conf=0.25", files=files)
        self.assertEqual(upload_res.status_code, 202)
        data = upload_res.json()
        self.assertTrue(data["success"])
        self.assertIn("job_id", data)
        job_id = data["job_id"]
        
        status_res = client.get(f"/video/status/{job_id}")
        self.assertEqual(status_res.status_code, 200)
        status_data = status_res.json()
        self.assertEqual(status_data["job_id"], job_id)
        self.assertIn(status_data["status"], ("queued", "processing", "completed"))


if __name__ == "__main__":
    unittest.main()
