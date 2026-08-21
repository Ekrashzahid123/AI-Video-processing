from typing import Optional, Any, Dict


class APIException(Exception):
    """Base API Exception for structured error handling."""
    def __init__(
        self,
        status_code: int = 400,
        error: str = "Bad Request",
        detail: Optional[str] = None,
        error_code: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None
    ):
        self.status_code = status_code
        self.error = error
        self.detail = detail or error
        self.error_code = error_code or "API_ERROR"
        self.extra = extra or {}
        super().__init__(self.detail)


class UnsupportedVideoFormatException(APIException):
    """Raised when an uploaded file extension/MIME is not an allowed video format."""
    def __init__(
        self,
        detail: str = "Unsupported video format. Allowed formats: .mp4, .avi, .mov, .mkv, .webm, .m4v",
        filename: Optional[str] = None
    ):
        super().__init__(
            status_code=400,
            error="Unsupported video format",
            detail=detail,
            error_code="UNSUPPORTED_FORMAT",
            extra={"filename": filename} if filename else None
        )


class FileTooLargeException(APIException):
    """Raised when uploaded file exceeds the maximum allowed payload size."""
    def __init__(
        self,
        detail: str = "File exceeds the maximum allowed size limit.",
        max_size_mb: Optional[int] = None,
        received_size_mb: Optional[float] = None
    ):
        extra = {}
        if max_size_mb:
            extra["max_allowed_mb"] = max_size_mb
        if received_size_mb:
            extra["received_mb"] = round(received_size_mb, 2)
        super().__init__(
            status_code=413,
            error="File size exceeds limit",
            detail=detail,
            error_code="FILE_TOO_LARGE",
            extra=extra
        )


class CorruptedVideoException(APIException):
    """Raised when video container is broken or initial frames cannot be decoded."""
    def __init__(
        self,
        detail: str = "Invalid or corrupted video file. Unable to decode video stream.",
        filename: Optional[str] = None
    ):
        super().__init__(
            status_code=400,
            error="Corrupted video file",
            detail=detail,
            error_code="CORRUPTED_VIDEO",
            extra={"filename": filename} if filename else None
        )


class EmptyFileException(APIException):
    """Raised when uploaded payload is 0 bytes or missing."""
    def __init__(
        self,
        detail: str = "Uploaded file is empty (0 bytes)."
    ):
        super().__init__(
            status_code=400,
            error="Empty file",
            detail=detail,
            error_code="EMPTY_PAYLOAD"
        )


class JobNotFoundException(APIException):
    """Raised when the requested job_id does not exist."""
    def __init__(self, job_id: str):
        super().__init__(
            status_code=404,
            error="Job not found",
            detail=f"Video processing job with ID '{job_id}' was not found.",
            error_code="JOB_NOT_FOUND",
            extra={"job_id": job_id}
        )


class InvalidParameterException(APIException):
    """Raised when request query/form parameter validation fails."""
    def __init__(self, param_name: str, detail: str):
        super().__init__(
            status_code=422,
            error="Invalid parameter",
            detail=detail,
            error_code="INVALID_PARAMETER",
            extra={"parameter": param_name}
        )
