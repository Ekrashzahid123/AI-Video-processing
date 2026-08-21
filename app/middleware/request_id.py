import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.utils.logger import set_request_id, setup_logger

logger = setup_logger("api.middleware")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """
    Middleware that:
    1. Extracts or assigns a unique Request ID (`req_<hex>`).
    2. Stores the Request ID in the logger ContextVar and request state.
    3. Adds `X-Request-ID` and `X-Process-Time` to response headers.
    4. Logs incoming request and outgoing response status.
    """
    async def dispatch(self, request: Request, call_next):
        # Generate or reuse Request ID
        req_id = request.headers.get("X-Request-ID")
        if not req_id:
            req_id = f"req_{uuid.uuid4().hex[:10]}"
        
        # Bind into logging context
        set_request_id(req_id)
        request.state.request_id = req_id

        start_time = time.time()
        client_ip = request.client.host if request.client else "unknown"
        
        logger.info(f"Incoming request: {request.method} {request.url.path} from {client_ip}")

        try:
            response: Response = await call_next(request)
        except Exception as e:
            process_time = time.time() - start_time
            logger.error(f"Request failed with unhandled error: {str(e)} (took {process_time*1000:.1f}ms)")
            raise e

        process_time = time.time() - start_time
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time"] = f"{process_time:.4f}s"
        
        logger.info(f"Completed request: {request.method} {request.url.path} -> {response.status_code} ({process_time*1000:.1f}ms)")
        return response
