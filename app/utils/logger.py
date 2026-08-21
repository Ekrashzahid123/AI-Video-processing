import os
import sys
import logging
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from typing import Optional

# Context variable to track Request ID across async tasks & threads
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "app.log")


class RequestIDFilter(logging.Filter):
    """Injects current request_id from contextvar into every log record."""
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get("-")
        return True


def setup_logger(name: str = "app") -> logging.Logger:
    """
    Configure and return a structured logger with both Console and File handlers.
    Logs are written to `logs/app.log`.
    """
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if setup is called multiple times
    if logger.handlers:
        return logger

    # Log format matching production standards
    log_format = "%(asctime)s | %(levelname)-7s | [%(name)s] | [ReqID: %(request_id)s] | %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(log_format, datefmt=date_format)

    # 1. File Handler (Rotating file up to 10MB, max 5 backups)
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(RequestIDFilter())

    # 2. Console (Stream) Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(RequestIDFilter())

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    return logger


def set_request_id(req_id: str) -> None:
    """Set the active request ID in context."""
    request_id_ctx.set(req_id)


def get_request_id() -> str:
    """Retrieve the current request ID."""
    return request_id_ctx.get("-")


# Default global logger
logger = setup_logger("app")
