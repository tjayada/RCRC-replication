import inspect
import logging
import os
from datetime import datetime
from typing import Optional


def setup_logging(log_file_path: Optional[str] = None) -> str:
    """
    Set up logging to both console and file.
    Configures the root logger so all child loggers inherit the handlers.
    """
    # Get the root logger to configure all loggers
    root_logger = logging.getLogger()

    # Remove existing handlers to avoid duplicates
    root_logger.handlers = []

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler
    if log_file_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file_path = f"training_{timestamp}.log"

    # Ensure directory exists
    log_dir = os.path.dirname(log_file_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    file_handler = logging.FileHandler(log_file_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # Set root logger level (child loggers inherit this if not set explicitly)
    root_logger.setLevel(logging.INFO)

    # Log initialization message using a specific logger to show it works
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {os.path.relpath(log_file_path)}")

    return log_file_path


def log_to_file_only(
    message: str, level: int = logging.INFO, logger_name: Optional[str] = None
):
    """
    Log a message only to the file handler, not to the console.
    Useful for detailed logging that shouldn't interrupt progress bars.
    """
    # Automatically detect caller's module if logger_name not provided
    if logger_name is None:
        # Get the calling frame (skip this function and any intermediate wrapper)
        frame = inspect.currentframe()
        try:
            # Go up the stack to find the caller
            caller_frame = frame.f_back
            if caller_frame is not None:
                caller_module = caller_frame.f_globals.get("__name__", __name__)
                logger_name = caller_module
            else:
                logger_name = __name__
        finally:
            del frame  # Avoid reference cycles

    logger = logging.getLogger(logger_name)
    root_logger = logging.getLogger()

    # Temporarily remove console handlers from root logger, log, then restore them
    # Since handlers are on root logger, we need to modify root logger's handlers
    console_handlers = []
    for handler in root_logger.handlers[:]:
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            console_handlers.append(handler)
            root_logger.removeHandler(handler)

    # Log the message (will propagate to root logger and only go to file handler now)
    logger.log(level, message)

    # Restore console handlers to root logger
    for handler in console_handlers:
        root_logger.addHandler(handler)


def logged_write(
    message: str, level: int = logging.INFO, logger_name: Optional[str] = None
):
    """
    Write message to logger. Alias for logging that works with tqdm progress bars.
    """
    # Automatically detect caller's module if logger_name not provided
    if logger_name is None:
        # Get the calling frame (skip this function and any intermediate wrapper)
        frame = inspect.currentframe()
        try:
            # Go up the stack to find the caller
            caller_frame = frame.f_back
            if caller_frame is not None:
                caller_module = caller_frame.f_globals.get("__name__", __name__)
                logger_name = caller_module
            else:
                logger_name = __name__
        finally:
            del frame  # Avoid reference cycles

    logger = logging.getLogger(logger_name)
    if level == logging.INFO:
        logger.info(message)
    elif level == logging.WARNING:
        logger.warning(message)
    elif level == logging.ERROR:
        logger.error(message)
    elif level == logging.DEBUG:
        logger.debug(message)
