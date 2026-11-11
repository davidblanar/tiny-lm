"""Shared logger factory.

Usage (module, class or notebook):

    from src.logger import get_logger

    logger = get_logger(__name__)            # in a module
    self.logger = get_logger(type(self).__name__)  # per class
    logger = get_logger("training", log_file="run-01.log")  # notebook / run

Logs go to stdout (so they show up in notebook cell outputs) and to a file
under <project root>/data/logs/.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

# Resolve relative to this file so it works no matter the cwd (e.g. notebooks/).
LOG_DIR = Path(__file__).resolve().parent.parent / "data" / "logs"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: int | str = logging.INFO,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Return a logger that writes to stdout and to data/logs/.

    Args:
        name: Logger name, typically ``__name__`` or a class name.
        level: Logging level (e.g. ``logging.DEBUG`` or ``"DEBUG"``).
        log_file: File name (relative to data/logs/) or absolute path.
            Defaults to ``<YYYY-MM-DD>.log``, shared by all loggers that day.

    Calling this again with the same name (e.g. re-running a notebook cell)
    replaces the existing handlers instead of stacking duplicates.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # Don't pass records up to the root logger, otherwise they may print twice.
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is None:
        log_file = f"{datetime.now():%Y-%m-%d}.log"
    log_path = Path(log_file)
    if not log_path.is_absolute():
        log_path = LOG_DIR / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
