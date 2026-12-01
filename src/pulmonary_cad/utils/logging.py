"""Logging configuration for the ``pulmonary_cad`` package."""

from __future__ import annotations

import logging

PACKAGE_LOGGER_NAME = "pulmonary_cad"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure console logging for ``pulmonary_cad`` idempotently.

    Attaches a single ``StreamHandler`` to the package logger if none is
    currently registered, avoiding duplicate output across repeated notebook
    cell executions while leaving the root logger untouched.
    """
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
        logger.addHandler(handler)
