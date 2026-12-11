"""Logging to the console and to logs/shrag.log."""

import logging

from shrag.config import get_settings


def setup_logging() -> None:
    """Configure logging once, at program start."""
    settings = get_settings()
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(settings.log_dir / "shrag.log", encoding="utf-8"),
        ],
        force=True,
    )
