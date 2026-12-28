"""Exceptions shared by the extraction methods."""

from __future__ import annotations


class ExtractionError(RuntimeError):
    """The oracle's behaviour could not be explained by the declared model class."""
