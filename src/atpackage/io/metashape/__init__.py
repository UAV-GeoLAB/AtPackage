"""Agisoft Metashape projects: reading a chunk through the Metashape Python API.

See :func:`read_chunk` for what is read and the conventions applied.
"""

from .read import (
    GEOID_EXTENSIONS,
    OUTPUT_CRS,
    read_chunk,
    read_metashape,
    register_geoids,
)

__all__ = [
    "GEOID_EXTENSIONS",
    "OUTPUT_CRS",
    "read_chunk",
    "read_metashape",
    "register_geoids",
]
