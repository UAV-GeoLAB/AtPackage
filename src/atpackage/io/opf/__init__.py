"""Pix4D Open Photogrammetry Format (OPF): reading a project's calibration.

See :func:`read_opf` for what is read and the conventions applied.
"""

from .read import PROJECT_EXTENSION, read_opf

__all__ = ["PROJECT_EXTENSION", "read_opf"]
