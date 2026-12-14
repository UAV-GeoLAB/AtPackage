from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..schema.geopackage import UNDEFINED_CARTESIAN, SpatialRefSys
from ..schema.tables import Columns, Table


@dataclass(frozen=True)
class PackageData:
    """Format-independent contents of a package, as produced by readers.

    ``tables`` maps data table names (``"cameras"``, ``"images"``, ...) to
    in-memory tables (column name -> array, see :mod:`atpackage.schema.tables`).
    ``metadata`` holds only user keys. ``crs`` is the block CRS of world X, Y,
    Z (see :mod:`atpackage.crs`).
    """

    tables: dict[str, Columns]
    metadata: dict[str, str] = field(default_factory=dict)
    crs: SpatialRefSys = UNDEFINED_CARTESIAN


def projection_columns(
    table: Table, image_index: np.ndarray, point_index: np.ndarray, pixels: np.ndarray
) -> dict[str, np.ndarray]:
    """Columns of a projections table (``point_index`` of its own point table)."""
    return {
        "image_index": np.asarray(image_index, dtype=np.int64).reshape(-1),
        # tie_point_index, or marker_index for marker_projections
        table.columns[1].name: np.asarray(point_index, dtype=np.int64).reshape(-1),
        "position": np.asarray(pixels, dtype=np.float64).reshape(-1, 2),
    }
