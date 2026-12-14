from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

from ...schema.geopackage import UNDEFINED_CARTESIAN, SpatialRefSys
from ...schema.tables import DATA_TABLES, IMAGES, MARKERS, METADATA, create_all
from ...schema.validation import validate_metadata, validate_package
from ._gis import write_gis_images, write_gis_markers

FILE_EXTENSION = ".at.gpkg"


def write_atpackage(
    path: str | os.PathLike[str],
    tables: Mapping[str, Mapping[str, Any]],
    metadata: Mapping[str, str] | None = None,
    crs: SpatialRefSys = UNDEFINED_CARTESIAN,
    *,
    overwrite: bool = False,
) -> None:
    """Write the package tables to a new ``.at.gpkg`` file.

    ``tables`` maps data table names to tables (column name -> values, see
    :mod:`atpackage.schema.tables`); missing tables are written empty. They
    are validated first, references between tables included. ``metadata``
    holds user keys; the reserved keys (format version, CRS) are added here.
    ``crs`` is the block CRS of world X, Y, Z. The file is built next to
    ``path`` and moved into place only when complete, so a failed write never
    leaves a half-written package behind.
    """
    path = Path(path)
    if not path.name.endswith(FILE_EXTENSION):
        raise ValueError(f"{path}: atpackage files must end with {FILE_EXTENSION}")
    columns = validate_package(tables)
    user_metadata = validate_metadata(metadata)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")

    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        with closing(sqlite3.connect(tmp)) as con:
            create_all(con, crs)
            for table in DATA_TABLES:
                table.write(con, columns[table.name])
            METADATA.write(
                con,
                {
                    "key": list(user_metadata),
                    "value": list(user_metadata.values()),
                },
            )
            write_gis_images(con, columns[IMAGES.name], crs)
            write_gis_markers(con, columns[MARKERS.name], crs)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
