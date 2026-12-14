from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from ...schema.geopackage import APPLICATION_ID, SpatialRefSys, read_spatial_ref_sys
from ...schema.tables import (
    DATA_TABLES,
    FORMAT_VERSION,
    GIS_IMAGES,
    METADATA,
    RESERVED_METADATA_PREFIX,
    TABLES,
    MetadataKey,
)
from .._package_data import PackageData


def read_atpackage(path: str | os.PathLike[str]) -> PackageData:
    """Read the package tables and CRSs from an atpackage file.

    The GIS layers are derived data and are not read back. Reserved metadata
    keys are interpreted and left out of the returned metadata.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        _check_atpackage(con, path)
        tables = {table.name: table.read(con) for table in DATA_TABLES}
        metadata = METADATA.read(con)
        pairs = zip(metadata["key"].tolist(), metadata["value"].tolist(), strict=True)
        user, reserved = {}, {}
        for key, value in pairs:
            is_reserved = key.startswith(RESERVED_METADATA_PREFIX)
            (reserved if is_reserved else user)[key] = value
        crs = _crs(con, reserved, path)
    return PackageData(tables, user, crs)


def _check_atpackage(con: sqlite3.Connection, path: Path) -> None:
    try:
        (application_id,) = con.execute("PRAGMA application_id").fetchone()
    except sqlite3.DatabaseError as error:
        raise ValueError(f"{path} is not an atpackage file: {error}") from error
    if application_id != APPLICATION_ID:
        raise ValueError(f"{path} is not an atpackage file (not a GeoPackage)")
    # Before the tables: an older version has other table names.
    _check_version(con, path)
    present = {row[0] for row in con.execute("SELECT name FROM sqlite_master")}
    missing = [t.name for t in (*TABLES, GIS_IMAGES) if t.name not in present]
    if missing:
        raise ValueError(f"{path} is not an atpackage file (missing {missing})")


def _check_version(con: sqlite3.Connection, path: Path) -> None:
    """Checked before the tables are read: their columns depend on it."""
    try:
        row = con.execute(
            f"SELECT value FROM {METADATA.name} WHERE key = ?",
            (str(MetadataKey.FORMAT_VERSION),),
        ).fetchone()
    except sqlite3.OperationalError as error:  # no metadata table
        raise ValueError(
            f"{path} is not an atpackage file (missing {[METADATA.name]})"
        ) from error
    if row is None:
        raise ValueError(f"{path}: no {MetadataKey.FORMAT_VERSION} in metadata")
    if row[0] != FORMAT_VERSION:
        raise ValueError(
            f"{path}: format version {row[0]} is not supported "
            f"(this atpackage reads {FORMAT_VERSION}; an older file can be "
            "converted with tools/migrate_atpackage.py)"
        )


def _crs(
    con: sqlite3.Connection, reserved: dict[str, str], path: Path
) -> SpatialRefSys:
    key = MetadataKey.SRS_ID
    if key not in reserved:
        raise ValueError(f"{path}: no {key} in metadata")
    srs = read_spatial_ref_sys(con, int(reserved[key]))
    if srs is None:
        raise ValueError(
            f"{path}: {key} = {reserved[key]} is not in gpkg_spatial_ref_sys"
        )
    return srs
