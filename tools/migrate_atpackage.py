"""Migrate an atpackage file (``.at.gpkg``) from an older format version.

Usage::

    uv run python tools/migrate_atpackage.py OLD.at.gpkg NEW.at.gpkg
    uv run python tools/migrate_atpackage.py block.at.gpkg block.at.gpkg --overwrite

The rows of the old file are read as they are stored, changed step by step
from the file's format version to the current one (see ``STEPS``), and written
to a new file with the current writer: every table is checked again, and the
GIS layers, constraints and metadata are rebuilt. The input file is never
changed, unless it is also the output (``--overwrite``); the new file is moved
into place only when complete.

Format history:

* 0.2 -> 0.3: ``gcp_projections.tie_point_index`` renamed ``gcp_index``.
* 0.3 -> 0.4: ``gcps.position`` may be NULL (no change to the data).
* 0.4 -> 0.5: ``METASHAPE`` cameras: 13 parameters (f, cx, cy, b1, b2,
  k1..k4, p1..p4) -> 11 (f, cx, cy, k1..k4, p1, p2, b1, b2). Non-zero p3 or
  p4 can't be stored and stop the migration.
* 0.5 -> 0.6: cameras store ``model_name``, ``parameter_count`` and
  ``parameter_description`` (filled from the model). A ``CUSTOM`` camera
  can't be migrated: 0.5 stored neither its name nor its parameter names.
  A GCP may be measured at most once per image.
* 0.6 -> 0.7: ``gcps`` / ``gcp_projections`` renamed ``markers`` /
  ``marker_projections``, ``gcp_index`` renamed ``marker_index`` (new marker
  type ``IMAGE_ONLY``; existing markers keep their type).

Pose and pixel conventions and the encoding of vectors (little-endian float64
blobs) are the same in all these versions.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from atpackage.io.atpackage import write_atpackage
from atpackage.schema.enums import CUSTOM_MODEL_KEY, CameraDistortionModelType
from atpackage.schema.geopackage import APPLICATION_ID, read_spatial_ref_sys
from atpackage.schema.tables import (
    DATA_TABLES,
    FLOAT64_BLOB_DTYPE,
    FORMAT_VERSION,
    METADATA,
    RESERVED_METADATA_PREFIX,
    MetadataKey,
    decode,
)

# Rows of a file as stored: table -> column -> SQLite values (in row order).
type RawTables = dict[str, dict[str, list[Any]]]


class MigrationError(ValueError):
    """The file can't be migrated (or isn't an atpackage file)."""


# --- steps --------------------------------------------------------------------


def _rename_column(raw: RawTables, table: str, old: str, new: str) -> None:
    if table in raw and old in raw[table]:
        raw[table][new] = raw[table].pop(old)


def _rename_table(raw: RawTables, old: str, new: str) -> None:
    if old in raw:
        raw[new] = raw.pop(old)


def _v0_2_to_v0_3(raw: RawTables) -> None:
    _rename_column(raw, "gcp_projections", "tie_point_index", "gcp_index")


def _v0_3_to_v0_4(raw: RawTables) -> None:
    """Only a constraint was relaxed."""


# Position of each 0.5 METASHAPE parameter in the 0.4 parameters
# (0.4: f, cx, cy, b1, b2, k1, k2, k3, k4, p1, p2, p3, p4).
_METASHAPE_V0_4_ORDER = [0, 1, 2, 5, 6, 7, 8, 9, 10, 3, 4]


def _v0_4_to_v0_5(raw: RawTables) -> None:
    cameras = raw.get("cameras")
    if not cameras:
        return
    metashape = CameraDistortionModelType.METASHAPE.value.key
    for row, key in enumerate(cameras["model"]):
        if key != metashape:
            continue
        old = np.frombuffer(cameras["parameters"][row], dtype=FLOAT64_BLOB_DTYPE)
        if len(old) != 13:
            raise MigrationError(
                f"cameras row {row}: a 0.4 METASHAPE camera has 13 parameters, "
                f"not {len(old)}"
            )
        if old[11] or old[12]:
            raise MigrationError(
                f"cameras row {row} ({cameras['name'][row]!r}): p3 = {old[11]}, "
                f"p4 = {old[12]}; the METASHAPE model has no place for them "
                "since format 0.5 (set them to zero in the source and export again)"
            )
        new = old[_METASHAPE_V0_4_ORDER]
        cameras["parameters"][row] = new.astype(FLOAT64_BLOB_DTYPE).tobytes()


def _v0_5_to_v0_6(raw: RawTables) -> None:
    cameras = raw.get("cameras")
    if not cameras:
        return
    custom = [row for row, key in enumerate(cameras["model"])
              if key == CUSTOM_MODEL_KEY]
    if custom:
        raise MigrationError(
            f"cameras rows {custom} use the CUSTOM model, whose name and "
            "parameter names format 0.5 didn't store; export them again"
        )
    # model_name, parameter_count and parameter_description are filled from
    # the model by the writer's checks when they're missing.


def _v0_6_to_v0_7(raw: RawTables) -> None:
    _rename_table(raw, "gcps", "markers")
    _rename_table(raw, "gcp_projections", "marker_projections")
    _rename_column(raw, "marker_projections", "gcp_index", "marker_index")


# Version -> (next version, the step to it).
STEPS: dict[str, tuple[str, Callable[[RawTables], None]]] = {
    "0.2": ("0.3", _v0_2_to_v0_3),
    "0.3": ("0.4", _v0_3_to_v0_4),
    "0.4": ("0.5", _v0_4_to_v0_5),
    "0.5": ("0.6", _v0_5_to_v0_6),
    "0.6": ("0.7", _v0_6_to_v0_7),
}


def migrate_raw(raw: RawTables, version: str) -> list[str]:
    """Apply the steps from ``version`` to the current one; the versions passed."""
    path = [version]
    while version != FORMAT_VERSION:
        if version not in STEPS:
            raise MigrationError(
                f"no migration from format version {version} "
                f"(this atpackage writes {FORMAT_VERSION})"
            )
        version, step = STEPS[version]
        step(raw)
        path.append(version)
    return path


# --- reading and writing ------------------------------------------------------


def read_raw(con: sqlite3.Connection) -> tuple[RawTables, dict[str, str]]:
    """Every table of the file as stored, and the metadata key -> value."""
    names = [
        row[0]
        for row in con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
            " AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'gpkg_%'"
            " AND name NOT LIKE 'rtree_%'"
        )
    ]
    raw: RawTables = {}
    for name in names:
        cursor = con.execute(f'SELECT * FROM "{name}" ORDER BY rowid')
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchall()
        raw[name] = {
            column: [row[i] for row in rows] for i, column in enumerate(columns)
        }
    metadata = raw.pop(METADATA.name, {"key": [], "value": []})
    return raw, dict(zip(metadata["key"], metadata["value"], strict=True))


def to_tables(raw: RawTables) -> dict[str, dict[str, np.ndarray]]:
    """Current data tables from migrated raw rows (GIS layers are dropped)."""
    tables = {}
    for table in DATA_TABLES:
        stored = raw.get(table.name)
        if stored is None:
            continue
        unknown = set(stored) - set(table.by_name)
        if unknown:
            raise MigrationError(
                f"{table.name}: columns {sorted(unknown)} are not in format "
                f"{FORMAT_VERSION}"
            )
        tables[table.name] = {
            name: decode(table.by_name[name], values)
            for name, values in stored.items()
        }
    return tables


def migrate(source: Path, target: Path, *, overwrite: bool = False) -> list[str]:
    """Write ``source`` in the current format to ``target``; the versions passed."""
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass --overwrite to replace it")
    uri = source.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        (application_id,) = con.execute("PRAGMA application_id").fetchone()
        if application_id != APPLICATION_ID:
            raise MigrationError(f"{source} is not an atpackage file")
        raw, metadata = read_raw(con)
        version = metadata.get(str(MetadataKey.FORMAT_VERSION))
        if version is None:
            raise MigrationError(f"{source}: no {MetadataKey.FORMAT_VERSION}")
        srs_id = metadata.get(str(MetadataKey.SRS_ID))
        if srs_id is None:
            raise MigrationError(f"{source}: no {MetadataKey.SRS_ID}")
        crs = read_spatial_ref_sys(con, int(srs_id))
        if crs is None:
            raise MigrationError(f"{source}: srs_id {srs_id} is not in the file")
    versions = migrate_raw(raw, version)
    user_metadata = {
        key: value
        for key, value in metadata.items()
        if not key.startswith(RESERVED_METADATA_PREFIX)
    }
    write_atpackage(
        target, to_tables(raw), user_metadata, crs, overwrite=overwrite
    )
    return versions


# --- command line -------------------------------------------------------------


class CliArguments(argparse.Namespace):
    input_file: Path
    output_file: Path
    overwrite: bool


def parse_cli_arguments(argv: list[str] | None = None) -> CliArguments:
    parser = argparse.ArgumentParser(
        description="Migrate an atpackage file (.at.gpkg) from an older format "
                    f"version to the current one ({FORMAT_VERSION}).",
    )
    parser.add_argument("input_file", type=Path,
                        help="atpackage file in an older format")
    parser.add_argument("output_file", type=Path,
                        help="new atpackage file (.at.gpkg); may be the input "
                             "file with --overwrite")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the output file if it exists")
    return parser.parse_args(argv, namespace=CliArguments())


def main(argv: list[str] | None = None) -> int:
    args = parse_cli_arguments(argv)
    try:
        versions = migrate(args.input_file, args.output_file,
                           overwrite=args.overwrite)
    except (MigrationError, FileExistsError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if len(versions) == 1:
        print(f"{args.input_file} is already format {FORMAT_VERSION}; "
              f"rewritten to {args.output_file}")
    else:
        print(f"{args.input_file}: format {' -> '.join(versions)}, "
              f"written to {args.output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
