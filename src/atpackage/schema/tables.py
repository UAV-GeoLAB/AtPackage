"""Table definitions for the atpackage SQLite format.

Every table is described once, as a sequence of :class:`Col` specs. From that
single description we derive:

* the ``CREATE TABLE`` statement (with ``NOT NULL`` and ``CHECK`` constraints,
  so the file stays valid even when edited outside this package),
* the in-memory representation of each column as a numpy array (see
  :class:`Kind`), and the codecs between it and SQLite values,
* the checks of :mod:`atpackage.schema.validation`.

The file is an OGC GeoPackage (see :mod:`.geopackage`). The package's data
tables are ``STRICT`` SQLite tables that GeoPackage leaves unregistered; the
GIS tables are GeoPackage feature tables, registered in ``gpkg_contents``.

In memory, a table is a dict of column name -> numpy array, all of the same
length (see :data:`Columns`):

=========  ==============================================  ===================
kind       array                                           NULL
=========  ==============================================  ===================
INT        numpy integer dtype of the column (``uint8``)   masked (``np.ma``)
REAL       ``float64``                                     NaN
TEXT       ``object`` array of ``str``                     ``None``
TIMESTAMP  ``datetime64[us]``, naive UTC                   NaT
VECTOR     ``float64`` of shape ``(N, *shape)``            all-NaN row
RAGGED     ``object`` array of 1-D ``float64`` arrays      (never NULL)
POINT_Z    ``object`` array of GeoPackage geometry bytes   (never NULL)
=========  ==============================================  ===================

Nullable integer columns are ``numpy.ma.MaskedArray``\\ s with a full mask.
SQLite ``INTEGER`` is signed 64-bit, so unsigned 64-bit columns are not
supported. VECTOR and RAGGED columns are stored as BLOBs of little-endian
float64 values in row-major order.

Image pose convention (as in Agisoft Metashape):

* ``position`` is the camera projection centre C in world coordinates.
* ``rotation`` is a rotation vector r (axis * angle, radians, angle in [0, pi])
  whose rotation matrix R = exp([r]x) maps camera to world:
  ``X_world = R @ X_camera + C``.
* Camera axes: x right, y down, z along the viewing direction.

Pixel coordinates (principal points, image measurements) follow OpenCV: x
right, y down, (0, 0) at the centre of the top-left pixel.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import cached_property
from typing import Any

import numpy as np

from ..crs import check_block_crs, gis_crs
from .enums import (
    CUSTOM_MODEL_KEY,
    INVALID_MODEL_KEY,
    RESERVED_MODEL_NAMES,
    WELL_KNOWN_MODELS,
    CameraDistortionModelTypeKeys,
    MarkerType,
    MarkerTypeValues,
)
from .geopackage import (
    UNDEFINED_CARTESIAN,
    SpatialRefSys,
    add_spatial_ref_sys,
    init_geopackage,
    register_features,
)

FLOAT64_BLOB_DTYPE = np.dtype("<f8")
_SQLITE_INT_MAX = 2**63 - 1

# A table in memory: column name -> array (see the module docstring).
type Columns = dict[str, np.ndarray]


class SqlType(StrEnum):
    """Column types; all are valid GeoPackage data types."""

    INTEGER = "INTEGER"
    SMALLINT = "SMALLINT"  # GeoPackage 16-bit signed integer
    REAL = "REAL"
    TEXT = "TEXT"
    BLOB = "BLOB"
    DATETIME = "DATETIME"  # GeoPackage ISO 8601 UTC text
    POINT = "POINT"  # GeoPackage geometry


# Types allowed in SQLite STRICT tables.
_STRICT_TYPES = {SqlType.INTEGER, SqlType.REAL, SqlType.TEXT, SqlType.BLOB}


class Kind(StrEnum):
    """In-memory representation of a column (see the module docstring)."""

    INT = "int"
    REAL = "real"
    TEXT = "text"
    TIMESTAMP = "timestamp"
    VECTOR = "vector"
    RAGGED = "ragged"
    POINT_Z = "point_z"


@dataclass(frozen=True)
class Col:
    """One column: its SQL storage, its in-memory kind and its constraints."""

    name: str
    sql_type: SqlType
    kind: Kind
    nullable: bool = False
    sql_checks: tuple[str, ...] = ()
    unique: bool = False
    # INT: numpy dtype and allowed values.
    dtype: np.dtype | None = None
    min_value: int | None = None
    allowed: frozenset[int] | None = None
    # REAL: closed range of the values.
    value_range: tuple[float, float] | None = None
    # TEXT: refuse empty strings.
    non_empty: bool = False
    # TIMESTAMP: stored as GeoPackage DATETIME (ms precision, "Z" suffix).
    gpkg_datetime: bool = False
    # VECTOR: shape of one row, e.g. (3,) or (3, 3).
    shape: tuple[int, ...] = ()
    # VECTOR: a rotation vector (finite, angle <= pi).
    rotation: bool = False

    def ddl(self) -> str:
        parts = [self.name, self.sql_type.value]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.unique:
            parts.append("UNIQUE")
        parts += [f"CHECK ({check})" for check in self.sql_checks]
        return " ".join(parts)

    @property
    def size(self) -> int:
        """Number of float64 values of one VECTOR row."""
        return int(np.prod(self.shape)) if self.shape else 1

    @property
    def integer_range(self) -> tuple[int, int]:
        """Smallest and largest value of an INT column."""
        info = np.iinfo(self.dtype)
        lo = int(info.min) if self.min_value is None else max(int(info.min),
                                                                self.min_value)
        return lo, int(info.max)


# --- column factories ---------------------------------------------------------


def int_col(
    name: str,
    dtype: str | np.dtype,
    *,
    nullable: bool = False,
    min_value: int | None = None,
    allowed: Iterable[int] | None = None,
    sql_type: SqlType = SqlType.INTEGER,
) -> Col:
    """Integer column of a numpy dtype such as ``"uint8"``.

    The value range implied by ``dtype`` is enforced in SQL too, because SQLite
    stores every integer as signed 64-bit.
    """
    dtype = np.dtype(dtype)
    if dtype.kind not in "iu":
        raise ValueError(f"{name}: {dtype} is not an integer dtype")
    info = np.iinfo(dtype)
    lo, hi = int(info.min), int(info.max)
    if hi > _SQLITE_INT_MAX:
        raise ValueError(
            f"{name}: {dtype} does not fit SQLite's signed 64-bit INTEGER; "
            "use 'int64' with min_value=0"
        )
    if min_value is not None:
        lo = max(lo, min_value)

    sql_checks: list[str] = []
    if (lo, hi) != (-_SQLITE_INT_MAX - 1, _SQLITE_INT_MAX):
        sql_checks.append(f"{name} BETWEEN {lo} AND {hi}")
    values = None
    if allowed is not None:
        values = frozenset(int(v) for v in allowed)
        sql_checks.append(f"{name} IN ({', '.join(map(str, sorted(values)))})")
    return Col(
        name,
        sql_type,
        Kind.INT,
        nullable,
        tuple(sql_checks),
        dtype=dtype,
        min_value=min_value,
        allowed=values,
    )


def real_col(
    name: str,
    *,
    nullable: bool = False,
    value_range: tuple[float, float] | None = None,
) -> Col:
    # NaN is NULL in memory (sqlite3 also stores NaN as NULL).
    sql_checks: tuple[str, ...] = ()
    if value_range is not None:
        lo, hi = value_range
        sql_checks = (f"{name} BETWEEN {lo!r} AND {hi!r}",)
    return Col(
        name, SqlType.REAL, Kind.REAL, nullable, sql_checks, value_range=value_range
    )


def text_col(
    name: str, *, nullable: bool = False, unique: bool = False, non_empty: bool = False
) -> Col:
    sql_checks: tuple[str, ...] = ()
    if non_empty:
        sql_checks = (f"length({name}) > 0",)
    return Col(
        name,
        SqlType.TEXT,
        Kind.TEXT,
        nullable,
        sql_checks,
        unique=unique,
        non_empty=non_empty,
    )


def timestamp_col(name: str, *, nullable: bool = False, gpkg: bool = False) -> Col:
    """Timestamp stored as ISO-8601 text (SQLite has no datetime type).

    In memory it is a naive ``datetime64[us]`` holding UTC. ``gpkg=True``
    stores it as a GeoPackage ``DATETIME`` (millisecond precision, ``Z``
    suffix); otherwise as ``TEXT`` with full microsecond precision.
    """
    valid = f"julianday({name}) IS NOT NULL"
    if nullable:
        valid = f"{name} IS NULL OR {valid}"
    return Col(
        name,
        SqlType.DATETIME if gpkg else SqlType.TEXT,
        Kind.TIMESTAMP,
        nullable,
        sql_checks=(valid,),
        gpkg_datetime=gpkg,
    )


def point_z_col(name: str) -> Col:
    """GeoPackage Point Z geometry (GeoPackage binary bytes in memory)."""
    return Col(name, SqlType.POINT, Kind.POINT_Z)


def vector_col(
    name: str, shape: tuple[int, ...], *, nullable: bool = False, rotation: bool = False
) -> Col:
    """BLOB of ``prod(shape)`` float64 values; ``(N, *shape)`` in memory.

    Rotation vectors are canonical: angle (vector norm) in [0, pi]. SQL can't
    decode floats, so only the blob length is enforced there.
    """
    size = int(np.prod(shape))
    sql_check = f"length({name}) = {size * FLOAT64_BLOB_DTYPE.itemsize}"
    return Col(
        name,
        SqlType.BLOB,
        Kind.VECTOR,
        nullable,
        sql_checks=(sql_check,),
        shape=tuple(shape),
        rotation=rotation,
    )


def ragged_col(name: str) -> Col:
    """BLOB of any number of float64 values; a 1-D array per row in memory."""
    itemsize = FLOAT64_BLOB_DTYPE.itemsize
    return Col(
        name,
        SqlType.BLOB,
        Kind.RAGGED,
        sql_checks=(f"length({name}) % {itemsize} = 0",),
    )


# Shapes of common vectors.
VEC3 = (3,)  # positions, rotation vectors (axis * angle, radians), RGB colors
VEC2 = (2,)  # image coordinates
COV3 = (3, 3)  # 3x3 covariance matrix, row-major in the file

# Rotation vectors are canonical: angle (vector norm) in [0, pi]. The tolerance
# absorbs rounding from conversions that land exactly on pi.
MAX_ROTATION_ANGLE = np.pi
ROTATION_ANGLE_TOLERANCE = 1e-9


# --- codecs -------------------------------------------------------------------


def parse_timestamps(values: Iterable[Any], *, strict: bool = True) -> np.ndarray:
    """ISO 8601 texts (or datetimes, or None) -> naive UTC ``datetime64[us]``.

    Text without a zone is taken as UTC. With ``strict=False``, text that
    can't be parsed becomes NaT instead of raising ``ValueError``.
    """
    parsed = []
    for value in values:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            parsed.append(np.datetime64("NaT", "us"))
            continue
        if isinstance(value, np.datetime64):
            parsed.append(value.astype("datetime64[us]"))
            continue
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value.strip())
            except ValueError:
                if strict:
                    raise ValueError(f"{value!r} is not an ISO 8601 time") from None
                parsed.append(np.datetime64("NaT", "us"))
                continue
        if not isinstance(value, datetime):
            raise TypeError(f"{value!r} is not a time")
        if value.tzinfo is not None:
            value = value.astimezone(UTC).replace(tzinfo=None)
        parsed.append(np.datetime64(value, "us"))
    return np.array(parsed, dtype="datetime64[us]").reshape(-1)


def _format_timestamps(values: np.ndarray, gpkg: bool) -> list[str | None]:
    unit = "ms" if gpkg else "us"
    text = np.datetime_as_string(values.astype(f"datetime64[{unit}]"), unit=unit)
    suffix = "Z" if gpkg else ""
    return [
        None if missing else t + suffix
        for t, missing in zip(text.tolist(), np.isnat(values).tolist(), strict=True)
    ]


def blobs(values: np.ndarray) -> list[bytes]:
    """One little-endian float64 blob per row of an ``(N, ...)`` array."""
    array = np.ascontiguousarray(values, dtype=FLOAT64_BLOB_DTYPE)
    n = len(array)
    if n == 0:
        return []
    flat = array.reshape(n, -1)
    row = np.dtype((np.void, flat.shape[1] * flat.itemsize))
    return flat.view(row).ravel().tolist()


def null_rows(col: Col, values: np.ndarray) -> np.ndarray:
    """Boolean mask of the NULL rows of a column in memory."""
    n = len(values)
    match col.kind:
        case Kind.INT:
            return np.ma.getmaskarray(values) if col.nullable else np.zeros(n, bool)
        case Kind.REAL:
            return np.isnan(values)
        case Kind.TIMESTAMP:
            return np.isnat(values)
        case Kind.VECTOR:
            return np.isnan(values.reshape(n, col.size)).all(axis=1)
        case Kind.TEXT:
            return np.array([v is None for v in values], dtype=bool)
        case _:
            return np.zeros(n, bool)


def empty_column(col: Col, n: int = 0) -> np.ndarray:
    """Column of ``n`` NULLs (zero rows by default)."""
    match col.kind:
        case Kind.INT:
            data = np.zeros(n, dtype=col.dtype)
            if col.nullable:
                return np.ma.MaskedArray(data, mask=np.ones(n, bool))
            return data
        case Kind.REAL:
            return np.full(n, np.nan)
        case Kind.TIMESTAMP:
            return np.full(n, np.datetime64("NaT", "us"))
        case Kind.VECTOR:
            return np.full((n, *col.shape), np.nan)
        case _:
            return np.full(n, None, dtype=object)


def _object_array(values: Sequence[Any]) -> np.ndarray:
    array = np.empty(len(values), dtype=object)
    array[:] = list(values)
    return array


def decode(col: Col, values: Sequence[Any]) -> np.ndarray:
    """SQLite values of one column -> its array (see the module docstring)."""
    n = len(values)
    match col.kind:
        case Kind.INT:
            if not col.nullable:
                return np.fromiter(values, dtype=col.dtype, count=n)
            mask = np.fromiter((v is None for v in values), dtype=bool, count=n)
            data = np.fromiter(
                (0 if v is None else v for v in values), dtype=col.dtype, count=n
            )
            return np.ma.MaskedArray(data, mask=mask)
        case Kind.REAL:
            return np.array(values, dtype=np.float64).reshape(n)
        case Kind.TEXT | Kind.POINT_Z:
            return _object_array(values)
        case Kind.TIMESTAMP:
            return parse_timestamps(values)
        case Kind.VECTOR:
            present = [v for v in values if v is not None]
            data = np.frombuffer(b"".join(present), dtype=FLOAT64_BLOB_DTYPE)
            data = data.astype(np.float64).reshape(len(present), *col.shape)
            if len(present) == n:
                return data
            result = np.full((n, *col.shape), np.nan)
            result[[v is not None for v in values]] = data
            return result
        case Kind.RAGGED:
            return _object_array(
                [np.frombuffer(v, dtype=FLOAT64_BLOB_DTYPE).astype(np.float64)
                 for v in values]
            )
    raise AssertionError(col.kind)


def encode(col: Col, values: np.ndarray) -> list[Any]:
    """Column array -> SQLite values (``None`` for NULL)."""
    match col.kind:
        case Kind.INT:
            data = np.ma.getdata(values).tolist()
            if col.nullable:
                mask = np.ma.getmaskarray(values).tolist()
                return [None if m else v for v, m in zip(data, mask, strict=True)]
            return data
        case Kind.REAL:
            return [None if np.isnan(v) else v for v in values.tolist()]
        case Kind.TEXT | Kind.POINT_Z:
            return list(values)
        case Kind.TIMESTAMP:
            return _format_timestamps(values, col.gpkg_datetime)
        case Kind.VECTOR:
            encoded: list[Any] = blobs(values)
            missing = null_rows(col, values)
            if missing.any():
                for row in np.flatnonzero(missing).tolist():
                    encoded[row] = None
            return encoded
        case Kind.RAGGED:
            return [np.asarray(v, dtype=FLOAT64_BLOB_DTYPE).tobytes() for v in values]
    raise AssertionError(col.kind)


# --- tables -------------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Col, ...]
    # Constraints spanning several columns.
    sql_checks: tuple[str, ...] = ()
    # SQLite STRICT typing; GeoPackage feature tables can't be STRICT because
    # their geometry column has a geometry type name (e.g. POINT).
    strict: bool = True
    # Autoincrement INTEGER primary key that exists only in SQL (e.g. a
    # GeoPackage "fid"); it is not part of the in-memory table.
    primary_key: str | None = None
    # Columns derived from others when a table is built (see validation).
    derived: frozenset[str] = field(default_factory=frozenset)
    # Groups of integer columns whose combined values must be unique per row
    # (SQL UNIQUE (a, b); checked in memory too, see validation).
    unique_together: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.strict:
            bad = [c.name for c in self.columns if c.sql_type not in _STRICT_TYPES]
            if bad:
                raise ValueError(f"{self.name}: STRICT tables can't hold {bad}")
        for group in self.unique_together:
            bad = [c for c in group
                   if c not in self.by_name or self.by_name[c].kind is not Kind.INT]
            if bad:
                raise ValueError(f"{self.name}: unique_together needs INT columns, "
                                 f"not {bad}")

    @cached_property
    def by_name(self) -> dict[str, Col]:
        return {col.name: col for col in self.columns}

    @property
    def column_names(self) -> list[str]:
        return [col.name for col in self.columns]

    def empty(self) -> Columns:
        """Zero-row table with the in-memory types of every column."""
        return {col.name: empty_column(col) for col in self.columns}

    def create_sql(self) -> str:
        parts = []
        if self.primary_key is not None:
            parts.append(
                f"{self.primary_key} INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL"
            )
        parts += [col.ddl() for col in self.columns]
        parts += [f"CHECK ({check})" for check in self.sql_checks]
        parts += [f"UNIQUE ({', '.join(group)})" for group in self.unique_together]
        body = ",\n    ".join(parts)
        strict = " STRICT" if self.strict else ""
        return f"CREATE TABLE {self.name} (\n    {body}\n){strict}"

    def read(self, con: sqlite3.Connection) -> Columns:
        names = ", ".join(self.column_names)
        # Insertion order: the *_index columns refer to row positions.
        order = self.primary_key or "rowid"
        rows = con.execute(f"SELECT {names} FROM {self.name} ORDER BY {order}")
        values = list(zip(*rows.fetchall(), strict=True))
        if not values:
            return self.empty()
        return {
            col.name: decode(col, column)
            for col, column in zip(self.columns, values, strict=True)
        }

    def write(self, con: sqlite3.Connection, columns: Mapping[str, np.ndarray]) -> None:
        """Append the rows of ``columns`` (in-memory types, already valid)."""
        encoded = [encode(col, columns[col.name]) for col in self.columns]
        if not encoded or not encoded[0]:
            return
        names = ", ".join(self.column_names)
        marks = ", ".join("?" * len(self.columns))
        with con:
            con.executemany(
                f"INSERT INTO {self.name} ({names}) VALUES ({marks})",
                zip(*encoded, strict=True),
            )


def _sql_text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _camera_model_sql_check() -> str:
    """Model columns match the well-known model, INVALID, or form a CUSTOM one."""
    cases = []
    for key, model in sorted(WELL_KNOWN_MODELS.items()):
        description = model.parameter_description
        assert description is not None
        cases.append(
            f"WHEN {key} THEN model_name IS {_sql_text(model.name)}"
            f" AND parameter_count IS {model.number_of_parameters}"
            f" AND parameter_description IS {_sql_text(description)}"
        )
    cases.append(
        f"WHEN {INVALID_MODEL_KEY} THEN model_name IS 'INVALID'"
        " AND parameter_description IS NULL"
    )
    reserved = ", ".join(_sql_text(name) for name in sorted(RESERVED_MODEL_NAMES))
    commas = (
        "length(parameter_description)"
        " - length(replace(parameter_description, ',', ''))"
    )
    cases.append(
        f"WHEN {CUSTOM_MODEL_KEY} THEN model_name NOT IN ({reserved})"
        " AND parameter_description IS NOT NULL"
        f" AND coalesce({commas} + 1 = parameter_count, 0)"
    )
    return "CASE model " + " ".join(cases) + " ELSE 0 END"


CAMERAS = Table(
    "cameras",
    (
        text_col("name"),
        int_col("model", "int8", allowed=CameraDistortionModelTypeKeys),
        text_col("model_name", non_empty=True),
        int_col("parameter_count", "int64", min_value=0),
        text_col("parameter_description", nullable=True),
        int_col("width", "uint32"),
        int_col("height", "uint32"),
        ragged_col("parameters"),  # parameter_count values
        real_col("sensor_pixel_size", nullable=True),
    ),
    sql_checks=(
        f"parameter_count * {FLOAT64_BLOB_DTYPE.itemsize} = length(parameters)",
        _camera_model_sql_check(),
    ),
    derived=frozenset({"model_name", "parameter_count", "parameter_description"}),
)

IMAGES = Table("images", (
    text_col("name"),
    text_col("path"),
    int_col("camera_index", "uint8"),
    vector_col("position", VEC3),
    vector_col("position_prior", VEC3, nullable=True),
    vector_col("position_covariance", COV3, nullable=True),
    vector_col("rotation", VEC3, rotation=True),
    vector_col("rotation_prior", VEC3, nullable=True, rotation=True),
    vector_col("rotation_covariance", COV3, nullable=True),
    timestamp_col("timestamp", nullable=True),
    int_col("strip_index", "uint8", nullable=True),
))


def _tie_point_columns() -> tuple[Col, ...]:
    return (
        vector_col("position", VEC3),
        vector_col("color", VEC3, nullable=True),
    )


def _projection_columns(point_index: str) -> tuple[Col, ...]:
    """Image measurements: image row, point row (``point_index``), pixel x, y."""
    return (
        int_col("image_index", "uint32"),
        int_col(point_index, "int64", min_value=0),
        vector_col("position", VEC2),
    )


AUTO_TIE_POINTS = Table("auto_tie_points", _tie_point_columns())
AUTO_TIE_PROJECTIONS = Table(
    "auto_tie_projections", _projection_columns("tie_point_index")
)
MANUAL_TIE_POINTS = Table("manual_tie_points", _tie_point_columns())
MANUAL_TIE_PROJECTIONS = Table(
    "manual_tie_projections", _projection_columns("tie_point_index")
)

# Points measured in images that aren't tie points: ground control and check
# points, and IMAGE_ONLY markers (see MarkerType). The reference columns
# (position_prior, position_covariance) are NULL exactly for IMAGE_ONLY rows.
MARKERS = Table(
    "markers",
    (
        text_col("name"),
        int_col("type", "uint8", allowed=MarkerTypeValues),
        # Control markers: adjusted position. Check and IMAGE_ONLY markers:
        # computed from the final orientation (forward intersection). NULL
        # when there is none (e.g. a marker measured in fewer than 2 images).
        vector_col("position", VEC3, nullable=True),
        vector_col("position_prior", VEC3, nullable=True),
        vector_col("position_covariance", COV3, nullable=True),
    ),
    sql_checks=(
        f"(type = {int(MarkerType.IMAGE_ONLY)}) = (position_prior IS NULL)",
        f"(type = {int(MarkerType.IMAGE_ONLY)}) = (position_covariance IS NULL)",
    ),
)

# At most one measurement of a marker per image.
MARKER_PROJECTIONS = Table(
    "marker_projections",
    _projection_columns("marker_index"),
    unique_together=(("image_index", "marker_index"),),
)

# Key-value block metadata. Values are text; encode structured values (e.g. as
# JSON) yourself. Keys starting with "atpackage." are reserved for the format.
METADATA = Table("metadata", (
    text_col("key", unique=True, non_empty=True),
    text_col("value"),
))

# Version of the file format (tables, conventions); bump on incompatible change.
FORMAT_VERSION = "0.7"
RESERVED_METADATA_PREFIX = "atpackage."


class MetadataKey(StrEnum):
    """Reserved metadata keys, written and read by the package itself."""

    FORMAT_VERSION = "atpackage.format_version"
    # srs_id in gpkg_spatial_ref_sys of the block CRS (world X, Y, Z), e.g. a
    # compound horizontal + vertical CRS or a geocentric one.
    SRS_ID = "atpackage.srs_id"


# GeoPackage point layer of the image positions, derived from IMAGES for GIS
# software (which can't decode the float64 blobs). Regenerated on write (see
# atpackage.io.atpackage); never edited directly.
GIS_IMAGES = Table(
    "gis_images",
    (
        point_z_col("geom"),
        text_col("name"),
        text_col("path"),
        int_col("camera_index", "uint8", sql_type=SqlType.SMALLINT),
        timestamp_col("timestamp", nullable=True, gpkg=True),
        int_col("strip_index", "uint8", nullable=True, sql_type=SqlType.SMALLINT),
        real_col("position_x"),
        real_col("position_y"),
        real_col("position_z"),
        # Degrees, photogrammetric omega-phi-kappa (see atpackage.rotation).
        real_col("rotation_omega", value_range=(-180.0, 180.0)),
        real_col("rotation_phi", value_range=(-90.0, 90.0)),
        real_col("rotation_kappa", value_range=(-180.0, 180.0)),
    ),
    strict=False,
    primary_key="fid",
)

# GeoPackage point layer of the markers, derived from MARKERS. The geometry is
# at the position, or at the prior for a marker without one (whose
# position_x/y/z are then NULL). Markers with neither (IMAGE_ONLY markers not
# yet computed) aren't in the layer. Regenerated on write; never edited
# directly.
GIS_MARKERS = Table(
    "gis_markers",
    (
        point_z_col("geom"),
        text_col("name"),
        int_col(
            "type", "uint8", allowed=MarkerTypeValues, sql_type=SqlType.SMALLINT
        ),
        real_col("position_x", nullable=True),
        real_col("position_y", nullable=True),
        real_col("position_z", nullable=True),
        real_col("position_prior_x", nullable=True),
        real_col("position_prior_y", nullable=True),
        real_col("position_prior_z", nullable=True),
    ),
    strict=False,
    primary_key="fid",
)


@dataclass(frozen=True)
class FeatureLayer:
    """A table registered as a GeoPackage feature layer."""

    table: Table
    geometry_column: str
    geometry_type: str
    identifier: str
    description: str


GIS_LAYERS: tuple[FeatureLayer, ...] = (
    FeatureLayer(
        GIS_IMAGES,
        "geom",
        "POINT",
        "Images",
        "Image projection centres with omega-phi-kappa in degrees",
    ),
    FeatureLayer(
        GIS_MARKERS,
        "geom",
        "POINT",
        "Markers",
        "Control, check and image-only markers at their computed positions",
    ),
)

# Tables holding the package's own data.
TABLES: tuple[Table, ...] = (
    CAMERAS,
    IMAGES,
    AUTO_TIE_POINTS,
    AUTO_TIE_PROJECTIONS,
    MANUAL_TIE_POINTS,
    MANUAL_TIE_PROJECTIONS,
    MARKERS,
    MARKER_PROJECTIONS,
    METADATA,
)
# Tables of rows (all but the key-value metadata).
DATA_TABLES: tuple[Table, ...] = tuple(t for t in TABLES if t is not METADATA)
TABLES_BY_NAME: dict[str, Table] = {table.name: table for table in TABLES}


@dataclass(frozen=True)
class Reference:
    """``table.column`` holds row numbers of ``target``.

    ``cascade``: removing target rows removes the rows referring to them
    (projections); otherwise such a removal is refused (images of a camera).
    """

    table: str
    column: str
    target: str
    cascade: bool


REFERENCES: tuple[Reference, ...] = (
    Reference(IMAGES.name, "camera_index", CAMERAS.name, cascade=False),
    Reference(AUTO_TIE_PROJECTIONS.name, "image_index", IMAGES.name, cascade=True),
    Reference(
        AUTO_TIE_PROJECTIONS.name, "tie_point_index", AUTO_TIE_POINTS.name, cascade=True
    ),
    Reference(MANUAL_TIE_PROJECTIONS.name, "image_index", IMAGES.name, cascade=True),
    Reference(
        MANUAL_TIE_PROJECTIONS.name,
        "tie_point_index",
        MANUAL_TIE_POINTS.name,
        cascade=True,
    ),
    Reference(MARKER_PROJECTIONS.name, "image_index", IMAGES.name, cascade=True),
    Reference(MARKER_PROJECTIONS.name, "marker_index", MARKERS.name, cascade=True),
)

# Tables whose *_index columns point into other tables: a table is only
# meaningful together with the tables it refers to.
TABLE_DEPENDENCIES: dict[str, frozenset[str]] = {
    name: frozenset(r.target for r in REFERENCES if r.table == name)
    for name in dict.fromkeys(r.table for r in REFERENCES)
}


def select_tables(names: Iterable[str]) -> frozenset[str]:
    """Table names plus every table they depend on, and always the metadata.

    E.g. ``{"marker_projections"}`` gives ``marker_projections``, ``images``,
    ``markers``, ``cameras`` and ``metadata``. Raises ``ValueError`` for unknown
    names.
    """
    if isinstance(names, str):
        raise TypeError(f"expected a collection of table names, not {names!r}")
    selected = set(names)
    unknown = selected - set(TABLES_BY_NAME)
    if unknown:
        raise ValueError(f"Unknown tables: {sorted(unknown)}")
    pending = list(selected)
    while pending:
        for dependency in TABLE_DEPENDENCIES.get(pending.pop(), ()):
            if dependency not in selected:
                selected.add(dependency)
                pending.append(dependency)
    selected.add(METADATA.name)
    return frozenset(selected)


# Tables computed from TABLES for display in GIS software.
GIS_TABLES: tuple[Table, ...] = tuple(layer.table for layer in GIS_LAYERS)


def create_all(
    con: sqlite3.Connection, crs: SpatialRefSys = UNDEFINED_CARTESIAN
) -> None:
    """Initialise an empty file as an atpackage GeoPackage.

    ``crs`` is the block CRS of world X, Y, Z (image and marker positions); see
    :mod:`atpackage.crs`. It is added to ``gpkg_spatial_ref_sys`` and
    referenced from the reserved metadata key ``atpackage.srs_id``. The GIS
    layers use :func:`atpackage.crs.gis_crs`.
    """
    check_block_crs(crs)
    reserved = {
        MetadataKey.FORMAT_VERSION: FORMAT_VERSION,
        MetadataKey.SRS_ID: str(crs.srs_id),
    }

    with con:
        init_geopackage(con)
        add_spatial_ref_sys(con, crs)
        layer_crs = gis_crs(crs)
        add_spatial_ref_sys(con, layer_crs)
        for table in (*TABLES, *GIS_TABLES):
            con.execute(table.create_sql())
        for layer in GIS_LAYERS:
            register_features(
                con,
                layer.table.name,
                layer.geometry_column,
                layer.geometry_type,
                layer_crs.srs_id,
                z=1,
                identifier=layer.identifier,
                description=layer.description,
            )
        con.executemany(
            f"INSERT INTO {METADATA.name} (key, value) VALUES (?, ?)",
            [(str(key), value) for key, value in reserved.items()],
        )
