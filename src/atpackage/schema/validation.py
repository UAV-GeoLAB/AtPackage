"""Building and checking the in-memory tables of a package.

:func:`coerce_column` turns user input (lists, arrays, scalars) into the
in-memory array of a column and checks it (see :mod:`.tables` for the array
types). :func:`normalize_table` does it for a whole table, fills omitted
nullable and derived columns and runs the table checks (camera models,
marker references);
:func:`validate_package` also checks the references between tables. All
checks are vectorised, except for the per-row checks of the small text and
camera tables.

Every failure raises :class:`ValidationError` (a ``ValueError``) naming the
table, the column and the first offending rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from .enums import (
    CUSTOM_MODEL_KEY,
    INVALID_MODEL_KEY,
    PREDEFINED_MODELS,
    RESERVED_MODEL_NAMES,
    MarkerType,
    split_parameter_description,
)
from .tables import (
    CAMERAS,
    DATA_TABLES,
    MARKERS,
    MAX_ROTATION_ANGLE,
    REFERENCES,
    RESERVED_METADATA_PREFIX,
    ROTATION_ANGLE_TOLERANCE,
    TABLES_BY_NAME,
    Col,
    Columns,
    Kind,
    Table,
    empty_column,
    null_rows,
    parse_timestamps,
)

_SHOWN_ROWS = 5


class ValidationError(ValueError):
    """Values that don't fit the package schema."""


def _rows_text(rows: Any) -> str:
    rows = np.asarray(rows).reshape(-1)
    shown = ", ".join(str(int(r)) for r in rows[:_SHOWN_ROWS])
    more = f", ... ({len(rows)} rows)" if len(rows) > _SHOWN_ROWS else ""
    return f"rows {shown}{more}"


def _fail(where: str, message: str, rows: Any = None) -> ValidationError:
    if rows is not None:
        message = f"{message} ({_rows_text(rows)})"
    return ValidationError(f"{where}: {message}")


def table_length(columns: Mapping[str, Any]) -> int:
    """Number of rows of an in-memory table."""
    for values in columns.values():
        return len(values)
    return 0


# --- columns ------------------------------------------------------------------


def _broadcast(array: np.ndarray, row_shape: tuple[int, ...], n: int | None,
               where: str) -> np.ndarray:
    """``array`` of one row (``row_shape``) -> ``n`` rows; else returned as is."""
    if array.shape == row_shape and n is not None:
        return np.broadcast_to(array, (n, *row_shape)).copy()
    if array.shape[1:] != row_shape or array.ndim != len(row_shape) + 1:
        expected = "(N" + "".join(f", {s}" for s in row_shape) + ")"
        raise _fail(where, f"expected shape {expected}, got {array.shape}")
    return array


def _check_length(array: np.ndarray, n: int | None, where: str) -> None:
    if n is not None and len(array) != n:
        raise _fail(where, f"expected {n} rows, got {len(array)}")


def _is_scalar(values: Any) -> bool:
    return values is None or np.ndim(values) == 0


def _coerce_int(col: Col, values: Any, n: int | None, where: str) -> np.ndarray:
    if isinstance(values, np.ma.MaskedArray):
        data = np.ma.getdata(values)
        mask = np.ma.getmaskarray(values)
    elif isinstance(values, np.ndarray) and values.dtype != object:
        data = values
        mask = np.zeros(values.shape, dtype=bool)
    else:
        if _is_scalar(values):
            if n is None:
                raise _fail(where, "expected a column of integers, got one value")
            values = [values] * n
        items = list(values)
        mask = np.array([v is None or v is np.ma.masked for v in items], dtype=bool)
        data = (
            np.array([0 if m else v for v, m in zip(items, mask, strict=True)])
            if items
            else np.zeros(0, dtype=col.dtype)
        )
    if data.ndim == 0 and n is not None:
        data = np.full(n, data)
        mask = np.full(n, bool(mask))
    if data.ndim != 1:
        raise _fail(where, f"expected a 1-D column, got shape {data.shape}")
    _check_length(data, n, where)
    if data.dtype.kind == "f":
        bad = ~mask & ~(np.isfinite(data) & (data == np.round(data)))
        if bad.any():
            raise _fail(where, "expected integers", np.flatnonzero(bad))
    elif data.dtype.kind not in "iu" and len(data):
        raise _fail(where, f"expected integers, got {data.dtype}")
    if mask.any() and not col.nullable:
        raise _fail(where, "NULL is not allowed", np.flatnonzero(mask))

    lo, hi = col.integer_range
    valid = ~mask
    out_of_range = valid & ((data < lo) | (data > hi))
    if out_of_range.any():
        raise _fail(
            where, f"values must be in [{lo}, {hi}]", np.flatnonzero(out_of_range)
        )
    result = np.where(mask, 0, data).astype(col.dtype)
    if col.allowed is not None:
        bad = valid & ~np.isin(result, sorted(col.allowed))
        if bad.any():
            raise _fail(
                where,
                f"values must be one of {sorted(col.allowed)}",
                np.flatnonzero(bad),
            )
    if col.nullable:
        return np.ma.MaskedArray(result, mask=mask.copy())
    return result


def _coerce_real(col: Col, values: Any, n: int | None, where: str) -> np.ndarray:
    try:
        array = np.array(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise _fail(where, f"expected numbers ({error})") from None
    array = _broadcast(array, (), n, where)
    _check_length(array, n, where)
    missing = np.isnan(array)
    if not col.nullable and missing.any():
        raise _fail(where, "NULL (NaN) is not allowed", np.flatnonzero(missing))
    if col.value_range is not None:
        lo, hi = col.value_range
        bad = ~missing & ((array < lo) | (array > hi))
        if bad.any():
            raise _fail(where, f"values must be in [{lo}, {hi}]", np.flatnonzero(bad))
    return array


def _coerce_text(col: Col, values: Any, n: int | None, where: str) -> np.ndarray:
    if values is None or isinstance(values, str):
        if n is None:
            raise _fail(where, "expected a column of strings, got one value")
        values = [values] * n
    items = list(np.asarray(values, dtype=object).reshape(-1)) if isinstance(
        values, np.ndarray
    ) else list(values)
    result = np.empty(len(items), dtype=object)
    for row, item in enumerate(items):
        if isinstance(item, np.str_):
            item = str(item)
        if item is None:
            if not col.nullable:
                raise _fail(where, "NULL is not allowed", [row])
        elif not isinstance(item, str):
            raise _fail(where, f"expected a string, got {type(item).__name__}", [row])
        elif col.non_empty and not item:
            raise _fail(where, "empty strings are not allowed", [row])
        result[row] = item
    _check_length(result, n, where)
    if col.unique:
        present = [v for v in result if v is not None]
        if len(set(present)) < len(present):
            seen: set[str] = set()
            duplicates = []
            for row, value in enumerate(result):
                if value is not None and value in seen:
                    duplicates.append(row)
                seen.add(value)
            raise _fail(where, "values must be unique", duplicates)
    return result


def _coerce_timestamp(col: Col, values: Any, n: int | None, where: str) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype.kind == "M":
        array = values.astype("datetime64[us]").reshape(values.shape)
    elif _is_scalar(values) or isinstance(values, str):
        if n is None:
            raise _fail(where, "expected a column of times, got one value")
        array = parse_timestamps([values] * n)
    else:
        try:
            array = parse_timestamps(list(values))
        except (TypeError, ValueError) as error:
            raise _fail(where, str(error)) from None
    if array.ndim != 1:
        raise _fail(where, f"expected a 1-D column, got shape {array.shape}")
    _check_length(array, n, where)
    missing = np.isnat(array)
    if not col.nullable and missing.any():
        raise _fail(where, "NULL (NaT) is not allowed", np.flatnonzero(missing))
    return array.copy()


def _vector_array(col: Col, values: Any, n: int | None, where: str) -> np.ndarray:
    if values is None:
        if n is None:
            raise _fail(where, "expected a column of vectors, got None")
        return np.full((n, *col.shape), np.nan)
    has_none = isinstance(values, (list, tuple)) and any(v is None for v in values)
    if not has_none:
        try:
            return np.array(values, dtype=np.float64)
        except (TypeError, ValueError):
            pass
    # A list with None rows (NULL) among the vectors.
    rows = []
    for row, item in enumerate(values):
        if item is None:
            rows.append(np.full(col.shape, np.nan))
            continue
        try:
            rows.append(np.asarray(item, dtype=np.float64).reshape(col.shape))
        except (TypeError, ValueError):
            raise _fail(where, f"expected {col.shape} numbers", [row]) from None
    return np.array(rows, dtype=np.float64).reshape(-1, *col.shape)


def _coerce_vector(col: Col, values: Any, n: int | None, where: str) -> np.ndarray:
    array = _vector_array(col, values, n, where)
    # Row-major flat rows, e.g. 9 values of a 3x3 covariance, are accepted.
    if len(col.shape) > 1 and array.ndim == 2 and array.shape[1] == col.size:
        array = array.reshape(-1, *col.shape)
    if array.size == 0 and array.shape[0:1] == (0,):
        array = array.reshape(0, *col.shape)
    array = _broadcast(array, col.shape, n, where)
    _check_length(array, n, where)
    check_vectors(col, array, where)
    return array


def check_vectors(col: Col, array: np.ndarray, where: str) -> None:
    """NULL rows (all NaN) only where allowed, finite values, rotation angles."""
    flat = array.reshape(len(array), col.size)
    nan = np.isnan(flat)
    missing = nan.all(axis=1)
    partial = nan.any(axis=1) & ~missing
    if partial.any():
        raise _fail(where, "vectors must be all numbers or all NaN (NULL)",
                    np.flatnonzero(partial))
    if not col.nullable and missing.any():
        raise _fail(where, "NULL (NaN) is not allowed", np.flatnonzero(missing))
    infinite = np.isinf(flat).any(axis=1)
    if infinite.any():
        raise _fail(where, "values must be finite", np.flatnonzero(infinite))
    if col.rotation:
        angle = np.linalg.norm(flat, axis=1)
        bad = ~missing & (angle > MAX_ROTATION_ANGLE + ROTATION_ANGLE_TOLERANCE)
        if bad.any():
            raise _fail(where, "rotation vectors must have an angle (norm) <= pi",
                        np.flatnonzero(bad))


def _coerce_ragged(col: Col, values: Any, n: int | None, where: str) -> np.ndarray:
    items = list(values)
    result = np.empty(len(items), dtype=object)
    for row, item in enumerate(items):
        if item is None:
            raise _fail(where, "NULL is not allowed", [row])
        try:
            array = np.array(item, dtype=np.float64)
        except (TypeError, ValueError):
            raise _fail(where, "expected a list of numbers", [row]) from None
        if array.ndim != 1:
            raise _fail(where, f"expected a 1-D list of numbers, got {array.shape}",
                        [row])
        array.flags.writeable = False
        result[row] = array
    _check_length(result, n, where)
    return result


def _coerce_object(col: Col, values: Any, n: int | None, where: str) -> np.ndarray:
    result = np.empty(len(values), dtype=object)
    result[:] = list(values)
    _check_length(result, n, where)
    return result


_COERCE = {
    Kind.INT: _coerce_int,
    Kind.REAL: _coerce_real,
    Kind.TEXT: _coerce_text,
    Kind.TIMESTAMP: _coerce_timestamp,
    Kind.VECTOR: _coerce_vector,
    Kind.RAGGED: _coerce_ragged,
    Kind.POINT_Z: _coerce_object,
}


def coerce_column(
    table: Table, col: Col, values: Any, n: int | None = None
) -> np.ndarray:
    """``values`` as the checked in-memory array of ``table.col`` (a copy).

    With ``n``, the column must have ``n`` rows; one value (one vector for a
    VECTOR column) is then repeated ``n`` times.
    """
    return _COERCE[col.kind](col, values, n, f"{table.name}.{col.name}")


# --- tables -------------------------------------------------------------------


def normalize_table(table: Table, columns: Mapping[str, Any]) -> Columns:
    """Checked in-memory table from a mapping of column name -> values.

    Omitted nullable columns become NULL; omitted derived columns are filled
    (see :func:`fill_camera_models`). All columns must have the same length.
    """
    if not isinstance(columns, Mapping):
        raise TypeError(
            f"{table.name}: expected a mapping of column name -> values, "
            f"not {type(columns).__name__}"
        )
    unknown = set(columns) - set(table.by_name)
    if unknown:
        raise ValidationError(f"{table.name}: unknown columns {sorted(unknown)}")
    lengths = {name: len(_vector_rows(values)) for name, values in columns.items()}
    if len(set(lengths.values())) > 1:
        raise ValidationError(f"{table.name}: columns differ in length: {lengths}")
    n = next(iter(lengths.values()), 0)

    result: Columns = {}
    for col in table.columns:
        if col.name in columns:
            spec = replace(col, nullable=True) if col.name in table.derived else col
            result[col.name] = coerce_column(table, spec, columns[col.name], n)
        elif col.nullable or col.name in table.derived or n == 0:
            result[col.name] = empty_column(
                replace(col, nullable=True) if col.name in table.derived else col, n
            )
        else:
            raise ValidationError(f"{table.name}: column {col.name!r} is missing")
    if table is CAMERAS:
        fill_camera_models(result)
        check_cameras(result)
    if table is MARKERS:
        check_markers(result)
    check_unique_together(table, result)
    return result


def check_unique_together(
    table: Table, columns: Mapping[str, np.ndarray], *, added_from: int = 0
) -> None:
    """No two rows share the values of a ``table.unique_together`` group.

    ``columns`` needs only the columns of the groups. The rows named in the
    error are the later rows of each duplicate. With ``added_from``, the rows
    before it are already in the table (and have no duplicates among them):
    the error then counts rows from ``added_from``, as positions in the added
    values.
    """
    for group in table.unique_together:
        keys = [np.ma.getdata(columns[name]).astype(np.int64) for name in group]
        duplicates = duplicate_rows(keys)
        if len(duplicates):
            existing = " or with rows already in the table" if added_from else ""
            raise _fail(
                table.name,
                f"each ({', '.join(group)}) may occur only once; "
                f"repeated{existing} in",
                duplicates - added_from,
            )


def duplicate_rows(keys: list[np.ndarray]) -> np.ndarray:
    """Rows whose combination of ``keys`` values occurs in an earlier row."""
    n = len(keys[0])
    if n < 2:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort(keys[::-1])  # stable: equal rows stay in row order
    same = np.ones(n - 1, dtype=bool)
    for key in keys:
        ordered = key[order]
        same &= ordered[1:] == ordered[:-1]
    return np.sort(order[1:][same])


def _vector_rows(values: Any) -> Any:
    """Something whose len() is the number of rows of a column's values."""
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__") or (
        isinstance(values, np.ndarray) and values.ndim == 0
    ):
        raise TypeError(f"expected a column of values, got {values!r}")
    return values


def fill_camera_models(columns: Columns) -> None:
    """Fill NULL ``model_name``, ``parameter_count``, ``parameter_description``.

    Values come from the predefined model of each row's key; the count of an
    INVALID or CUSTOM row is the number of its parameters. A CUSTOM row must
    have its own name and description. Turns the derived columns into their
    non-nullable form.
    """
    where = CAMERAS.name
    keys = columns["model"]
    names = columns["model_name"]
    counts = columns["parameter_count"]
    descriptions = columns["parameter_description"]
    count_mask = np.ma.getmaskarray(counts).copy()
    count_data = np.ma.getdata(counts).copy()
    for row, key in enumerate(keys.tolist()):
        model = PREDEFINED_MODELS.get(key)
        if key == CUSTOM_MODEL_KEY and (names[row] is None
                                        or descriptions[row] is None):
            raise _fail(
                where,
                "CUSTOM camera models need model_name and parameter_description",
                [row],
            )
        if names[row] is None:
            names[row] = model.name  # type: ignore[union-attr]
        if descriptions[row] is None and model is not None:
            descriptions[row] = model.parameter_description
        if count_mask[row]:
            known = None if model is None else model.number_of_parameters
            count_data[row] = (
                known if known is not None else len(columns["parameters"][row])
            )
            count_mask[row] = False
    columns["parameter_count"] = count_data.astype(np.int64)


def check_cameras(columns: Columns) -> None:
    """Model columns agree with the key and the parameters of every camera."""
    where = CAMERAS.name
    for row, key in enumerate(columns["model"].tolist()):
        name = columns["model_name"][row]
        count = int(columns["parameter_count"][row])
        description = columns["parameter_description"][row]
        parameters = columns["parameters"][row]
        if len(parameters) != count:
            raise _fail(
                where,
                f"parameter_count {count} doesn't match the {len(parameters)} "
                "parameters",
                [row],
            )
        if key == CUSTOM_MODEL_KEY:
            if name in RESERVED_MODEL_NAMES:
                raise _fail(
                    where,
                    f"model_name {name!r} of a CUSTOM model is the name of a "
                    "predefined model",
                    [row],
                )
            if description is None:
                raise _fail(where, "CUSTOM models need a parameter_description",
                            [row])
            names = split_parameter_description(description)
            if not all(names) or len(names) != count:
                raise _fail(
                    where,
                    f"parameter_description {description!r} must list "
                    f"{count} comma-separated parameter names",
                    [row],
                )
            continue
        model = PREDEFINED_MODELS[key]
        if key == INVALID_MODEL_KEY:
            if name != model.name or description is not None:
                raise _fail(
                    where,
                    "INVALID models have model_name 'INVALID' and no "
                    "parameter_description",
                    [row],
                )
            continue
        if (name, count, description) != (
            model.name,
            model.number_of_parameters,
            model.parameter_description,
        ):
            raise _fail(
                where,
                f"model {model.name} has {model.number_of_parameters} parameters "
                f"({model.parameter_description}); got model_name {name!r}, "
                f"{count} parameters, description {description!r}",
                [row],
            )


def check_markers(columns: Mapping[str, np.ndarray]) -> None:
    """Reference columns are NULL exactly for IMAGE_ONLY markers.

    ``columns`` needs ``type``, ``position_prior`` and ``position_covariance``.
    """
    image_only = np.ma.getdata(columns["type"]) == MarkerType.IMAGE_ONLY
    for name in ("position_prior", "position_covariance"):
        missing = null_rows(MARKERS.by_name[name], columns[name])
        bad = image_only != missing
        if bad.any():
            raise _fail(
                f"{MARKERS.name}.{name}",
                "must be NULL for IMAGE_ONLY markers and set for the others "
                "(use set_reference to change both)",
                np.flatnonzero(bad),
            )


def check_references(tables: Mapping[str, Columns]) -> None:
    """Every ``*_index`` value is a row of the table it refers to.

    Pairs of tables of which one is missing from ``tables`` are skipped.
    """
    for ref in REFERENCES:
        if ref.table not in tables or ref.target not in tables:
            continue
        check_reference(ref.table, ref.column, tables[ref.table][ref.column],
                        table_length(tables[ref.target]), ref.target)


def check_reference(table: str, column: str, values: np.ndarray, n_target: int,
                    target: str) -> None:
    values = np.ma.getdata(values)
    if len(values) == 0:
        return
    bad = values.astype(np.int64) >= n_target
    if bad.any():
        raise _fail(
            f"{table}.{column}",
            f"refers to missing rows of {target} (it has {n_target})",
            np.flatnonzero(bad),
        )


def validate_package(
    tables: Mapping[str, Mapping[str, Any] | None],
) -> dict[str, Columns]:
    """Checked in-memory tables of a package, one per data table.

    Missing (or ``None``) tables are empty. Metadata isn't part of it; see
    :func:`validate_metadata`.
    """
    unknown = set(tables) - {table.name for table in DATA_TABLES}
    if unknown:
        raise ValueError(f"Unknown tables: {sorted(unknown)}")
    result = {
        table.name: (
            table.empty()
            if tables.get(table.name) is None
            else normalize_table(table, tables[table.name])  # type: ignore[arg-type]
        )
        for table in DATA_TABLES
    }
    check_references(result)
    return result


def validate_metadata(metadata: Mapping[str, str] | None) -> dict[str, str]:
    """User metadata: non-empty string keys, string values, no reserved keys."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError(f"metadata must be a mapping, not {type(metadata).__name__}")
    result = {}
    for key, value in metadata.items():
        check_metadata_item(key, value)
        result[key] = value
    return result


def check_metadata_item(key: Any, value: Any) -> None:
    if not isinstance(key, str) or not key:
        raise ValidationError(f"metadata keys must be non-empty strings, not {key!r}")
    if not isinstance(value, str):
        raise ValidationError(
            f"metadata value of {key!r} must be a string, not {type(value).__name__}"
        )
    if key.startswith(RESERVED_METADATA_PREFIX):
        raise ValidationError(
            f"Metadata keys starting with {RESERVED_METADATA_PREFIX!r} are "
            f"reserved: {key!r}"
        )


__all__ = [
    "TABLES_BY_NAME",
    "ValidationError",
    "check_cameras",
    "check_markers",
    "check_metadata_item",
    "check_reference",
    "check_references",
    "check_unique_together",
    "check_vectors",
    "coerce_column",
    "fill_camera_models",
    "normalize_table",
    "null_rows",
    "table_length",
    "validate_metadata",
    "validate_package",
]
