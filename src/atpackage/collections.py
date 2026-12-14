"""Object API of a block: collections of rows and proxies of single rows.

A block keeps every table as columns of numpy arrays (see
:mod:`atpackage.schema.tables`). The classes here are views onto them:

* a **collection** (``block.images``, ``block.images[mask]``) stands for some
  rows of a table. Its attributes are whole columns: ``images.position`` is
  an ``(N, 3)`` array. This is the fast way in: work on arrays.
* an **item** (``block.images[3]``, ``block.images["IMG_001"]``) is a proxy
  of one row: ``image.position`` is a ``(3,)`` array. Items hold only the
  block and a row number, so they are cheap, but a loop over many of them
  runs at Python speed: prefer collections for bulk work.

Arrays handed out are read-only. Assigning to an attribute
(``images[mask].position = xyz``, ``image.name = "a"``) checks the new values
like a new table would be checked and writes them into the block. Rows are
added with :meth:`Collection.extend` / :meth:`Collection.append` and removed
with :meth:`AtPackage.remove <atpackage.AtPackage.remove>`, which also removes
the projections of removed images and points. After a removal, items and
sub-collections taken before it raise :class:`StaleReferenceError`.

Relations (``image.camera``, ``tie_point.projections``,
``projections.images``) use cached group indices, so they don't scan the
projections on every call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from scipy.spatial.transform import Rotation

from .rotation import camera_rotvec_to_opk
from .schema.enums import (
    CUSTOM_MODEL_KEY,
    PREDEFINED_MODELS,
    CameraDistortionModel,
    CameraDistortionModelType,
    MarkerType,
    camera_model,
)
from .schema.tables import CAMERAS, MARKERS, REFERENCES, Col, Columns, Kind, Table
from .schema.validation import (
    check_cameras,
    check_markers,
    check_reference,
    check_unique_together,
    coerce_column,
    normalize_table,
    table_length,
)

if TYPE_CHECKING:
    from .atpackage import AtPackage

# Projections table -> (its points table, the column of point rows).
POINT_TABLES: dict[str, tuple[str, str]] = {
    "auto_tie_projections": ("auto_tie_points", "tie_point_index"),
    "manual_tie_projections": ("manual_tie_points", "tie_point_index"),
    "marker_projections": ("markers", "marker_index"),
}
# Points table -> (its projections table, the column of point rows).
PROJECTION_TABLES: dict[str, tuple[str, str]] = {
    points: (projections, column)
    for projections, (points, column) in POINT_TABLES.items()
}
# Camera columns changed only together, through Camera.set_calibration.
_CALIBRATION_COLUMNS = frozenset(
    {"model", "model_name", "parameter_count", "parameter_description"}
)
_SET_CALIBRATION = "use Camera.set_calibration(model, parameters)"
# Marker columns that must agree: the reference is NULL exactly for IMAGE_ONLY.
_REFERENCE_COLUMNS = frozenset({"type", "position_prior", "position_covariance"})
# Parameters that Camera.distortion leaves out.
_INTRINSIC_PARAMETERS = frozenset({"f", "fx", "fy", "cx", "cy"})
# Component names of vectors in DataFrames, by column name (default "xyz").
_COMPONENTS = {"color": "rgb"}

type Rows = slice | np.ndarray


class StaleReferenceError(RuntimeError):
    """An item or sub-collection used after rows of its table were removed."""


# --- storage ------------------------------------------------------------------


class TableStore:
    """The columns of one table, owned by a block.

    ``layout`` counts row removals (which renumber rows); ``versions`` count
    the changes of each column, for the caches of derived indices.
    """

    __slots__ = ("columns", "layout", "length", "table", "versions")

    def __init__(self, table: Table, columns: Columns) -> None:
        self.table = table
        self.columns = dict(columns)
        self.length = table_length(columns)
        self.layout = 0
        self.versions = dict.fromkeys(self.columns, 0)

    def touch(self, *columns: str) -> None:
        for name in columns or self.versions:
            self.versions[name] += 1

    def stamp(self, column: str) -> tuple[int, int, int]:
        return (self.layout, self.length, self.versions[column])


class Groups:
    """Rows of a table grouped by an index column (CSR layout).

    Rows of group ``g`` are ``order[offsets[g]:offsets[g + 1]]``, in table
    order.
    """

    __slots__ = ("offsets", "order")

    def __init__(self, keys: np.ndarray, n_groups: int) -> None:
        keys = np.ma.getdata(keys).astype(np.int64, copy=False)
        self.order = np.argsort(keys, kind="stable")
        self.offsets = np.zeros(n_groups + 1, dtype=np.int64)
        np.cumsum(np.bincount(keys, minlength=n_groups), out=self.offsets[1:])

    def rows(self, group: int) -> np.ndarray:
        return self.order[self.offsets[group] : self.offsets[group + 1]]

    @property
    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)


def _readonly(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view


def _row_count(rows: Rows, length: int) -> int:
    return len(range(length)[rows]) if isinstance(rows, slice) else len(rows)


def _row_array(rows: Rows, length: int) -> np.ndarray:
    return np.arange(length)[rows] if isinstance(rows, slice) else rows


def _column_values(col: Col, array: np.ndarray, rows: Rows) -> np.ndarray:
    if col.kind is Kind.INT and col.nullable:
        return array[rows].copy()  # its mask would stay writeable in a view
    return _readonly(array[rows])


def _row_value(col: Col, array: np.ndarray, row: int) -> Any:
    match col.kind:
        case Kind.INT:
            if col.nullable and np.ma.getmaskarray(array)[row]:
                return None
            return int(np.ma.getdata(array)[row])
        case Kind.REAL:
            value = float(array[row])
            return None if col.nullable and np.isnan(value) else value
        case Kind.TIMESTAMP:
            value = array[row]
            return None if np.isnat(value) else value.astype(object)
        case Kind.VECTOR:
            value = array[row]
            if col.nullable and np.isnan(value).all():
                return None
            return _readonly(value)
        case _:
            return array[row]


# --- field descriptors --------------------------------------------------------


class Field:
    """A column, as an attribute of collections (array) and items (one value).

    ``readonly`` columns can't be assigned (a string says what to do
    instead); ``convert`` turns an item's non-NULL value into a richer type
    (e.g. :class:`MarkerType`).
    """

    __slots__ = ("column", "convert", "readonly")

    def __init__(
        self,
        column: str | None = None,
        *,
        readonly: bool | str = False,
        convert: Callable[[Any], Any] | None = None,
    ) -> None:
        self.column = column
        self.readonly = readonly
        self.convert = convert

    def __set_name__(self, owner: type, name: str) -> None:
        if self.column is None:
            self.column = name

    def column_of(self, obj: _View) -> str:
        assert self.column is not None
        return self.column

    def __get__(self, obj: _View | None, owner: type | None = None) -> Any:
        if obj is None:
            return self
        return obj._get(self.column_of(obj), self.convert)

    def __set__(self, obj: _View, value: Any) -> None:
        if self.readonly:
            hint = f"; {self.readonly}" if isinstance(self.readonly, str) else ""
            raise AttributeError(f"{self.column} can't be set directly{hint}")
        obj._set(self.column_of(obj), value)


class _PointIndexField(Field):
    """``tie_point_index`` or ``marker_index``, whichever the projections have."""

    __slots__ = ()

    def column_of(self, obj: _View) -> str:
        return POINT_TABLES[obj._table][1]


# --- views --------------------------------------------------------------------


class _View:
    __slots__ = ("_block", "_layout", "_table")

    _block: AtPackage
    _table: str
    _layout: int | None

    def _store(self) -> TableStore:
        store = self._block._stores[self._table]
        if self._layout is not None and store.layout != self._layout:
            raise StaleReferenceError(
                f"rows of {self._table} were removed since this "
                f"{type(self).__name__} was taken; take it again from the block"
            )
        return store

    def _get(self, column: str, convert: Callable[[Any], Any] | None) -> Any:
        raise NotImplementedError

    def _set(self, column: str, value: Any) -> None:
        raise NotImplementedError


class Item(_View):
    """Proxy of one row of a table (see the module docstring)."""

    __slots__ = ("_row",)

    def __init__(self, block: AtPackage, table: str, row: int, layout: int) -> None:
        self._block = block
        self._table = table
        self._row = row
        self._layout = layout

    @property
    def index(self) -> int:
        """Row number of the item in its table."""
        self._store()
        return self._row

    @property
    def block(self) -> AtPackage:
        return self._block

    def _get(self, column: str, convert: Callable[[Any], Any] | None) -> Any:
        store = self._store()
        col = store.table.by_name[column]
        value = _row_value(col, store.columns[column], self._row)
        return value if convert is None or value is None else convert(value)

    def _set(self, column: str, value: Any) -> None:
        self._store()
        assign(self._block, self._table, column, slice(self._row, self._row + 1),
               value, single=True)

    def _related[I: Item](self, cls: type[I], table: str, row: int) -> I:
        return cls(self._block, table, int(row), self._block._stores[table].layout)

    def _group[C: Collection[Any]](
        self, cls: type[C], table: str, column: str, n_groups_table: str
    ) -> C:
        groups = self._block._groups(table, column, n_groups_table)
        rows = groups.rows(self._row)
        return cls(self._block, table, rows, self._block._stores[table].layout)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Item)
            and other._block is self._block
            and other._table == self._table
            and other._row == self._row
            and other._layout == self._layout
        )

    def __hash__(self) -> int:
        return hash((id(self._block), self._table, self._row, self._layout))

    def __repr__(self) -> str:
        name = ""
        store = self._block._stores[self._table]
        if "name" in store.columns and store.layout == self._layout:
            name = f" {store.columns['name'][self._row]!r}"
        return f"<{type(self).__name__} {self._row}{name} of {self._table}>"


class Collection[ItemT: Item](_View):
    """Some rows of a table (see the module docstring).

    Indexing: an int gives an item; a name gives the item of that name
    (tables with a ``name`` column); a slice, a boolean mask or an array of
    positions gives a sub-collection. Positions count within the collection;
    :attr:`rows` gives the row numbers in the table.
    """

    __slots__ = ("_rows",)

    _item: ClassVar[type[Item]] = Item

    def __init__(
        self,
        block: AtPackage,
        table: str,
        rows: Rows | None = None,
        layout: int | None = None,
    ) -> None:
        self._block = block
        self._table = table
        self._rows: Rows = slice(None) if rows is None else rows
        # Whole-table collections follow the table; others are fixed rows.
        self._layout = None if rows is None else layout

    @property
    def block(self) -> AtPackage:
        return self._block

    @property
    def is_whole_table(self) -> bool:
        return self._layout is None

    def __len__(self) -> int:
        return _row_count(self._rows, self._store().length)

    @property
    def rows(self) -> np.ndarray:
        """Row numbers in the table, in collection order."""
        return _row_array(self._rows, self._store().length).copy()

    def _row_numbers(self) -> np.ndarray:
        return _row_array(self._rows, self._store().length)

    def _item_at(self, row: int) -> ItemT:
        store = self._store()
        return self._item(self._block, self._table, int(row), store.layout)  # type: ignore[return-value]

    def _sub(self, rows: Rows) -> Collection[ItemT]:
        store = self._store()
        return type(self)(self._block, self._table, rows, store.layout)

    def __iter__(self) -> Iterator[ItemT]:
        for row in self._row_numbers().tolist():
            yield self._item_at(row)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return self._by_name(key)
        if isinstance(key, (int, np.integer)):
            return self._item_at(self._row_numbers()[key])
        length = self._store().length
        if isinstance(key, slice):
            if isinstance(self._rows, slice):
                selected = range(length)[self._rows][key]
                if selected.step > 0:
                    start, stop, step = selected.start, selected.stop, selected.step
                    return self._sub(slice(start, stop, step))
            return self._sub(self._row_numbers()[key])
        if isinstance(key, Collection):
            raise TypeError("index a collection with positions or a mask, "
                            "not another collection")
        positions = np.asarray(key)
        if positions.dtype == bool:
            if positions.shape != (len(self),):
                raise IndexError(
                    f"boolean mask of shape {positions.shape} doesn't match "
                    f"{len(self)} rows"
                )
        elif positions.dtype.kind not in "iu" and positions.size:
            raise TypeError(f"can't index a collection with {positions.dtype}")
        return self._sub(self._row_numbers()[positions.astype(np.int64)
                                              if positions.dtype != bool
                                              else positions].reshape(-1))

    def _by_name(self, name: str) -> ItemT:
        store = self._store()
        if "name" not in store.columns:
            raise TypeError(f"rows of {self._table} have no names")
        rows = self._block._name_rows(self._table).get(name, ())
        if not self.is_whole_table:
            selected = set(self._row_numbers().tolist())
            rows = [r for r in rows if r in selected]
        if not rows:
            raise KeyError(name)
        if len(rows) > 1:
            raise ValueError(
                f"{len(rows)} rows of {self._table} are named {name!r} "
                f"(rows {rows[:5]}); index by position instead"
            )
        return self._item_at(rows[0])

    def _get(self, column: str, convert: Callable[[Any], Any] | None) -> Any:
        store = self._store()
        return _column_values(store.table.by_name[column], store.columns[column],
                              self._rows)

    def _set(self, column: str, value: Any) -> None:
        self._store()
        assign(self._block, self._table, column, self._rows, value, single=False)

    def _grouped[C: Collection[Any]](self, cls: type[C], table: str, column: str) -> C:
        """Rows of ``table`` whose ``column`` is a row of this collection."""
        keys = np.ma.getdata(self._block._stores[table].columns[column])
        if self.is_whole_table:
            rows = np.arange(len(keys))
        else:
            selected = np.zeros(self._store().length, dtype=bool)
            selected[self._row_numbers()] = True
            rows = np.flatnonzero(selected[keys])
        return cls(self._block, table, rows, self._block._stores[table].layout)

    def _referenced[C: Collection[Any]](
        self, cls: type[C], column: str, table: str
    ) -> C:
        """Rows of ``table`` that this collection's ``column`` refers to."""
        rows = np.ma.getdata(self._get(column, None)).astype(np.int64)
        return cls(self._block, table, rows, self._block._stores[table].layout)

    # --- rows ---------------------------------------------------------------

    def extend(self, columns: Mapping[str, Any]) -> Collection[ItemT]:
        """Append rows given as column name -> values; returns them.

        Checked like the columns of a new table (omitted nullable columns are
        NULL). Each call copies the table, so add many rows at once rather
        than one by one.
        """
        if not self.is_whole_table:
            raise TypeError(
                f"add rows to the whole table (block.{self._table}), not to a "
                "selection of it"
            )
        return extend(self._block, self._table, columns)

    def append(self, **values: Any) -> ItemT:
        """Append one row given as column=value; returns its item."""
        added = self.extend({name: [value] for name, value in values.items()})
        return added[0]

    def remove(self) -> None:
        """Remove these rows from the block (see :meth:`AtPackage.remove`)."""
        self._block.remove(self)

    def to_dataframe(self) -> Any:
        """The rows as a pandas DataFrame (needs pandas).

        Vectors are split into one column per component (``position_x``,
        ``position_y``, ...; ``color_r``, ...; covariances
        ``position_covariance_xx``, ``_xy``, ...); the index holds the row
        numbers.
        """
        try:
            import pandas as pd
        except ImportError as error:
            raise ImportError(
                "to_dataframe() needs pandas: pip install 'atpackage[pandas]'"
            ) from error
        store = self._store()
        data: dict[str, Any] = {}
        for col in store.table.columns:
            values = store.columns[col.name][self._rows]
            if col.kind is Kind.VECTOR:
                names = _COMPONENTS.get(col.name, "xyz")
                flat = values.reshape(len(values), col.size)
                if len(col.shape) == 1:
                    suffixes = [names[i] for i in range(col.shape[0])]
                else:
                    suffixes = [names[i] + names[j] for i in range(col.shape[0])
                                for j in range(col.shape[1])]
                for i, suffix in enumerate(suffixes):
                    data[f"{col.name}_{suffix}"] = flat[:, i]
            elif col.kind is Kind.INT and col.nullable:
                data[col.name] = pd.arrays.IntegerArray(
                    np.ma.getdata(values).copy(), np.ma.getmaskarray(values).copy()
                )
            else:
                data[col.name] = values.copy()
        index = pd.Index(self._row_numbers(), name="row")
        return pd.DataFrame(data, index=index)

    def __repr__(self) -> str:
        what = "table" if self.is_whole_table else "rows"
        return f"<{type(self).__name__}: {len(self)} {what} of {self._table}>"


# --- changes ------------------------------------------------------------------


def assign(
    block: AtPackage, table: str, column: str, rows: Rows, value: Any, *, single: bool
) -> None:
    """Check ``value`` for ``table.column`` at ``rows`` and write it."""
    store = block._stores[table]
    col = store.table.by_name[column]
    if store.table is CAMERAS and column in _CALIBRATION_COLUMNS:
        raise AttributeError(
            f"{column} can't be set alone; use Camera.set_calibration(model, "
            "parameters)"
        )
    n = _row_count(rows, store.length)
    new = coerce_column(store.table, col, [value] if single else value, n)
    for ref in REFERENCES:
        if ref.table == table and ref.column == column:
            check_reference(table, column, new, block._stores[ref.target].length,
                            ref.target)
    is_camera = store.table is CAMERAS
    is_reference = store.table is MARKERS and column in _REFERENCE_COLUMNS
    is_unique = any(column in group for group in store.table.unique_together)
    if is_camera or is_reference or is_unique:
        trial = dict(store.columns)
        trial[column] = trial[column].copy()
        trial[column][rows] = new
        if is_camera:
            check_cameras(trial)
        if is_reference:
            check_markers(trial)
        if is_unique:
            check_unique_together(store.table, trial)
    store.columns[column][rows] = new
    store.touch(column)


def set_reference(
    block: AtPackage,
    table: str,
    rows: Rows,
    marker_type: Any,
    position_prior: Any,
    position_covariance: Any,
    *,
    single: bool,
) -> None:
    """Write the type and reference columns of markers together, checked."""
    store = block._stores[table]
    n = _row_count(rows, store.length)
    values = {
        "type": marker_type,
        "position_prior": position_prior,
        "position_covariance": position_covariance,
    }
    trial = dict(store.columns)
    for column, value in values.items():
        new = coerce_column(
            store.table, store.table.by_name[column], [value] if single else value, n
        )
        trial[column] = trial[column].copy()
        trial[column][rows] = new
    check_markers(trial)
    for column in values:
        store.columns[column] = trial[column]
    store.touch(*values)


def extend(block: AtPackage, table: str, columns: Mapping[str, Any]) -> Collection[Any]:
    store = block._stores[table]
    new = normalize_table(store.table, columns)
    for ref in REFERENCES:
        if ref.table == table:
            check_reference(table, ref.column, new[ref.column],
                            block._stores[ref.target].length, ref.target)
    unique_columns = {name for group in store.table.unique_together for name in group}
    if unique_columns:  # the new rows against the old ones too
        combined = {
            name: np.concatenate([np.ma.getdata(store.columns[name]),
                                  np.ma.getdata(new[name])])
            for name in unique_columns
        }
        check_unique_together(store.table, combined, added_from=store.length)
    start = store.length
    for name, values in new.items():
        old = store.columns[name]
        if isinstance(old, np.ma.MaskedArray) or isinstance(values, np.ma.MaskedArray):
            store.columns[name] = np.ma.concatenate([old, values])
        else:
            store.columns[name] = np.concatenate([old, values])
    store.length += table_length(new)
    store.touch()
    return block._collection(table, slice(start, store.length))


def remove(block: AtPackage, table: str, rows: np.ndarray) -> None:
    """Remove ``rows`` of ``table``, with the projections referring to them."""
    stores = block._stores
    removed = {table: np.zeros(stores[table].length, dtype=bool)}
    removed[table][rows] = True
    pending = [table]
    while pending:
        target = pending.pop()
        for ref in REFERENCES:
            if ref.target != target:
                continue
            keys = np.ma.getdata(stores[ref.table].columns[ref.column])
            hit = removed[target][keys.astype(np.int64)]
            if ref.table in removed:
                hit &= ~removed[ref.table]
            if not hit.any():
                continue
            if not ref.cascade:
                raise ValueError(
                    f"{int(hit.sum())} rows of {ref.table} refer to the {target} "
                    f"to remove ({ref.column}); remove or change them first"
                )
            removed[ref.table] = removed.get(
                ref.table, np.zeros(len(keys), dtype=bool)
            ) | hit
            pending.append(ref.table)

    new_rows = {}
    for name, mask in removed.items():
        keep = ~mask
        new_rows[name] = np.cumsum(keep) - 1
        store = stores[name]
        store.columns = {col: values[keep] for col, values in store.columns.items()}
        store.length = int(keep.sum())
        store.layout += 1
        store.touch()
    for ref in REFERENCES:
        if ref.target in new_rows:
            store = stores[ref.table]
            keys = store.columns[ref.column]
            remapped = new_rows[ref.target][np.ma.getdata(keys).astype(np.int64)]
            store.columns[ref.column] = remapped.astype(keys.dtype)
            store.touch(ref.column)


# --- typed collections and items ----------------------------------------------


class _CameraFields:
    __slots__ = ()
    name = Field()
    model_key = Field("model", readonly=_SET_CALIBRATION)
    model_name = Field(readonly=_SET_CALIBRATION)
    parameter_count = Field(readonly=_SET_CALIBRATION)
    parameter_description = Field(readonly=_SET_CALIBRATION)
    width = Field()
    height = Field()
    parameters = Field()
    sensor_pixel_size = Field()


class Camera(_CameraFields, Item):
    """A camera (sensor): its model, image size and calibration parameters."""

    __slots__ = ()

    @property
    def model(self) -> CameraDistortionModel:
        """The camera model: a well-known one, INVALID, or a custom one."""
        key = self.model_key
        if key == CUSTOM_MODEL_KEY:
            return CameraDistortionModel(
                key, self.model_name, self.parameter_count, self.parameter_description
            )
        return PREDEFINED_MODELS[key]

    @property
    def parameter_dict(self) -> dict[str, float]:
        """Parameters by name (empty for an INVALID model)."""
        names = self.model.parameter_names
        return dict(zip(names, self.parameters.tolist(), strict=True)) if names else {}

    @property
    def focal(self) -> float:
        """Focal length in pixels: ``f``, or ``fx`` when it equals ``fy``.

        Raises ValueError for a model with ``fx != fy`` or no focal length;
        use :attr:`parameter_dict` there.
        """
        values = self.parameter_dict
        if "f" in values:
            return values["f"]
        if "fx" in values and values["fx"] == values.get("fy"):
            return values["fx"]
        raise ValueError(
            f"camera {self.name!r} ({self.model.name}) has no single focal length"
        )

    @property
    def principal_point(self) -> np.ndarray:
        """``(cx, cy)`` in pixels, shape (2,) (OpenCV pixel convention)."""
        values = self.parameter_dict
        if "cx" not in values or "cy" not in values:
            raise ValueError(
                f"camera {self.name!r} ({self.model.name}) has no principal point"
            )
        return np.array([values["cx"], values["cy"]])

    @property
    def distortion(self) -> np.ndarray:
        """The parameters after the focal length and principal point, in order.

        Everything but ``f``, ``fx``, ``fy``, ``cx`` and ``cy``, so it holds
        skew and affinity terms too (``s``, ``b1``, ``b2``). For ``METASHAPE``:
        k1, k2, k3, k4, p1, p2, b1, b2. Raises ValueError for a model without
        a principal point.
        """
        names = self.model.parameter_names
        if "cx" not in names or "cy" not in names:
            raise ValueError(
                f"camera {self.name!r} ({self.model.name}) has no principal point"
            )
        keep = [name not in _INTRINSIC_PARAMETERS for name in names]
        return np.asarray(self.parameters, dtype=np.float64)[keep]

    def set_calibration(
        self,
        model: CameraDistortionModelType | CameraDistortionModel | int,
        parameters: Any,
    ) -> None:
        """Change the model and its parameters together.

        ``model`` is a :class:`CameraDistortionModelType`, a
        :class:`CameraDistortionModel` (e.g. from
        :meth:`CameraDistortionModel.custom`) or the key of a predefined model.
        """
        store = self._store()
        model = camera_model(model)
        values = coerce_column(CAMERAS, CAMERAS.by_name["parameters"], [parameters], 1)
        count = model.number_of_parameters
        trial = {name: array.copy() for name, array in store.columns.items()}
        row = self._row
        trial["model"][row] = model.key
        trial["model_name"][row] = model.name
        trial["parameter_count"][row] = len(values[0]) if count is None else count
        trial["parameter_description"][row] = model.parameter_description
        trial["parameters"][row] = values[0]
        check_cameras(trial)
        store.columns = trial
        store.touch(*_CALIBRATION_COLUMNS, "parameters")

    @property
    def images(self) -> Images:
        """Images taken with this camera."""
        return self._group(Images, "images", "camera_index", "cameras")


class Cameras(_CameraFields, Collection[Camera]):
    __slots__ = ()
    _item = Camera

    @property
    def models(self) -> list[CameraDistortionModel]:
        return [camera.model for camera in self]

    @property
    def images(self) -> Images:
        """Images taken with these cameras."""
        return self._grouped(Images, "images", "camera_index")


class _ImageFields:
    __slots__ = ()
    name = Field()
    path = Field()
    camera_index = Field()
    position = Field()
    position_prior = Field()
    position_covariance = Field()
    rotation = Field()
    rotation_prior = Field()
    rotation_covariance = Field()
    timestamp = Field()
    strip_index = Field()


class Image(_ImageFields, Item):
    """An image: its camera, pose (camera -> world) and measurements."""

    __slots__ = ()

    @property
    def camera(self) -> Camera:
        return self._related(Camera, "cameras", self.camera_index)

    @property
    def rotation_matrix(self) -> np.ndarray:
        """Camera -> world rotation matrix (3, 3)."""
        return Rotation.from_rotvec(self.rotation).as_matrix()

    def opk(self, *, degrees: bool = True) -> np.ndarray:
        """Omega, phi, kappa of the rotation (see :mod:`atpackage.rotation`)."""
        return camera_rotvec_to_opk(self.rotation, degrees=degrees).reshape(3)

    @property
    def auto_tie_projections(self) -> Projections:
        return self._group(Projections, "auto_tie_projections", "image_index", "images")

    @property
    def manual_tie_projections(self) -> Projections:
        return self._group(
            Projections, "manual_tie_projections", "image_index", "images"
        )

    @property
    def marker_projections(self) -> Projections:
        return self._group(Projections, "marker_projections", "image_index", "images")


class Images(_ImageFields, Collection[Image]):
    __slots__ = ()
    _item = Image

    @property
    def cameras(self) -> Cameras:
        """The camera of each image (one row per image, repeated)."""
        return self._referenced(Cameras, "camera_index", "cameras")

    @property
    def rotation_matrix(self) -> np.ndarray:
        """Camera -> world rotation matrices (N, 3, 3)."""
        rotation = self.rotation
        if len(rotation) == 0:
            return np.zeros((0, 3, 3))
        return Rotation.from_rotvec(rotation).as_matrix()

    def opk(self, *, degrees: bool = True) -> np.ndarray:
        """Omega, phi, kappa of the rotations (N, 3)."""
        rotation = self.rotation
        if len(rotation) == 0:
            return np.zeros((0, 3))
        return camera_rotvec_to_opk(rotation, degrees=degrees).reshape(-1, 3)

    @property
    def auto_tie_projections(self) -> Projections:
        return self._grouped(Projections, "auto_tie_projections", "image_index")

    @property
    def manual_tie_projections(self) -> Projections:
        return self._grouped(Projections, "manual_tie_projections", "image_index")

    @property
    def marker_projections(self) -> Projections:
        return self._grouped(Projections, "marker_projections", "image_index")


class _PointItem(Item):
    __slots__ = ()

    @property
    def projections(self) -> Projections:
        """Measurements of this point in images."""
        table, column = PROJECTION_TABLES[self._table]
        return self._group(Projections, table, column, self._table)

    @property
    def projection_count(self) -> int:
        table, column = PROJECTION_TABLES[self._table]
        groups = self._block._groups(table, column, self._table)
        return int(groups.offsets[self._row + 1] - groups.offsets[self._row])

    def set_projection(self, image: Image | int | str, position: Any) -> Projection:
        """Measure this point in ``image`` at pixel ``position`` (x, y).

        Replaces the measurement of the point in that image if there is one,
        otherwise adds it. ``image`` is an :class:`Image` of this block, its
        row number or its name. Returns the measurement. Raises ``ValueError``
        if the point already has several measurements in that image (tie
        projections may; a marker has at most one per image).
        """
        self._store()
        image_row = self._image_row(image)
        table, column = PROJECTION_TABLES[self._table]
        measured = self._group(Projections, table, column, self._table)
        hits = measured.rows[measured.image_index == image_row]
        if len(hits) > 1:
            raise ValueError(
                f"{self!r} has {len(hits)} measurements in image {image_row} "
                f"(rows {hits.tolist()} of {table}); remove the extra ones first"
            )
        if len(hits) == 1:
            row = int(hits[0])
            assign(self._block, table, "position", slice(row, row + 1), position,
                   single=True)
            return self._related(Projection, table, row)
        projections = Projections(self._block, table)
        added = projections.append(
            image_index=image_row, **{column: self._row}, position=position
        )
        return added  # type: ignore[return-value]

    def _image_row(self, image: Image | int | str) -> int:
        images = self._block.images
        if isinstance(image, Image):
            if image.block is not self._block:
                raise ValueError(f"{image!r} belongs to another block")
            return image.index
        if isinstance(image, str):
            return images[image].index
        if isinstance(image, (int, np.integer)) and not isinstance(image, bool):
            if not 0 <= image < len(images):
                raise IndexError(
                    f"image row {image} out of range for {len(images)} images"
                )
            return int(image)
        kind = type(image).__name__
        raise TypeError(f"image must be an Image, a row number or a name, not {kind}")


class _PointCollection[ItemT: Item](Collection[ItemT]):
    __slots__ = ()

    @property
    def projections(self) -> Projections:
        """Measurements of these points in images."""
        table, column = PROJECTION_TABLES[self._table]
        return self._grouped(Projections, table, column)

    @property
    def projection_count(self) -> np.ndarray:
        """Number of image measurements of each point."""
        table, column = PROJECTION_TABLES[self._table]
        counts = self._block._groups(table, column, self._table).counts
        return counts[self._rows]


class _TiePointFields:
    __slots__ = ()
    position = Field()
    color = Field()


class TiePoint(_TiePointFields, _PointItem):
    """A tie point: world position, color and its image measurements."""

    __slots__ = ()

    @property
    def track_length(self) -> int:
        """Number of images measuring the point."""
        return self.projection_count


class TiePoints(_TiePointFields, _PointCollection[TiePoint]):
    __slots__ = ()
    _item = TiePoint

    @property
    def track_length(self) -> np.ndarray:
        """Number of images measuring each point."""
        return self.projection_count


class _MarkerFields:
    __slots__ = ()
    name = Field()
    type = Field(convert=MarkerType)
    position = Field()
    position_prior = Field()
    position_covariance = Field()


class Marker(_MarkerFields, _PointItem):
    """A control, check or image-only marker (see :class:`MarkerType`).

    ``position_prior`` and ``position_covariance`` are None exactly for
    IMAGE_ONLY markers; change the type to or from IMAGE_ONLY with
    :meth:`set_reference`.
    """

    __slots__ = ()

    def set_reference(
        self,
        type: MarkerType | int,
        position_prior: Any = None,
        position_covariance: Any = None,
    ) -> None:
        """Change the type and the reference coordinates together.

        IMAGE_ONLY takes no reference (both None); the other types need both,
        e.g. ``marker.set_reference(MarkerType.XYZ_CHECK, xyz, covariance)``.
        """
        self._store()
        set_reference(self._block, self._table, slice(self._row, self._row + 1),
                      type, position_prior, position_covariance, single=True)


class Markers(_MarkerFields, _PointCollection[Marker]):
    __slots__ = ()
    _item = Marker

    def set_reference(
        self,
        type: Any,
        position_prior: Any = None,
        position_covariance: Any = None,
    ) -> None:
        """:meth:`Marker.set_reference` for every row; one value is repeated."""
        self._store()
        set_reference(self._block, self._table, self._rows, type, position_prior,
                      position_covariance, single=False)


class _ProjectionFields:
    __slots__ = ()
    image_index = Field()
    point_index = _PointIndexField()
    position = Field()


class Projection(_ProjectionFields, Item):
    """A measurement of a point in an image (pixel coordinates)."""

    __slots__ = ()

    @property
    def image(self) -> Image:
        return self._related(Image, "images", self.image_index)

    @property
    def point(self) -> TiePoint | Marker:
        table = POINT_TABLES[self._table][0]
        cls = Marker if table == "markers" else TiePoint
        return self._related(cls, table, self.point_index)


class Projections(_ProjectionFields, Collection[Projection]):
    __slots__ = ()
    _item = Projection

    @property
    def images(self) -> Images:
        """The image of each measurement (one row per measurement)."""
        return self._referenced(Images, "image_index", "images")

    @property
    def points(self) -> TiePoints | Markers:
        """The point of each measurement (one row per measurement)."""
        table, column = POINT_TABLES[self._table]
        cls = Markers if table == "markers" else TiePoints
        return self._referenced(cls, column, table)


COLLECTION_TYPES: dict[str, type[Collection[Any]]] = {
    "cameras": Cameras,
    "images": Images,
    "auto_tie_points": TiePoints,
    "auto_tie_projections": Projections,
    "manual_tie_points": TiePoints,
    "manual_tie_projections": Projections,
    "markers": Markers,
    "marker_projections": Projections,
}
