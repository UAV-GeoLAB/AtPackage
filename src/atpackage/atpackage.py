from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from typing import Any

import numpy as np
from pyproj import CRS

from .collections import (
    COLLECTION_TYPES,
    Cameras,
    Collection,
    Groups,
    Images,
    Item,
    Markers,
    Projections,
    StaleReferenceError,
    TableStore,
    TiePoints,
)
from .collections import remove as _remove_rows
from .crs import CrsLike, as_spatial_ref_sys, check_block_crs, to_pyproj
from .io import PackageData
from .io import atpackage as atpackage_io
from .io import metashape as metashape_io
from .io import opf as opf_io
from .schema.geopackage import UNDEFINED_CARTESIAN
from .schema.tables import DATA_TABLES, TABLES_BY_NAME, select_tables
from .schema.validation import check_metadata_item, validate_metadata, validate_package


class Metadata(MutableMapping[str, str]):
    """Key-value block metadata; keys starting with ``"atpackage."`` are reserved."""

    __slots__ = ("_items",)

    def __init__(self, items: Mapping[str, str] | None = None) -> None:
        self._items = validate_metadata(items)

    def __getitem__(self, key: str) -> str:
        return self._items[key]

    def __setitem__(self, key: str, value: str) -> None:
        check_metadata_item(key, value)
        self._items[key] = value

    def __delitem__(self, key: str) -> None:
        del self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"Metadata({self._items!r})"


class AtPackage:
    """In-memory photogrammetric block: columnar tables with an object API.

    The tables are read and changed through collections and items, e.g.
    ``block.images.position`` (an ``(N, 3)`` array), ``block.images[0]``,
    ``block.auto_tie_points[42].projections``; see :mod:`atpackage.collections`.
    """

    def __init__(
        self,
        *,
        cameras: Mapping[str, Any] | None = None,
        images: Mapping[str, Any] | None = None,
        auto_tie_points: Mapping[str, Any] | None = None,
        auto_tie_projections: Mapping[str, Any] | None = None,
        manual_tie_points: Mapping[str, Any] | None = None,
        manual_tie_projections: Mapping[str, Any] | None = None,
        markers: Mapping[str, Any] | None = None,
        marker_projections: Mapping[str, Any] | None = None,
        metadata: Mapping[str, str] | None = None,
        crs: CrsLike | None = None,
    ) -> None:
        """Every table is optional; missing tables start empty.

        A table is a mapping of column name -> values (lists or arrays; see
        :mod:`atpackage.schema.tables` for the columns and their types).
        Vectors are given as ``(N, 3)`` (or ``(N, 2)``, ``(N, 3, 3)``) arrays,
        NULL as NaN rows or ``None``; omitted nullable columns are NULL. For a
        well-known camera model only ``model`` is needed; a CUSTOM one needs
        ``model_name`` and ``parameter_description`` too. The values are
        copied and checked, references between tables included.

        ``metadata`` is user key-value metadata; keys starting with
        ``"atpackage."`` are reserved. ``crs`` is the block CRS of world X, Y,
        Z, as a :class:`SpatialRefSys` or anything pyproj accepts: a compound
        CRS such as ``"EPSG:2180+9651"`` (or a ``pyproj.crs.CompoundCRS``), a
        3D CRS such as geocentric ``"EPSG:4978"`` or a topocentric WKT2, or a
        2D CRS when the height reference is unknown. ``None`` (the default)
        leaves the block unreferenced. See :mod:`atpackage.crs`.
        """
        tables = validate_package({
            "cameras": cameras,
            "images": images,
            "auto_tie_points": auto_tie_points,
            "auto_tie_projections": auto_tie_projections,
            "manual_tie_points": manual_tie_points,
            "manual_tie_projections": manual_tie_projections,
            "markers": markers,
            "marker_projections": marker_projections,
        })
        self._stores = {
            name: TableStore(TABLES_BY_NAME[name], columns)
            for name, columns in tables.items()
        }
        self._metadata = Metadata(metadata)
        self._cache: dict[tuple[str, ...], tuple[Any, Any]] = {}
        self.crs = crs  # type: ignore[assignment]

    @classmethod
    def from_package_data(cls, data: PackageData) -> AtPackage:
        """Build a block from what a reader of :mod:`atpackage.io` returned."""
        return cls(**data.tables, metadata=data.metadata, crs=data.crs)

    # --- tables -----------------------------------------------------------

    @property
    def cameras(self) -> Cameras:
        return Cameras(self, "cameras")

    @property
    def images(self) -> Images:
        return Images(self, "images")

    @property
    def auto_tie_points(self) -> TiePoints:
        return TiePoints(self, "auto_tie_points")

    @property
    def auto_tie_projections(self) -> Projections:
        return Projections(self, "auto_tie_projections")

    @property
    def manual_tie_points(self) -> TiePoints:
        return TiePoints(self, "manual_tie_points")

    @property
    def manual_tie_projections(self) -> Projections:
        return Projections(self, "manual_tie_projections")

    @property
    def markers(self) -> Markers:
        return Markers(self, "markers")

    @property
    def marker_projections(self) -> Projections:
        return Projections(self, "marker_projections")

    def table(self, name: str) -> Collection[Any]:
        """The whole table ``name`` as a collection, e.g. ``block.table("markers")``."""
        if name not in COLLECTION_TYPES:
            raise KeyError(f"unknown table {name!r}")
        return COLLECTION_TYPES[name](self, name)

    def columns(self, name: str) -> dict[str, np.ndarray]:
        """Read-only arrays of every column of table ``name``."""
        store = self._stores[name]
        result = {}
        for column, values in store.columns.items():
            if isinstance(values, np.ma.MaskedArray):
                result[column] = values.copy()
            else:
                view = values.view()
                view.flags.writeable = False
                result[column] = view
        return result

    @property
    def metadata(self) -> Metadata:
        """User metadata, a mutable mapping of str -> str."""
        return self._metadata

    @metadata.setter
    def metadata(self, items: Mapping[str, str]) -> None:
        self._metadata = Metadata(items)

    @property
    def crs(self) -> CRS | None:
        """Block CRS of world X, Y, Z; ``None`` if the block is unreferenced."""
        return to_pyproj(self._crs)

    @crs.setter
    def crs(self, crs: CrsLike | None) -> None:
        srs = UNDEFINED_CARTESIAN if crs is None else as_spatial_ref_sys(crs)
        check_block_crs(srs)
        self._crs = srs

    # --- changes ----------------------------------------------------------

    def remove(self, selection: Collection[Any] | Item) -> None:
        """Remove rows from the block.

        ``selection`` is an item or a collection of this block, e.g.
        ``block.remove(block.auto_tie_points[block.auto_tie_points.track_length
        < 3])``. The projections of removed images and points are removed too,
        and the row numbers in the other projections are updated. Removing a
        camera that images still use is refused. Items and sub-collections of
        the changed tables taken before become stale.
        """
        if selection.block is not self:
            raise ValueError("the selection belongs to another block")
        if isinstance(selection, Item):
            rows = np.array([selection.index])
        else:
            rows = selection.rows
        _remove_rows(self, selection._table, rows)

    def validate(self) -> None:
        """Check every table and the references between them again."""
        validate_package({name: store.columns for name, store in self._stores.items()})

    # --- derived indices (cached) -----------------------------------------

    def _groups(self, table: str, column: str, target: str) -> Groups:
        """Rows of ``table`` grouped by ``column`` (rows of ``target``)."""
        store = self._stores[table]
        stamp = (store.stamp(column), self._stores[target].length)
        key = ("groups", table, column)
        cached = self._cache.get(key)
        if cached is None or cached[0] != stamp:
            groups = Groups(store.columns[column], self._stores[target].length)
            self._cache[key] = (stamp, groups)
            return groups
        return cached[1]

    def _name_rows(self, table: str) -> dict[str, list[int]]:
        """Rows of ``table`` by name."""
        store = self._stores[table]
        stamp = store.stamp("name")
        key = ("names", table)
        cached = self._cache.get(key)
        if cached is None or cached[0] != stamp:
            rows: dict[str, list[int]] = {}
            for row, name in enumerate(store.columns["name"].tolist()):
                rows.setdefault(name, []).append(row)
            self._cache[key] = (stamp, rows)
            return rows
        return cached[1]

    def _collection(self, table: str, rows: Any) -> Collection[Any]:
        return COLLECTION_TYPES[table](self, table, rows, self._stores[table].layout)

    def __repr__(self) -> str:
        sizes = ", ".join(
            f"{name}={store.length}"
            for name, store in self._stores.items()
            if store.length
        )
        crs = self.crs
        where = "" if crs is None else f", crs={crs.name!r}"
        return f"AtPackage({sizes}{where})"

    # --- io ---------------------------------------------------------------

    @classmethod
    def from_atpackage(cls, path: str | os.PathLike[str]) -> AtPackage:
        """Load a package from an ``.at.gpkg`` file."""
        return cls.from_package_data(atpackage_io.read_atpackage(path))

    @classmethod
    def from_opf(cls, path: str | os.PathLike[str]) -> AtPackage:
        """Load the calibration of a Pix4D OPF project (``project.opf`` or its folder).

        See :func:`atpackage.io.opf.read_opf` for what is read and how.
        """
        return cls.from_package_data(opf_io.read_opf(path))

    @classmethod
    def from_metashape(
        cls,
        path: str | os.PathLike[str],
        chunk_name: str | None = None,
        crs: str = "enu",
        geoids_dir: str | os.PathLike[str] | None = None,
    ) -> AtPackage:
        """Load one chunk of an Agisoft Metashape project (``.psx``).

        Needs the ``Metashape`` module. ``crs`` is ``"enu"``, ``"ecef"`` or
        ``"crs"``; see :func:`atpackage.io.metashape.read_chunk`.

        ``geoids_dir`` is a folder of geoid grids to register first, e.g.
        ``"C:/Program Files/Agisoft/Metashape Pro/geoids"``. The stand-alone
        ``Metashape`` module ships no geoids, and a transformation to a CRS
        whose heights need a missing grid crashes Python instead of raising.
        """
        data = metashape_io.read_metashape(
            path, chunk_name, crs, geoids_dir=geoids_dir  # type: ignore[arg-type]
        )
        return cls.from_package_data(data)

    def to_atpackage(
        self,
        path: str | os.PathLike[str],
        *,
        tables: Iterable[str] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Save the package to an ``.at.gpkg`` file (a GeoPackage).

        ``tables`` names the tables to write, e.g.
        ``{"cameras", "images", "markers"}``; ``None`` (the default) writes all.
        The tables a selected table refers to are written too (``images``
        brings ``cameras``, ``marker_projections`` brings ``images`` and
        ``markers``, ...; see :func:`atpackage.schema.tables.select_tables`), and
        so is the metadata. The other tables exist in the file but are empty.
        The tables are checked again before writing.
        """
        selected = (
            {table.name for table in DATA_TABLES}
            if tables is None
            else select_tables(tables)
        )
        data = {
            name: store.columns
            for name, store in self._stores.items()
            if name in selected
        }
        atpackage_io.write_atpackage(
            path, data, dict(self._metadata), self._crs, overwrite=overwrite
        )


__all__ = ["AtPackage", "Metadata", "StaleReferenceError"]
