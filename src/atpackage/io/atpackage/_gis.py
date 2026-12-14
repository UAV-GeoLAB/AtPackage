"""GeoPackage layers derived from the package data for display in GIS software.

GIS software can't decode the float64 blobs of the data tables, so these
layers repeat the essentials as plain columns plus a Point Z geometry. They
are rebuilt from the data tables on every write.

Coordinates are in the GIS CRS of the block (see :mod:`atpackage.crs`): for a
geocentric or topocentric block, ``position_x/y/z`` are WGS 84 longitude,
latitude and ellipsoidal height, and omega-phi-kappa refer to the local
east-north-up frame at each image; otherwise they are the block's own
coordinates and axes.
"""

from __future__ import annotations

import sqlite3

import numpy as np

from ...crs import (
    gis_crs,
    is_geocentric_or_topocentric,
    to_gis_coordinates,
    world_to_ecef,
)
from ...rotation import camera_rotvec_to_opk, ecef_to_enu
from ...schema.geopackage import SpatialRefSys, point_z_geometries, update_contents
from ...schema.tables import (
    GIS_IMAGES,
    GIS_MARKERS,
    MARKERS,
    Columns,
    Table,
    null_rows,
)


def _xyz_columns(prefix: str, xyz: np.ndarray) -> dict[str, np.ndarray]:
    return {f"{prefix}_{axis}": xyz[:, i].copy() for i, axis in enumerate("xyz")}


def _geometries(xyz: np.ndarray, srs_id: int) -> np.ndarray:
    geometries = np.empty(len(xyz), dtype=object)
    geometries[:] = point_z_geometries(xyz, srs_id)
    return geometries


def gis_images_columns(images: Columns, crs: SpatialRefSys) -> Columns:
    """Build the GIS_IMAGES layer from a valid images table."""
    position = to_gis_coordinates(images["position"], crs).reshape(-1, 3)
    world_to_local = None
    if is_geocentric_or_topocentric(crs) and len(position):
        ecef_to_local = ecef_to_enu(position[:, 0], position[:, 1], degrees=True)
        world_to_local = ecef_to_local * world_to_ecef(crs)
    opk = camera_rotvec_to_opk(
        images["rotation"], degrees=True, world_to_local=world_to_local
    ).reshape(-1, 3)
    srs_id = gis_crs(crs).srs_id
    return {
        "geom": _geometries(position, srs_id),
        "name": images["name"].copy(),
        "path": images["path"].copy(),
        "camera_index": images["camera_index"].copy(),
        "timestamp": images["timestamp"].copy(),
        "strip_index": images["strip_index"].copy(),
        **_xyz_columns("position", position),
        "rotation_omega": opk[:, 0].copy(),
        "rotation_phi": opk[:, 1].copy(),
        "rotation_kappa": opk[:, 2].copy(),
    }


def _gis_xyz(markers: Columns, column: str, crs: SpatialRefSys) -> np.ndarray:
    """``markers[column]`` in GIS coordinates, (N, 3); NaN rows where NULL."""
    present = ~null_rows(MARKERS.by_name[column], markers[column])
    xyz = np.full((len(present), 3), np.nan)
    if present.any():
        xyz[present] = to_gis_coordinates(markers[column][present], crs).reshape(-1, 3)
    return xyz


def gis_markers_columns(markers: Columns, crs: SpatialRefSys) -> Columns:
    """Build the GIS_MARKERS layer from a valid markers table.

    A marker without a position gets NULL ``position_x/y/z`` and its geometry
    at the prior; one without a prior gets NULL ``position_prior_x/y/z``.
    Markers with neither are left out.
    """
    position = _gis_xyz(markers, "position", crs)
    prior = _gis_xyz(markers, "position_prior", crs)
    has_position = ~np.isnan(position).all(axis=1)
    keep = has_position | ~np.isnan(prior).all(axis=1)
    position, prior, has_position = position[keep], prior[keep], has_position[keep]
    geometry = np.where(has_position[:, None], position, prior)
    srs_id = gis_crs(crs).srs_id
    return {
        "geom": _geometries(geometry, srs_id),
        "name": markers["name"][keep],
        "type": markers["type"][keep],
        **_xyz_columns("position", position),
        **_xyz_columns("position_prior", prior),
    }


def _replace_layer(
    con: sqlite3.Connection, table: Table, columns: Columns, xy: np.ndarray
) -> None:
    """Replace the rows of ``table``; ``xy`` are the geometry coordinates."""
    extent = None
    if len(xy):
        extent = (*xy[:, :2].min(axis=0).tolist(), *xy[:, :2].max(axis=0).tolist())
    with con:
        con.execute(f"DELETE FROM {table.name}")
    table.write(con, columns)
    with con:
        update_contents(con, table.name, extent)


def write_gis_images(
    con: sqlite3.Connection, images: Columns, crs: SpatialRefSys
) -> None:
    """Replace the GIS_IMAGES layer with one built from ``images``."""
    columns = gis_images_columns(images, crs)
    xy = np.column_stack([columns["position_x"], columns["position_y"]])
    _replace_layer(con, GIS_IMAGES, columns, xy)


def write_gis_markers(
    con: sqlite3.Connection, markers: Columns, crs: SpatialRefSys
) -> None:
    """Replace the GIS_MARKERS layer with one built from ``markers``."""
    columns = gis_markers_columns(markers, crs)
    # Where the geometry is: the position, or the prior when it's missing.
    has_position = ~np.isnan(columns["position_x"])
    xy = np.where(
        has_position[:, None],
        np.column_stack([columns["position_x"], columns["position_y"]]),
        np.column_stack([columns["position_prior_x"], columns["position_prior_y"]]),
    )
    _replace_layer(con, GIS_MARKERS, columns, xy)
