import sqlite3
import struct

import numpy as np
import pytest

from atpackage.io.atpackage._gis import (
    gis_images_columns,
    gis_markers_columns,
    write_gis_images,
    write_gis_markers,
)
from atpackage.schema.geopackage import (
    APPLICATION_ID,
    UNDEFINED_CARTESIAN,
    USER_VERSION,
    SpatialRefSys,
)
from atpackage.schema.tables import (
    GIS_IMAGES,
    GIS_MARKERS,
    GIS_TABLES,
    IMAGES,
    MARKERS,
    create_all,
)
from atpackage.schema.validation import normalize_table

PUWG_1992 = SpatialRefSys("ETRF2000-PL / CS92", 2180, "EPSG", 2180, "PROJCS[...]")


def images_columns() -> dict:
    return normalize_table(IMAGES, {
        "name": ["nadir", "south_up"],
        "path": ["a.jpg", "b.jpg"],
        "camera_index": [0, 0],
        "position": [[500000, 5800000, 300], [500100, 5800050, 301.5]],
        # Both nadir. pi about X: image top points north (+Y) -> kappa 0.
        # pi about Y: camera y (down) -> +Y, so image top points south -> kappa 180.
        "rotation": [[np.pi, 0, 0], [0, np.pi, 0]],
        "timestamp": ["2024-05-01T10:00:00.250", None],
        "strip_index": [1, None],
    })


def markers_columns() -> dict:
    return normalize_table(MARKERS, {
        "name": ["GCP1", "CHK1"],
        "type": [0, 3],
        "position": [[500010.0, 5800020.0, 101.0], [500090.0, 5800080.0, 99.0]],
        "position_prior": [[500010.1, 5800020.1, 101.1], [500090, 5800080, 99]],
        "position_covariance": [np.eye(3)] * 2,
    })


def assert_layer_equal(actual: dict, expected: dict) -> None:
    assert list(actual) == list(expected)
    for name, values in expected.items():
        if isinstance(values, np.ma.MaskedArray):
            assert actual[name].tolist() == values.tolist(), name
        else:
            np.testing.assert_array_equal(actual[name], values, err_msg=name)


@pytest.fixture
def con():
    con = sqlite3.connect(":memory:")
    create_all(con, PUWG_1992)
    yield con
    con.close()


def decode_point_z(geom: bytes) -> tuple[int, tuple[float, float, float]]:
    magic, version, flags, srs_id = struct.unpack_from("<2sBBi", geom)
    assert (magic, version, flags) == (b"GP", 0, 1)
    byte_order, wkb_type = struct.unpack_from("<BI", geom, 8)
    assert (byte_order, wkb_type) == (1, 1001)
    return srs_id, struct.unpack_from("<3d", geom, 13)


def test_gis_images_values():
    gis = gis_images_columns(images_columns(), PUWG_1992)
    assert list(gis) == GIS_IMAGES.column_names
    assert gis["position_x"].tolist() == [500000.0, 500100.0]
    assert gis["position_z"].tolist() == [300.0, 301.5]
    np.testing.assert_allclose(gis["rotation_omega"], 0.0, atol=1e-12)
    np.testing.assert_allclose(gis["rotation_phi"], 0.0, atol=1e-12)
    np.testing.assert_allclose(gis["rotation_kappa"][0], 0.0, atol=1e-12)
    np.testing.assert_allclose(abs(gis["rotation_kappa"][1]), 180.0, atol=1e-12)
    assert gis["strip_index"].dtype == np.uint8
    assert gis["strip_index"].tolist() == [1, None]
    assert decode_point_z(gis["geom"][1]) == (2180, (500100.0, 5800050.0, 301.5))


def test_gis_markers_values():
    gis = gis_markers_columns(markers_columns(), PUWG_1992)
    assert list(gis) == GIS_MARKERS.column_names
    assert gis["type"].tolist() == [0, 3]
    assert gis["position_prior_x"].tolist() == [500010.1, 500090.0]
    assert decode_point_z(gis["geom"][0]) == (2180, (500010.0, 5800020.0, 101.0))


def test_gis_marker_without_position_is_drawn_at_prior(con):
    markers = markers_columns()
    markers["position"][1] = np.nan
    gis = gis_markers_columns(markers, PUWG_1992)
    assert np.isnan(gis["position_x"]).tolist() == [False, True]
    assert gis["position_prior_x"].tolist() == [500010.1, 500090.0]
    assert decode_point_z(gis["geom"][1]) == (2180, (500090.0, 5800080.0, 99.0))

    write_gis_markers(con, markers, PUWG_1992)
    assert_layer_equal(GIS_MARKERS.read(con), gis)
    extent = con.execute(
        "SELECT min_x, min_y, max_x, max_y FROM gpkg_contents"
        " WHERE table_name = 'gis_markers'"
    ).fetchone()
    assert extent == (500010.0, 5800020.0, 500090.0, 5800080.0)


def test_gis_image_only_markers(con):
    markers = normalize_table(MARKERS, {
        "name": ["GCP1", "IMG_A", "IMG_B"],
        "type": [0, 6, 6],
        # IMG_B has no position yet: nothing to draw, so it's left out.
        "position": [[500010.0, 5800020.0, 101.0], [500050, 5800060, 100], None],
        "position_prior": [[500010.1, 5800020.1, 101.1], None, None],
        "position_covariance": [np.eye(3), None, None],
    })
    gis = gis_markers_columns(markers, PUWG_1992)
    assert gis["name"].tolist() == ["GCP1", "IMG_A"]
    assert gis["type"].tolist() == [0, 6]
    assert np.isnan(gis["position_prior_x"]).tolist() == [False, True]
    assert decode_point_z(gis["geom"][1]) == (2180, (500050.0, 5800060.0, 100.0))

    write_gis_markers(con, markers, PUWG_1992)
    assert_layer_equal(GIS_MARKERS.read(con), gis)


def test_gis_layers_from_empty_tables():
    images = gis_images_columns(IMAGES.empty(), UNDEFINED_CARTESIAN)
    markers = gis_markers_columns(MARKERS.empty(), UNDEFINED_CARTESIAN)
    assert all(len(v) == 0 for v in (*images.values(), *markers.values()))


def test_file_is_a_geopackage(con):
    assert con.execute("PRAGMA application_id").fetchone() == (APPLICATION_ID,)
    assert con.execute("PRAGMA user_version").fetchone() == (USER_VERSION,)
    srs_ids = {r[0] for r in con.execute("SELECT srs_id FROM gpkg_spatial_ref_sys")}
    assert srs_ids == {-1, 0, 4326, 2180}
    extensions = con.execute(
        "SELECT table_name, column_name, extension_name, scope FROM gpkg_extensions"
        " ORDER BY column_name"
    ).fetchall()
    assert extensions == [
        ("gpkg_spatial_ref_sys", "definition_12_063", "gpkg_crs_wkt_1_1", "read-write"),
        ("gpkg_spatial_ref_sys", "epoch", "gpkg_crs_wkt_1_1", "read-write"),
    ]
    contents = con.execute(
        "SELECT table_name, data_type, srs_id FROM gpkg_contents ORDER BY table_name"
    ).fetchall()
    assert contents == [
        ("gis_images", "features", 2180),
        ("gis_markers", "features", 2180),
    ]
    columns = con.execute(
        "SELECT table_name, column_name, geometry_type_name, srs_id, z, m"
        " FROM gpkg_geometry_columns ORDER BY table_name"
    ).fetchall()
    assert columns == [
        ("gis_images", "geom", "POINT", 2180, 1, 0),
        ("gis_markers", "geom", "POINT", 2180, 1, 0),
    ]
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    assert con.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("table", GIS_TABLES, ids=lambda t: t.name)
def test_gis_columns_use_geopackage_types(con, table):
    gpkg_types = {
        "BOOLEAN", "TINYINT", "SMALLINT", "MEDIUMINT", "INT", "INTEGER", "FLOAT",
        "DOUBLE", "REAL", "TEXT", "BLOB", "DATE", "DATETIME", "POINT",
    }
    info = con.execute(f"PRAGMA table_info({table.name})").fetchall()
    assert {row[2] for row in info} <= gpkg_types
    fid = info[0]
    assert (fid[1], fid[2], fid[5]) == ("fid", "INTEGER", 1)  # name, type, pk


def test_write_gis_images(con):
    write_gis_images(con, images_columns(), PUWG_1992)
    write_gis_images(con, images_columns(), PUWG_1992)  # replaces, doesn't append
    stored = GIS_IMAGES.read(con)
    expected = gis_images_columns(images_columns(), PUWG_1992)
    # The GeoPackage DATETIME keeps milliseconds only.
    assert_layer_equal(stored, expected)
    timestamps = con.execute("SELECT timestamp FROM gis_images ORDER BY fid").fetchall()
    assert timestamps == [("2024-05-01T10:00:00.250Z",), (None,)]
    extent = con.execute(
        "SELECT min_x, min_y, max_x, max_y FROM gpkg_contents"
        " WHERE table_name = 'gis_images'"
    ).fetchone()
    assert extent == (500000.0, 5800000.0, 500100.0, 5800050.0)


def test_write_gis_markers(con):
    write_gis_markers(con, markers_columns(), PUWG_1992)
    assert_layer_equal(
        GIS_MARKERS.read(con), gis_markers_columns(markers_columns(), PUWG_1992)
    )
    extent = con.execute(
        "SELECT min_x, min_y, max_x, max_y FROM gpkg_contents"
        " WHERE table_name = 'gis_markers'"
    ).fetchone()
    assert extent == (500010.0, 5800020.0, 500090.0, 5800080.0)


def test_write_empty_layer_clears_extent(con):
    write_gis_markers(con, markers_columns(), PUWG_1992)
    write_gis_markers(con, MARKERS.empty(), PUWG_1992)
    assert len(GIS_MARKERS.read(con)["name"]) == 0
    extent = con.execute(
        "SELECT min_x FROM gpkg_contents WHERE table_name = 'gis_markers'"
    ).fetchone()
    assert extent == (None,)
