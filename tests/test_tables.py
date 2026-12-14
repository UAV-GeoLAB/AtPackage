import sqlite3

import numpy as np
import pytest

from atpackage.schema.enums import (
    CameraDistortionModel,
    CameraDistortionModelType,
)
from atpackage.schema.tables import (
    CAMERAS,
    GIS_TABLES,
    IMAGES,
    METADATA,
    TABLES,
    Kind,
    Table,
    create_all,
    int_col,
    text_col,
)
from atpackage.schema.validation import (
    ValidationError,
    duplicate_rows,
    normalize_table,
)


def blob(*values: float) -> bytes:
    return np.asarray(values, dtype="<f8").tobytes()


@pytest.fixture
def con():
    con = sqlite3.connect(":memory:")
    create_all(con)
    yield con
    con.close()


def images_columns() -> dict:
    return {
        "name": ["a", "b"],
        "path": ["a.jpg", "b.jpg"],
        "camera_index": [0, 1],
        "position": [[1, 2, 3], [4, 5, 6]],
        "position_prior": [[1, 2, 3], None],
        "rotation": [[0, 0, 0], [0, 0, 1]],
        "rotation_covariance": np.stack([np.eye(3), np.full((3, 3), np.nan)]),
        "timestamp": ["2024-05-01T10:00:00.250", None],
        "strip_index": [3, None],
    }


@pytest.mark.parametrize("table", (*TABLES, *GIS_TABLES), ids=lambda t: t.name)
def test_empty_table_reads_with_column_types(con, table):
    columns = table.read(con)
    assert list(columns) == table.column_names
    if table is METADATA:  # holds the reserved keys from the start
        assert all(key.startswith("atpackage.") for key in columns["key"])
        return
    for col in table.columns:
        values = columns[col.name]
        assert len(values) == 0
        if col.kind is Kind.VECTOR:
            assert values.shape == (0, *col.shape)


def test_images_round_trip_keeps_nulls_and_types(con):
    IMAGES.write(con, normalize_table(IMAGES, images_columns()))
    columns = IMAGES.read(con)

    strip = columns["strip_index"]
    assert isinstance(strip, np.ma.MaskedArray) and strip.dtype == np.uint8
    assert strip.tolist() == [3, None]
    assert columns["camera_index"].dtype == np.uint8
    np.testing.assert_array_equal(columns["position"], [[1, 2, 3], [4, 5, 6]])
    assert np.isnan(columns["position_prior"][1]).all()
    assert columns["rotation_covariance"].shape == (2, 3, 3)
    np.testing.assert_array_equal(columns["rotation_covariance"][0], np.eye(3))
    assert columns["timestamp"][0] == np.datetime64("2024-05-01T10:00:00.250")
    assert np.isnat(columns["timestamp"][1])
    assert con.execute(
        "SELECT typeof(strip_index), typeof(position_prior), timestamp"
        " FROM images ORDER BY rowid"
    ).fetchall() == [
        ("integer", "blob", "2024-05-01T10:00:00.250000"),
        ("null", "null", None),
    ]
    # Covariances are stored row-major.
    stored = con.execute("SELECT rotation_covariance FROM images LIMIT 1").fetchone()
    assert stored[0] == blob(*np.eye(3).ravel())


@pytest.mark.parametrize(
    "column, value",
    [("strip_index", 256), ("position", b"\x00" * 7), ("timestamp", "not a date")],
)
def test_sql_constraints_reject_bad_rows(con, column, value):
    row = {
        "name": "a", "path": "a.jpg", "camera_index": 0,
        "position": blob(1, 2, 3), "rotation": blob(0, 0, 0),
        column: value,
    }
    cols = ", ".join(row)
    marks = ", ".join("?" * len(row))
    with pytest.raises(sqlite3.IntegrityError):
        con.execute(f"INSERT INTO images ({cols}) VALUES ({marks})", list(row.values()))


def test_blob_lengths_enforced_in_sql(con):
    sql = "INSERT INTO images (name, path, camera_index, position, rotation)"
    con.execute(f"{sql} VALUES ('a', 'a.jpg', 0, ?, ?)", (blob(1, 2, 3), blob(0, 0, 0)))
    with pytest.raises(sqlite3.IntegrityError):
        con.execute(
            f"{sql} VALUES ('a', 'a.jpg', 0, ?, ?)", (blob(1, 2, 3), blob(0, 0, 0, 1))
        )


def test_one_gcp_measurement_per_image_in_sql(con):
    sql = "INSERT INTO marker_projections (image_index, marker_index, position) VALUES"
    con.execute(f"{sql} (0, 0, ?), (1, 0, ?), (0, 1, ?)",
                (blob(1, 2), blob(1, 2), blob(1, 2)))
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        con.execute(f"{sql} (1, 0, ?)", (blob(3, 4),))


def test_unique_together_needs_int_columns():
    with pytest.raises(ValueError, match="INT columns"):
        Table("t", (int_col("a", "int64"), text_col("b")),
              unique_together=(("a", "b"),))


def test_duplicate_rows():
    keys = [np.array([0, 1, 0, 2, 0, 1]), np.array([5, 5, 5, 5, 6, 5])]
    assert duplicate_rows(keys).tolist() == [2, 5]
    assert duplicate_rows([np.array([3])]).tolist() == []


# --- validation of columns ----------------------------------------------------


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("position", [[1, 2], [3, 4]], "shape"),
        ("rotation", [[0, 0, 0, 1]] * 2, "shape"),  # quaternion, not a rotvec
        ("rotation_covariance", [list(range(6))] * 2, "shape"),
        ("position", [[1, np.nan, 3], [4, 5, 6]], "all numbers or all NaN"),
        ("position", [[np.nan] * 3, [4, 5, 6]], "NULL"),
        ("position", [[np.inf, 0, 0], [4, 5, 6]], "finite"),
        ("strip_index", [256, None], r"\[0, 255\]"),
        ("camera_index", [0, None], "NULL"),
        ("camera_index", [0, 1.5], "integers"),
        ("name", ["a", 3], "string"),
        ("timestamp", ["not a date", None], "ISO 8601"),
        ("name", ["a", "b", "c"], "length"),
    ],
)
def test_bad_values_are_refused(column, value, message):
    columns = images_columns() | {column: value}
    with pytest.raises(ValidationError, match=message):
        normalize_table(IMAGES, columns)


def test_missing_required_column_and_unknown_column():
    columns = images_columns()
    del columns["path"]
    with pytest.raises(ValidationError, match="'path' is missing"):
        normalize_table(IMAGES, columns)
    with pytest.raises(ValidationError, match="unknown columns"):
        normalize_table(IMAGES, images_columns() | {"pose": [1, 2]})


def test_flat_covariances_and_nulls_are_accepted():
    columns = images_columns() | {"position_covariance": [list(range(9)), None]}
    table = normalize_table(IMAGES, columns)
    np.testing.assert_array_equal(
        table["position_covariance"][0], np.arange(9).reshape(3, 3)
    )
    assert np.isnan(table["position_covariance"][1]).all()
    assert np.isnan(table["rotation_prior"]).all()  # omitted: NULL


def rotvec(axis, angle: float) -> list[float]:
    axis = np.asarray(axis, dtype=float)
    return list(axis / np.linalg.norm(axis) * angle)


@pytest.mark.parametrize("column", ["rotation", "rotation_prior"])
@pytest.mark.parametrize(
    "value, valid",
    [
        (rotvec([1, 2, 3], 0.0), True),
        (rotvec([1, 2, 3], 1.0), True),
        (rotvec([1, 2, 3], np.pi), True),
        (rotvec([1, 2, 3], np.pi + 1e-12), True),  # rounding tolerance
        (rotvec([1, 2, 3], np.pi + 1e-6), False),
        (rotvec([0, 0, 1], 2 * np.pi - 0.1), False),  # same as -0.1 about z
        ([np.inf, 0, 0], False),
    ],
)
def test_rotation_vector_angle(column, value, valid):
    columns = images_columns() | {column: [value, value]}
    if valid:
        normalize_table(IMAGES, columns)
    else:
        with pytest.raises(ValidationError):
            normalize_table(IMAGES, columns)


def test_uint64_is_refused():
    with pytest.raises(ValueError, match="int64"):
        int_col("x", "uint64")


# --- camera models ------------------------------------------------------------


def test_enum_descriptions_list_the_parameters():
    for member in CameraDistortionModelType:
        model = member.value
        if model.number_of_parameters is None:
            assert model.parameter_description is None
            continue
        assert len(model.parameter_names) == model.number_of_parameters, model
        assert all(model.parameter_names), model


def test_custom_model():
    model = CameraDistortionModel.custom("POLY", "f, cx, cy, a1")
    assert (model.key, model.number_of_parameters) == (-2, 4)
    assert model.parameter_names == ("f", "cx", "cy", "a1")
    assert model.is_custom and not model.is_well_known
    with pytest.raises(ValueError, match="predefined"):
        CameraDistortionModel.custom("PINHOLE", "fx, fy, cx, cy")
    with pytest.raises(ValueError, match="non-empty"):
        CameraDistortionModel.custom("POLY", "f, , cy")
    with pytest.raises(ValueError, match="name"):
        CameraDistortionModel.custom("", "f")


def camera_columns(model, n_params, **extra) -> dict:
    return {
        "name": ["cam"],
        "model": [model],
        "width": [6000],
        "height": [4000],
        "parameters": [list(range(n_params))],
    } | {key: [value] for key, value in extra.items()}


def test_well_known_model_columns_are_filled():
    table = normalize_table(CAMERAS, camera_columns(1, 4))
    assert table["model_name"].tolist() == ["PINHOLE"]
    assert table["parameter_count"].tolist() == [4]
    assert table["parameter_description"].tolist() == ["fx, fy, cx, cy"]
    invalid = normalize_table(CAMERAS, camera_columns(-1, 7))
    assert invalid["model_name"].tolist() == ["INVALID"]
    assert invalid["parameter_count"].tolist() == [7]
    assert invalid["parameter_description"].tolist() == [None]


CUSTOM = {"model_name": "POLY", "parameter_description": "f, cx, cy, a1, a2"}


@pytest.mark.parametrize(
    "model, n_params, extra, valid",
    [
        (1, 4, {}, True),
        (1, 5, {}, False),  # wrong parameter count
        (6, 12, {}, True),
        (19, 11, {}, True),  # METASHAPE
        (19, 13, {}, False),  # no P3, P4
        (1, 4, {"model_name": "OPENCV"}, False),  # name of another model
        (1, 4, {"parameter_description": "a, b, c, d"}, False),
        (-1, 0, {}, True),  # INVALID: any count
        (-1, 3, {"parameter_description": "a, b, c"}, False),
        (-2, 5, CUSTOM, True),
        (-2, 4, CUSTOM, False),  # count doesn't match the description
        (-2, 4, {"model_name": "PINHOLE",
                 "parameter_description": "fx, fy, cx, cy"}, False),
        (-2, 3, {"model_name": "POLY", "parameter_description": None}, False),
    ],
)
def test_camera_models_in_python_and_sql(con, model, n_params, extra, valid):
    columns = camera_columns(model, n_params, **extra)
    insert = (
        f"INSERT INTO cameras ({', '.join(CAMERAS.column_names)})"
        f" VALUES ({', '.join('?' * len(CAMERAS.columns))})"
    )
    if valid:
        table = normalize_table(CAMERAS, columns)
        CAMERAS.write(con, table)
        assert CAMERAS.read(con)["model"].tolist() == [model]
        return
    with pytest.raises(ValidationError):
        normalize_table(CAMERAS, columns)
    # The same row, written by hand, is refused by SQL too.
    filled = camera_columns(model, n_params)
    known = CameraDistortionModelType.PINHOLE.value
    row = [
        "cam",
        model,
        extra.get("model_name", "INVALID" if model == -1 else known.name),
        n_params,
        extra.get("parameter_description", None if model == -1 else
                  known.parameter_description),
        6000,
        4000,
        blob(*filled["parameters"][0]),
        None,
    ]
    if model not in (-1, -2) and "model_name" not in extra:
        from atpackage.schema.enums import WELL_KNOWN_MODELS
        reference = WELL_KNOWN_MODELS[model]
        row[2] = reference.name
        row[4] = extra.get("parameter_description", reference.parameter_description)
    with pytest.raises(sqlite3.IntegrityError):
        con.execute(insert, row)


def test_custom_model_needs_name_and_description():
    with pytest.raises(ValidationError, match="CUSTOM camera models need"):
        normalize_table(CAMERAS, camera_columns(-2, 3))
