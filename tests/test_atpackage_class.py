import numpy as np
import pytest
from pyproj import CRS

from atpackage import (
    AtPackage,
    CameraDistortionModel,
    CameraDistortionModelType,
    Image,
    MarkerType,
    StaleReferenceError,
    TiePoint,
    ValidationError,
)
from atpackage.collections import COLLECTION_TYPES
from atpackage.schema.tables import DATA_TABLES

# Tie point t is seen in images (t % 3) and ((t + 1) % 3): track length 2.
N_POINTS = 6


def sample() -> AtPackage:
    image_index = [t % 3 for t in range(N_POINTS)] + [
        (t + 1) % 3 for t in range(N_POINTS)
    ]
    point_index = list(range(N_POINTS)) * 2
    return AtPackage(
        cameras={
            "name": ["cam0", "cam1"],
            "model": [1, 0],
            "width": [6000, 4000],
            "height": [4000, 3000],
            "parameters": [[4000, 4000, 2999.5, 1999.5], [3000, 1999.5, 1499.5]],
        },
        images={
            "name": ["IMG_0", "IMG_1", "IMG_1"],  # names needn't be unique
            "path": ["a/0.jpg", "a/1.jpg", "b/1.jpg"],
            "camera_index": [0, 0, 1],
            "position": [[0, 0, 100], [10, 0, 100], [20, 0, 100]],
            "rotation": [[np.pi, 0, 0]] * 3,
            "strip_index": [0, 0, None],
        },
        auto_tie_points={
            "position": [[t, t, 0] for t in range(N_POINTS)],
        },
        auto_tie_projections={
            "image_index": image_index,
            "tie_point_index": point_index,
            "position": [[float(i), float(p)] for i, p in zip(image_index, point_index,
                                                             strict=True)],
        },
        markers={
            "name": ["GCP1"],
            "type": [MarkerType.XYZ_CHECK],
            "position_prior": [[5, 5, 0]],
            "position_covariance": [np.eye(3) * 0.01],
        },
        marker_projections={
            "image_index": [2, 0],
            "marker_index": [0, 0],
            "position": [[1.5, 2.5], [3.5, 4.5]],
        },
        metadata={"project": "x"},
    )


@pytest.fixture
def block() -> AtPackage:
    return sample()


# --- construction -------------------------------------------------------------


def test_collection_types_cover_every_table():
    assert set(COLLECTION_TYPES) == {table.name for table in DATA_TABLES}


@pytest.mark.parametrize("table", DATA_TABLES, ids=lambda t: t.name)
def test_default_tables_are_empty(table):
    block = AtPackage()
    assert len(block.table(table.name)) == 0
    for col in table.columns:
        assert len(block.columns(table.name)[col.name]) == 0
    block.validate()


def test_supplied_values_are_copied():
    position = np.array([[0.0, 0.0, 0.0]])
    block = AtPackage(auto_tie_points={"position": position})
    position[0, 0] = 99
    assert block.auto_tie_points[0].position.tolist() == [0, 0, 0]


def test_invalid_tables_are_refused():
    with pytest.raises(ValidationError, match="camera_index"):
        AtPackage(images={  # no cameras
            "name": ["a"], "path": ["a"], "camera_index": [0],
            "position": [[0, 0, 0]], "rotation": [[0, 0, 0]],
        })
    with pytest.raises(ValidationError, match="unknown columns"):
        AtPackage(auto_tie_points={"position": [[0, 0, 0]], "xyz": [1]})
    with pytest.raises(TypeError, match="mapping"):
        AtPackage(auto_tie_points=[[0, 0, 0]])


def test_repr(block):
    assert repr(block).startswith("AtPackage(cameras=2, images=3, auto_tie_points=6")
    assert repr(block.images) == "<Images: 3 table of images>"
    assert repr(block.images[0]) == "<Image 0 'IMG_0' of images>"


# --- reading ------------------------------------------------------------------


def test_columns_and_items(block):
    images = block.images
    assert images.position.shape == (3, 3)
    assert images.name.tolist() == ["IMG_0", "IMG_1", "IMG_1"]
    assert images.strip_index.tolist() == [0, 0, None]
    image = images[2]
    assert isinstance(image, Image)
    assert image.position.tolist() == [20, 0, 100]
    assert image.strip_index is None and images[0].strip_index == 0
    assert image.position_prior is None and image.timestamp is None
    assert block.markers[0].type is MarkerType.XYZ_CHECK
    assert block.markers[0].position is None
    assert block.markers[0].position_covariance.shape == (3, 3)


def test_arrays_are_read_only(block):
    with pytest.raises(ValueError, match="read-only"):
        block.images.position[0, 0] = 1
    with pytest.raises(ValueError, match="read-only"):
        block.images[0].position[0] = 1
    with pytest.raises(ValueError, match="read-only"):
        block.cameras[0].parameters[0] = 1
    strip = block.images.strip_index  # masked: a copy
    strip[2] = 7
    assert block.images[2].strip_index is None


def test_indexing(block):
    images = block.images
    assert images[-1].index == 2
    assert images[1:].rows.tolist() == [1, 2]
    assert images[::-1].rows.tolist() == [2, 1, 0]
    assert images[1:][::-1].rows.tolist() == [2, 1]
    assert images[np.array([True, False, True])].rows.tolist() == [0, 2]
    assert images[[2, 0]].name.tolist() == ["IMG_1", "IMG_0"]
    assert images[[2, 0]][1].index == 0  # positions count within the selection
    assert images[[]].rows.tolist() == []
    with pytest.raises(IndexError):
        images[np.array([True, False])]
    with pytest.raises(IndexError):
        images[3]
    assert [image.index for image in images] == [0, 1, 2]


def test_name_lookup(block):
    assert block.images["IMG_0"].index == 0
    assert block.cameras["cam1"].index == 1
    with pytest.raises(KeyError):
        block.images["nope"]
    with pytest.raises(ValueError, match="2 rows of images are named 'IMG_1'"):
        block.images["IMG_1"]
    assert block.images[[0, 2]]["IMG_1"].index == 2  # unique within the selection
    with pytest.raises(TypeError, match="no names"):
        block.auto_tie_points["x"]


def test_items_compare_by_row(block):
    assert block.images[0] == block.images["IMG_0"]
    assert block.images[0] != block.images[1]
    assert len({block.images[0], block.images[0], block.images[1]}) == 2


# --- relations ----------------------------------------------------------------


def test_image_relations(block):
    image = block.images[1]
    assert image.camera == block.cameras[0]
    assert block.cameras[0].images.rows.tolist() == [0, 1]
    assert block.cameras[1:].images.rows.tolist() == [2]
    assert block.images.cameras.rows.tolist() == [0, 0, 1]

    projections = block.auto_tie_projections
    expected = np.flatnonzero(projections.image_index == 1)
    assert image.auto_tie_projections.rows.tolist() == expected.tolist()
    assert (image.auto_tie_projections.image_index == 1).all()
    assert image.marker_projections.rows.tolist() == []
    assert block.images[0].marker_projections.position.tolist() == [[3.5, 4.5]]
    assert block.images[[0, 1]].auto_tie_projections.rows.tolist() == np.flatnonzero(
        projections.image_index < 2
    ).tolist()


def test_point_relations(block):
    points = block.auto_tie_points
    assert points.track_length.tolist() == [2] * N_POINTS
    point = points[4]
    assert isinstance(point, TiePoint)
    assert point.track_length == 2
    assert point.projections.point_index.tolist() == [4, 4]
    assert sorted(point.projections.images.rows.tolist()) == [1, 2]
    assert points[[4, 5]].projections.point_index.tolist() == [4, 5, 4, 5]

    projection = point.projections[0]
    assert projection.point == point
    assert projection.image.index == projection.image_index

    gcp = block.markers["GCP1"]
    assert gcp.projection_count == 2
    assert gcp.projections.images.name.tolist() == ["IMG_1", "IMG_0"]
    assert block.marker_projections[0].point == gcp
    assert block.marker_projections.points.rows.tolist() == [0, 0]


def test_relations_follow_changes(block):
    point = block.auto_tie_points[0]
    assert point.track_length == 2
    first = block.auto_tie_projections[0]
    assert first.point_index == 0
    first.point_index = 5
    assert point.track_length == 1
    assert block.auto_tie_points[5].track_length == 3


# --- setting values -----------------------------------------------------------


def test_set_columns(block):
    images = block.images
    images[[0, 2]].position = [[1, 2, 3], [4, 5, 6]]
    assert images.position[[0, 2]].tolist() == [[1, 2, 3], [4, 5, 6]]
    images.position_prior = [7, 8, 9]  # one vector for every row
    assert images.position_prior.tolist() == [[7, 8, 9]] * 3
    images[1:].position_prior = None
    assert images[1].position_prior is None
    images.strip_index = [None, 5, 6]
    assert images.strip_index.tolist() == [None, 5, 6]
    images.timestamp = ["2024-05-01T12:00:00+02:00", None, None]
    assert images[0].timestamp.isoformat() == "2024-05-01T10:00:00"
    images.name = "same"
    assert images.name.tolist() == ["same"] * 3


def test_set_items(block):
    image = block.images[0]
    image.position = (1, 2, 3)
    image.name = "renamed"
    image.strip_index = None
    image.camera_index = 1
    assert block.images[0].position.tolist() == [1, 2, 3]
    assert block.images["renamed"].strip_index is None
    assert block.cameras[1].images.rows.tolist() == [0, 2]
    block.markers[0].type = MarkerType.XYZ_CONTROL
    assert block.markers[0].type is MarkerType.XYZ_CONTROL


def test_image_only_markers_have_no_reference():
    block = AtPackage(markers={
        "name": ["A"], "type": [MarkerType.IMAGE_ONLY], "position": [[1, 2, 3]],
    })
    marker = block.markers[0]
    assert marker.type is MarkerType.IMAGE_ONLY
    assert marker.position_prior is None and marker.position_covariance is None
    with pytest.raises(ValidationError, match="position_prior.*IMAGE_ONLY"):
        AtPackage(markers={  # a reference on an IMAGE_ONLY marker
            "name": ["A"], "type": [MarkerType.IMAGE_ONLY],
            "position_prior": [[1, 2, 3]], "position_covariance": [np.eye(3)],
        })
    with pytest.raises(ValidationError, match=r"position_prior.*\(rows 1\)"):
        AtPackage(markers={  # a check marker without one
            "name": ["A", "B"], "type": [MarkerType.IMAGE_ONLY, MarkerType.XYZ_CHECK],
        })
    with pytest.raises(ValidationError, match="position_covariance"):
        AtPackage(markers={  # a prior without its covariance
            "name": ["A"], "type": [MarkerType.XYZ_CHECK],
            "position_prior": [[1, 2, 3]],
        })


def test_marker_reference_changes_go_through_set_reference(block):
    marker = block.markers[0]
    before = block.columns("markers")
    for column, value in [("type", MarkerType.IMAGE_ONLY), ("position_prior", None),
                          ("position_covariance", None)]:
        with pytest.raises(ValidationError, match="set_reference"):
            setattr(marker, column, value)
    after = block.columns("markers")
    for name in ("type", "position_prior", "position_covariance"):
        np.testing.assert_array_equal(after[name], before[name])

    marker.set_reference(MarkerType.IMAGE_ONLY)
    assert marker.type is MarkerType.IMAGE_ONLY
    assert marker.position_prior is None and marker.position_covariance is None
    with pytest.raises(ValidationError, match="position_covariance"):
        marker.set_reference(MarkerType.XYZ_CHECK, [5, 5, 1])  # no covariance
    assert marker.type is MarkerType.IMAGE_ONLY  # unchanged
    marker.set_reference(MarkerType.XYZ_CONTROL, [5, 5, 1], np.eye(3) * 0.04)
    assert marker.position_prior.tolist() == [5, 5, 1]
    assert marker.position_covariance[0, 0] == pytest.approx(0.04)


def test_markers_set_reference_for_many_rows():
    block = AtPackage(markers={
        "name": ["A", "B"], "type": [MarkerType.IMAGE_ONLY] * 2,
    })
    block.markers.set_reference(
        MarkerType.XYZ_CHECK, [[1, 2, 3], [4, 5, 6]], np.eye(3)  # one, repeated
    )
    assert block.markers.type.tolist() == [MarkerType.XYZ_CHECK] * 2
    assert block.markers.position_prior.tolist() == [[1, 2, 3], [4, 5, 6]]
    block.markers[1:].set_reference(MarkerType.IMAGE_ONLY)
    assert block.markers[0].position_prior.tolist() == [1, 2, 3]
    assert block.markers[1].position_prior is None


def test_image_only_markers_survive_a_file_round_trip(tmp_path):
    block = AtPackage(markers={
        "name": ["A", "B"], "type": [MarkerType.IMAGE_ONLY, MarkerType.XYZ_CHECK],
        "position": [[1, 2, 3], None],
        "position_prior": [None, [4, 5, 6]],
        "position_covariance": [None, np.eye(3)],
    })
    block.to_atpackage(tmp_path / "m.at.gpkg")
    back = AtPackage.from_atpackage(tmp_path / "m.at.gpkg")
    assert back.markers.type.tolist() == [MarkerType.IMAGE_ONLY, MarkerType.XYZ_CHECK]
    assert back.markers[0].position_prior is None
    assert back.markers[1].position is None


def test_file_refuses_a_marker_breaking_the_reference_rule(tmp_path):
    import sqlite3

    path = tmp_path / "m.at.gpkg"
    AtPackage().to_atpackage(path)
    con = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            con.execute(  # IMAGE_ONLY with a prior
                "INSERT INTO markers (name, type, position_prior, position_covariance)"
                " VALUES ('A', 6, ?, ?)",
                (np.zeros(3).tobytes(), np.eye(3).tobytes()),
            )
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            con.execute("INSERT INTO markers (name, type) VALUES ('B', 3)")
        con.execute("INSERT INTO markers (name, type) VALUES ('C', 6)")  # fine
    finally:
        con.close()


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("position", [1, 2], "shape"),
        ("position", [np.nan, 0, 0], "all numbers or all NaN"),
        ("position", None, "NULL"),
        ("rotation", [4, 0, 0], "angle"),
        ("camera_index", 2, "refers to missing rows of cameras"),
        ("camera_index", -1, r"\[0, 255\]"),
        ("strip_index", 300, r"\[0, 255\]"),
        ("name", None, "NULL"),
        ("timestamp", "yesterday", "ISO 8601"),
    ],
)
def test_bad_values_are_refused_and_nothing_changes(block, column, value, message):
    before = block.columns("images")[column].copy()
    with pytest.raises(ValidationError, match=message):
        setattr(block.images[0], column, value)
    after = block.columns("images")[column]
    if isinstance(before, np.ma.MaskedArray):
        assert after.tolist() == before.tolist()
    else:
        np.testing.assert_array_equal(after, before)


def test_projection_references_are_checked(block):
    with pytest.raises(ValidationError, match="auto_tie_points"):
        block.auto_tie_projections[0].point_index = N_POINTS
    with pytest.raises(ValidationError, match="images"):
        block.marker_projections.image_index = [0, 3]


# --- cameras ------------------------------------------------------------------


def test_camera_model(block):
    camera = block.cameras[0]
    assert camera.model == CameraDistortionModelType.PINHOLE.value
    assert camera.model_name == "PINHOLE" and camera.parameter_count == 4
    assert camera.parameter_dict == {"fx": 4000, "fy": 4000, "cx": 2999.5,
                                     "cy": 1999.5}
    assert [m.name for m in block.cameras.models] == ["PINHOLE", "SIMPLE_PINHOLE"]


def test_calibration_columns_change_together(block):
    camera = block.cameras[0]
    with pytest.raises(AttributeError, match="set_calibration"):
        camera.model_key = 0
    with pytest.raises(AttributeError):
        camera.model_name = "X"
    with pytest.raises(ValidationError, match="parameter_count"):
        camera.parameters = [1, 2, 3]
    camera.parameters = [1, 2, 3, 4]
    assert camera.parameters.tolist() == [1, 2, 3, 4]

    camera.set_calibration(CameraDistortionModelType.SIMPLE_RADIAL, [1, 2, 3, 0.1])
    assert camera.model.name == "SIMPLE_RADIAL"
    assert camera.parameter_dict["k"] == 0.1

    custom = CameraDistortionModel.custom("MY_POLY", "f, cx, cy, a1, a2")
    camera.set_calibration(custom, [1, 2, 3, 4, 5])
    assert camera.model == custom
    assert camera.parameter_description == "f, cx, cy, a1, a2"

    camera.set_calibration(-1, [])
    assert camera.model.name == "INVALID" and camera.parameter_count == 0

    with pytest.raises(ValidationError, match="parameter_count"):
        camera.set_calibration(CameraDistortionModelType.PINHOLE, [1, 2, 3])
    assert camera.model.name == "INVALID"  # unchanged
    with pytest.raises(ValueError, match="custom"):
        camera.set_calibration(-2, [1])


def test_custom_camera_in_a_new_block():
    block = AtPackage(cameras={
        "name": ["c"],
        "model": [-2],
        "model_name": ["MY_POLY"],
        "parameter_description": ["f, cx, cy, a1"],
        "width": [10],
        "height": [10],
        "parameters": [[1, 2, 3, 4]],
    })
    assert block.cameras[0].model == CameraDistortionModel.custom(
        "MY_POLY", "f, cx, cy, a1"
    )


# --- adding and removing rows -------------------------------------------------


def test_append_and_extend(block):
    image = block.images.append(
        name="IMG_3", path="c.jpg", camera_index=1, position=[30, 0, 100],
        rotation=[0, 0, 0],
    )
    assert image.index == 3 and image.strip_index is None
    assert block.cameras[1].images.rows.tolist() == [2, 3]

    added = block.auto_tie_points.extend({"position": np.zeros((2, 3))})
    assert added.rows.tolist() == [N_POINTS, N_POINTS + 1]
    assert added.track_length.tolist() == [0, 0]
    block.auto_tie_projections.extend({
        "image_index": [3], "tie_point_index": [N_POINTS], "position": [[1, 1]],
    })
    assert block.auto_tie_points[N_POINTS].projections.images[0] == image

    with pytest.raises(ValidationError, match="cameras"):
        block.images.append(name="x", path="x", camera_index=9,
                            position=[0, 0, 0], rotation=[0, 0, 0])
    with pytest.raises(TypeError, match="whole table"):
        block.images[:1].extend({})
    assert len(block.images) == 4
    block.validate()


def test_set_projection_adds_a_measurement(block):
    gcp = block.markers["GCP1"]
    added = gcp.set_projection(block.images[1], (7.0, 8.0))

    assert len(block.marker_projections) == 3
    assert added.index == 2
    assert added.image_index == 1 and added.point_index == 0
    np.testing.assert_array_equal(added.position, [7.0, 8.0])
    assert sorted(gcp.projections.image_index.tolist()) == [0, 1, 2]
    block.validate()


def test_set_projection_replaces_a_measurement(block):
    gcp = block.markers["GCP1"]
    replaced = gcp.set_projection(0, [9.0, 9.5])

    assert len(block.marker_projections) == 2
    assert replaced.index == 1
    np.testing.assert_array_equal(
        block.marker_projections.position, [[1.5, 2.5], [9.0, 9.5]]
    )


@pytest.mark.parametrize("image", [lambda b: b.images[0], lambda b: 0,
                                   lambda b: "IMG_0", lambda b: np.int64(0)])
def test_set_projection_image_forms(block, image):
    measurement = block.markers[0].set_projection(image(block), [1.0, 1.0])
    assert measurement.index == 1 and measurement.image.name == "IMG_0"


def test_set_projection_refuses_bad_input(block):
    gcp = block.markers[0]
    before = block.columns("marker_projections")
    with pytest.raises(ValueError, match="another block"):
        gcp.set_projection(sample().images[0], [1, 1])
    with pytest.raises(IndexError, match="out of range"):
        gcp.set_projection(3, [1, 1])
    with pytest.raises(IndexError, match="out of range"):
        gcp.set_projection(-1, [1, 1])
    with pytest.raises(KeyError):
        gcp.set_projection("missing", [1, 1])
    with pytest.raises(ValueError, match="named 'IMG_1'"):
        gcp.set_projection("IMG_1", [1, 1])
    with pytest.raises(TypeError, match="row number or a name"):
        gcp.set_projection(1.0, [1, 1])
    for image in (0, 1):  # replacing and adding
        with pytest.raises(ValidationError):
            gcp.set_projection(image, [np.nan, 1])
        with pytest.raises(ValidationError):
            gcp.set_projection(image, [1, 2, 3])
    after = block.columns("marker_projections")
    for name, values in before.items():
        np.testing.assert_array_equal(after[name], values)


def test_one_gcp_measurement_per_image(block):
    duplicate = "each \\(image_index, marker_index\\) may occur only once"
    projections = block.marker_projections
    with pytest.raises(ValidationError, match=duplicate + ".* already in the table"
                       " in \\(rows 0\\)"):  # rows count within the added values
        projections.append(image_index=0, marker_index=0, position=[5, 5])
    with pytest.raises(ValidationError, match="repeated in \\(rows 1\\)"):
        projections.extend({"image_index": [1, 1], "marker_index": [0, 0],
                            "position": [[1, 1], [2, 2]]})
    with pytest.raises(ValidationError, match="rows 1"):
        projections[1].image_index = 2
    with pytest.raises(ValidationError, match="rows 1"):
        projections.image_index = [0, 0]
    assert projections.image_index.tolist() == [2, 0]
    assert len(projections) == 2

    projections[1].image_index = 1  # moving to an unmeasured image is fine
    columns = block.columns("marker_projections")
    columns["image_index"] = np.array([2, 2])
    with pytest.raises(ValidationError, match=duplicate + "; repeated in \\(rows 1\\)"):
        AtPackage(cameras=block.columns("cameras"), images=block.columns("images"),
                  markers=block.columns("markers"), marker_projections=columns)


def test_set_projection_refuses_duplicate_measurements(block):
    # Tie projections may repeat a (image, point) pair; set_projection doesn't
    # guess which one to change.
    block.auto_tie_projections.append(image_index=0, tie_point_index=0,
                                      position=[5, 5])
    with pytest.raises(ValueError, match="2 measurements"):
        block.auto_tie_points[0].set_projection(0, [1, 1])
    assert len(block.auto_tie_projections) == 2 * N_POINTS + 1


def test_set_projection_on_tie_points(block):
    point = block.auto_tie_points[0]  # seen in images 0 and 1
    point.set_projection(1, [0.5, 0.5])
    point.set_projection(2, [2.5, 2.5])
    assert point.track_length == 3
    assert sorted(point.projections.image_index.tolist()) == [0, 1, 2]

    manual = block.manual_tie_points.append(position=[1, 2, 3])
    measurement = manual.set_projection("IMG_0", [4, 4])
    assert measurement.point == manual
    assert len(block.manual_tie_projections) == 1


def test_remove_images_removes_their_projections(block):
    removed = block.images[1]
    n_projections = len(block.auto_tie_projections)
    seen_in_1 = len(removed.auto_tie_projections)
    block.remove(removed)

    assert block.images.name.tolist() == ["IMG_0", "IMG_1"]
    assert len(block.auto_tie_projections) == n_projections - seen_in_1
    # Former image 2 is now image 1, and its projections follow it.
    assert block.images[1].path == "b/1.jpg"
    assert (block.auto_tie_projections.image_index < 2).all()
    np.testing.assert_array_equal(  # pixel x holds the original image row
        block.images[1].auto_tie_projections.position[:, 0], 2.0
    )
    assert block.marker_projections.image_index.tolist() == [1, 0]
    block.validate()


def test_remove_points_and_stale_references(block):
    points = block.auto_tie_points
    item = points[5]
    selection = points[[0, 1]]
    whole = block.auto_tie_points
    block.remove(points[points.position[:, 0] < 2])

    assert len(whole) == N_POINTS - 2  # whole-table collections follow
    assert block.auto_tie_projections.point_index.max() == N_POINTS - 3
    np.testing.assert_array_equal(  # pixel y holds the original point row
        block.auto_tie_points[0].projections.position[:, 1], 2.0
    )
    with pytest.raises(StaleReferenceError):
        _ = item.position
    with pytest.raises(StaleReferenceError):
        len(selection)
    block.images[0].name = "still fine"  # other tables aren't affected
    block.validate()


def test_remove_cameras(block):
    with pytest.raises(ValueError, match="images refer to the cameras"):
        block.remove(block.cameras[0])
    assert len(block.cameras) == 2
    block.remove(block.images[2])  # the only image of cam1
    block.cameras[1:].remove()
    assert block.cameras.name.tolist() == ["cam0"]
    assert block.images.camera_index.tolist() == [0, 0]

    # Removing the first camera renumbers the cameras the images use.
    block.cameras.append(name="new", model=0, width=1, height=1,
                         parameters=[1, 0, 0])
    block.images.camera_index = 1
    block.remove(block.cameras[0])
    assert block.cameras.name.tolist() == ["new"]
    assert block.images.camera_index.tolist() == [0, 0]
    assert block.images[0].camera.name == "new"
    block.validate()


def test_remove_selection_of_another_block(block):
    with pytest.raises(ValueError, match="another block"):
        block.remove(sample().images[0])


# --- metadata, crs, export ----------------------------------------------------


def test_metadata_mapping(block):
    assert dict(block.metadata) == {"project": "x"}
    block.metadata["operator"] = "me"
    del block.metadata["project"]
    assert dict(block.metadata) == {"operator": "me"}
    with pytest.raises(ValidationError, match="reserved"):
        block.metadata["atpackage.srs_id"] = "1"
    block.metadata = {"a": "b"}
    assert list(block.metadata) == ["a"]


def test_crs_property():
    assert AtPackage().crs is None
    pkg = AtPackage(crs="EPSG:2180+9651")
    assert pkg.crs == CRS("EPSG:2180+9651")
    # A block can be rebuilt from its own properties. (Its WKT1 may lose a few
    # AUTHORITY tags of units and datums; the WKT2 is identical.)
    rebuilt = AtPackage(crs=pkg.crs)
    assert rebuilt.crs == pkg.crs
    assert rebuilt._crs.definition_12_063 == pkg._crs.definition_12_063
    assert AtPackage(crs=AtPackage().crs).crs is None
    pkg.crs = None
    assert pkg.crs is None


def test_to_dataframe(block):
    pd = pytest.importorskip("pandas")
    df = block.images[[2, 0]].to_dataframe()
    assert df.index.tolist() == [2, 0] and df.index.name == "row"
    assert df["position_x"].tolist() == [20.0, 0.0]
    assert "position_covariance_xy" in df and "rotation_z" in df
    assert df["strip_index"].dtype == pd.UInt8Dtype()
    assert df["strip_index"].isna().tolist() == [True, False]
    cameras = block.cameras.to_dataframe()
    assert cameras["parameters"][0].tolist() == [4000, 4000, 2999.5, 1999.5]
    assert "color_r" in block.auto_tie_points.to_dataframe()
