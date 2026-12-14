import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from atpackage import AtPackage
from atpackage.io.opf import read_opf
from atpackage.rotation import opk_to_camera_rotvec
from atpackage.schema.enums import CameraDistortionModelType, MarkerType

REPO = Path(__file__).resolve().parents[1]
ZATOR = REPO / "data" / "zator_test_opf"

# Northing-first CRS (EPSG:2180 axes are x = northing, y = easting), so OPF
# swaps X and Y: the processing axes are easting, northing, height.
CRS = "EPSG:2180+9651"
SHIFT = np.array([-637000.0, -486000.0, -200.0])  # processing = world + shift
NODE_OFFSET = np.array([10.0, -20.0, 5.0])  # glTF positions = processing - offset
OPF_AXES = np.array(
    [  # z-up -> y-up, as OPF writers store it
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

SENSOR = 9000000000000000001  # uint64 ids beyond int64, as Pix4D writes them
CAMERA_IDS = [18000000000000000001, 18000000000000000002, 18000000000000000003]
INTERNALS = {
    "type": "perspective",
    "focal_length_px": 3700.0,
    "principal_point_px": [2640.0, 1980.0],
    "radial_distortion": [-0.1, 0.01, -0.02],
    "tangential_distortion": [0.0004, -0.0003],
}
OPK = [[1.0, 2.0, -73.0], [-0.5, 0.3, 108.0]]
POSITIONS = [[3.0, -88.0, -0.25], [21.0, -82.0, -0.2]]  # processing CRS


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def item(type_, uri, format_, **extra_resources):
    resources = [{"format": format_, "uri": uri}]
    resources += [{"format": f, "uri": u} for u, f in extra_resources.get("more", [])]
    return {"id": type_, "type": type_, "resources": resources, "sources": []}


def write_cloud(folder: Path, points_processing, observations):
    """Sparse cloud with matches; observations are (point, camera uid, pixel)."""
    folder.mkdir(parents=True, exist_ok=True)
    uids = sorted({uid for _, uid, _ in observations})
    by_point = {}
    for point, uid, pixel in observations:
        by_point.setdefault(point, []).append((uids.index(uid), pixel))
    # Store the points' observation blocks in reverse order, so the offsets are
    # neither contiguous nor sorted (as in Pix4D's partitioned clouds).
    camera_slots, pixels, ranges = [], [], [None] * len(points_processing)
    for point in reversed(range(len(points_processing))):
        obs = by_point.get(point, [])
        packed = len(camera_slots) | (len(obs) << 40)
        ranges[point] = [packed & 0xFFFFFFFF, packed >> 32]
        camera_slots += [slot for slot, _ in obs]
        pixels += [pixel for _, pixel in obs]

    # Positions stay z-up; the node matrix adds the offset, then rotates to
    # glTF's y-up for viewers (as in Pix4D exports).
    stored = (np.asarray(points_processing) - NODE_OFFSET).astype("<f4")
    arrays = [
        (stored, 5126, "VEC3"),
        (np.tile(np.array([[10, 20, 30, 255]], "u1"), (len(stored), 1)), 5121, "VEC4"),
        (np.asarray(camera_slots, "<u4"), 5125, "SCALAR"),
        (np.asarray(ranges, "<u4"), 5125, "VEC2"),
        (np.asarray(pixels, "<f4").reshape(-1, 2), 5126, "VEC2"),
        (np.zeros((len(pixels), 2), "<u4"), 5125, "VEC2"),
        (np.ones(len(pixels), "<f4"), 5126, "SCALAR"),
    ]
    accessors, views, buffers = [], [], []
    for index, (array, component, type_) in enumerate(arrays):
        name = f"buffer{index}.glbin"
        (folder / name).write_bytes(array.tobytes())
        buffers.append({"byteLength": array.nbytes, "uri": name})
        views.append({"buffer": index, "byteLength": array.nbytes, "target": 34962})
        accessors.append(
            {
                "bufferView": index,
                "componentType": component,
                "count": len(array),
                "type": type_,
            }
        )
    accessors[1]["normalized"] = True
    node_matrix = OPF_AXES @ np.vstack(
        [np.column_stack([np.eye(3), NODE_OFFSET]), [0, 0, 0, 1]]
    )
    gltf = {
        "asset": {
            "version": "2.0",
            "extensions": {"OPF_asset_version": {"version": "1.0"}},
        },
        "accessors": accessors,
        "bufferViews": views,
        "buffers": buffers,
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "COLOR_0": 1},
                        "mode": 0,
                        "extensions": {
                            "OPF_mesh_primitive_matches": {
                                "cameraUids": uids,
                                "cameraIds": 2,
                                "pointIndexRanges": 3,
                                "imagePoints": {
                                    "pixelCoordinates": 4,
                                    "featureIds": 5,
                                    "scales": 6,
                                },
                            }
                        },
                    }
                ]
            }
        ],
        "nodes": [{"mesh": 0, "matrix": node_matrix.T.ravel().tolist()}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    write_json(folder / "pcl.gltf", gltf)


POINTS = [[0.0, 0.0, -70.0], [5.0, 3.0, -71.0], [-4.0, 8.0, -69.0]]  # processing
OBSERVATIONS = [
    (0, CAMERA_IDS[0], [100.5, 200.25]),
    (0, CAMERA_IDS[1], [110.5, 210.25]),
    (1, CAMERA_IDS[1], [300.0, 400.0]),
    (1, CAMERA_IDS[2], [1.0, 2.0]),  # uncalibrated camera: dropped
    (2, CAMERA_IDS[0], [500.0, 600.0]),
    (2, CAMERA_IDS[1], [700.0, 800.0]),
]


def write_project(
    root: Path, *, sensor_internals=INTERNALS, scale=(1.0, 1.0, 1.0)
) -> Path:
    write_json(
        root / "opf/scene_reference_frame.json",
        {
            "format": "application/opf-scene-reference-frame+json",
            "version": "1.0",
            "crs": {"definition": CRS},
            "base_to_canonical": {
                "shift": SHIFT.tolist(),
                "scale": list(scale),
                "swap_xy": True,
            },
        },
    )
    write_json(
        root / "opf/camera_list.json",
        {
            "format": "application/opf-camera-list+json",
            "version": "1.0",
            "cameras": [
                {"id": uid, "uri": f"../images/IMG_{i}.JPG"}
                for i, uid in enumerate(CAMERA_IDS)
            ],
        },
    )
    write_json(
        root / "opf/input_cameras.json",
        {
            "format": "application/opf-input-cameras+json",
            "version": "1.1",
            "sensors": [
                {
                    "id": SENSOR,
                    "name": "CAM",
                    "image_size_px": [5280, 3956],
                    "pixel_size_um": 3.3,
                    "internals": sensor_internals,
                    "bands": [],
                    "shutter_type": "global",
                }
            ],
            "captures": [
                {
                    "id": uid,
                    "time": f"2026-05-11T07:10:3{i}",
                    "cameras": [{"id": uid, "sensor_id": SENSOR}],
                    "reference_camera_id": uid,
                }
                for i, uid in enumerate(CAMERA_IDS)
            ],
        },
    )
    write_json(
        root / "opf/projected_input_cameras.json",
        {
            "format": "application/opf-projected-input-cameras+json",
            "version": "1.0",
            "sensors": [],
            "captures": [
                {
                    "id": CAMERA_IDS[0],
                    "geolocation": {
                        "position": [3.1, -88.1, -0.3],
                        "sigmas": [0.02, 0.03, 0.05],
                    },
                    "orientation": {
                        "angles_deg": [0.0, 0.0, -73.5],
                        "sigmas_deg": [10, 10, 15],
                    },
                },
            ],
        },
    )
    calibrated_internals = dict(sensor_internals)
    if sensor_internals["type"] == "perspective":
        calibrated_internals["focal_length_px"] = 3735.0
    write_json(
        root / "opf/calibrated_cameras.json",
        {
            "format": "application/opf-calibrated-cameras+json",
            "version": "1.1",
            "sensors": [{"id": SENSOR, "internals": calibrated_internals}],
            "cameras": [
                {
                    "id": uid,
                    "sensor_id": SENSOR,
                    "orientation_deg": opk,
                    "position": pos,
                }
                for uid, opk, pos in zip(CAMERA_IDS[:2], OPK, POSITIONS, strict=True)
            ],
        },
    )
    write_json(
        root / "opf/input_control_points.json",
        {
            "format": "application/opf-input-control-points+json",
            "version": "1.0",
            "gcps": [
                {
                    "id": "GCP1",
                    "is_checkpoint": False,
                    "geolocation": {
                        "crs": {"definition": "EPSG:4326"},
                        "coordinates": [52.0, 21.0, 100.0],
                        "sigmas": [0.01] * 3,
                    },
                    "marks": [
                        {
                            "camera_id": CAMERA_IDS[1],
                            "position_px": [11.0, 12.0],
                            "accuracy": 1,
                        },
                        {
                            "camera_id": CAMERA_IDS[2],
                            "position_px": [13.0, 14.0],
                            "accuracy": 1,
                        },
                    ],
                },
                {
                    "id": "CHK1",
                    "is_checkpoint": True,
                    "geolocation": {
                        "crs": {"definition": "EPSG:4326"},
                        "coordinates": [52.0, 21.0, 100.0],
                        "sigmas": [0.01] * 3,
                    },
                    "marks": [
                        {
                            "camera_id": CAMERA_IDS[0],
                            "position_px": [21.0, 22.0],
                            "accuracy": 1,
                        },
                    ],
                },
                {
                    "id": "UNCAL",
                    "is_checkpoint": True,
                    "marks": [],
                    "geolocation": {
                        "crs": {"definition": "EPSG:4326"},
                        "coordinates": [52.0, 21.0, 100.0],
                        "sigmas": [0.01] * 3,
                    },
                },
                {
                    "id": "NOPROJ",
                    "is_checkpoint": False,
                    "marks": [],
                    "geolocation": {
                        "crs": {"definition": "EPSG:4326"},
                        "coordinates": [52.0, 21.0, 100.0],
                        "sigmas": [0.01] * 3,
                    },
                },
            ],
            "mtps": [
                {
                    "id": "MTP1",
                    "is_checkpoint": False,
                    "marks": [
                        {
                            "camera_id": CAMERA_IDS[0],
                            "position_px": [31.0, 32.0],
                            "accuracy": 1,
                        },
                        {
                            "camera_id": CAMERA_IDS[1],
                            "position_px": [33.0, 34.0],
                            "accuracy": 1,
                        },
                    ],
                },
                {"id": "MTP_UNCALIBRATED", "is_checkpoint": False, "marks": []},
                # Checkpoint MTPs don't affect the calibration: IMAGE_ONLY.
                {
                    "id": "MTP_CHK",
                    "is_checkpoint": True,
                    "marks": [
                        {
                            "camera_id": CAMERA_IDS[1],
                            "position_px": [41.0, 42.0],
                            "accuracy": 1,
                        },
                    ],
                },
                {
                    "id": "MTP_CHK_UNCAL",
                    "is_checkpoint": True,
                    "marks": [
                        {
                            "camera_id": CAMERA_IDS[0],
                            "position_px": [51.0, 52.0],
                            "accuracy": 1,
                        },
                    ],
                },
            ],
        },
    )
    write_json(
        root / "opf/projected_control_points.json",
        {
            "format": "opf-projected-control-points+json",
            "version": "1.0",
            "projected_gcps": [
                {
                    "id": "GCP1",
                    "coordinates": [1.0, 2.0, -70.0],
                    "sigmas": [0.01, 0.02, 0.03],
                },
                {
                    "id": "CHK1",
                    "coordinates": [4.0, 5.0, -71.0],
                    "sigmas": [0.01, 0.01, 0.01],
                },
                {
                    "id": "UNCAL",
                    "coordinates": [6.0, 7.0, -72.0],
                    "sigmas": [0.01, 0.01, 0.01],
                },
            ],
        },
    )
    write_json(
        root / "opf/calibrated_control_points.json",
        {
            "format": "opf-calibrated-control-points+json",
            "version": "1.0",
            "points": [
                {"id": "GCP1", "coordinates": [1.01, 2.02, -70.03]},
                {"id": "CHK1", "coordinates": [4.04, 5.05, -71.06]},
                {"id": "MTP1", "coordinates": [7.0, 8.0, -72.0]},
                {"id": "MTP_CHK", "coordinates": [9.0, 10.0, -73.0]},
            ],
        },
    )
    write_cloud(root / "opf/sparse", POINTS, OBSERVATIONS)

    calibration = item(
        "calibration",
        "opf/calibrated_cameras.json",
        "application/opf-calibrated-cameras+json",
    )
    calibration["resources"] += [
        {"format": "model/gltf+json", "uri": "opf/sparse/pcl.gltf"},
        {
            "format": "application/opf-calibrated-control-points+json",
            "uri": "opf/calibrated_control_points.json",
        },
    ]
    project = {
        "format": "application/opf-project+json",
        "version": "1.1",
        "id": "project-id",
        "name": "Synthetic",
        "items": [
            item(
                "scene_reference_frame",
                "opf/scene_reference_frame.json",
                "application/opf-scene-reference-frame+json",
            ),
            item(
                "camera_list",
                "opf/camera_list.json",
                "application/opf-camera-list+json",
            ),
            item(
                "input_cameras",
                "opf/input_cameras.json",
                "application/opf-input-cameras+json",
            ),
            item(
                "projected_input_cameras",
                "opf/projected_input_cameras.json",
                "application/opf-projected-input-cameras+json",
            ),
            item(
                "input_control_points",
                "opf/input_control_points.json",
                "application/opf-input-control-points+json",
            ),
            item(
                "projected_control_points",
                "opf/projected_control_points.json",
                "application/opf-projected-control-points+json",
            ),
            calibration,
        ],
    }
    path = root / "project.opf"
    write_json(path, project)
    return path


@pytest.fixture
def synthetic(tmp_path):
    path = write_project(tmp_path)
    with pytest.warns(UserWarning) as record:
        data = read_opf(path)
    return AtPackage.from_package_data(data), tmp_path, [str(w.message) for w in record]


def test_skips_what_cannot_be_stored_with_warnings(synthetic):
    _, _, messages = synthetic
    expected = [
        "1 cameras without calibration",
        "1 tie point observations in skipped cameras dropped",
        "1 GCPs without projected coordinates",
        "GCPs ['UNCAL'] have no calibrated position; it is left empty",
        "1 marker_projections in skipped cameras",
        "1 MTPs without calibrated position",
        "checkpoint MTPs ['MTP_CHK_UNCAL'] have no calibrated position",
    ]
    for text in expected:
        assert any(text in m for m in messages), (text, messages)


def test_crs_and_cameras(synthetic):
    block, _, _ = synthetic
    assert block.crs.name.startswith("ETRF2000-PL / CS92")
    cameras = block.cameras
    assert cameras.name.tolist() == ["CAM"]
    camera = cameras[0]
    assert camera.model == CameraDistortionModelType.FULL_OPENCV.value
    assert (camera.width, camera.height) == (5280, 3956)
    assert camera.sensor_pixel_size == pytest.approx(3.3e-6)
    np.testing.assert_allclose(
        camera.parameters,
        # Principal point moved to OpenCV's pixel-centre origin.
        [3735.0, 3735.0, 2639.5, 1979.5, -0.1, 0.01, 0.0004, -0.0003, -0.02, 0, 0, 0],
    )


def test_images(synthetic):
    block, root, _ = synthetic
    images = block.images
    assert images.name.tolist() == ["IMG_0.JPG", "IMG_1.JPG"]
    assert images[0].path == (root / "images/IMG_0.JPG").resolve().as_posix()
    np.testing.assert_allclose(images.position, np.array(POSITIONS) - SHIFT)
    np.testing.assert_allclose(
        images.rotation, opk_to_camera_rotvec(OPK, degrees=True)
    )
    # Priors only for the first capture, which has projected input values.
    first, second = images
    np.testing.assert_allclose(
        first.position_prior, np.array([3.1, -88.1, -0.3]) - SHIFT
    )
    np.testing.assert_allclose(
        first.position_covariance, np.diag([0.02, 0.03, 0.05]) ** 2
    )
    np.testing.assert_allclose(
        first.rotation_prior, opk_to_camera_rotvec([0.0, 0.0, -73.5], degrees=True)
    )
    assert second.position_prior is None and second.rotation_prior is None
    assert np.isnan(images.rotation_covariance).all()
    assert str(second.timestamp) == "2026-05-11 07:10:31"


def test_tie_points_and_observations(synthetic):
    block, _, _ = synthetic
    points = block.auto_tie_points
    np.testing.assert_allclose(points.position, np.array(POINTS) - SHIFT, atol=1e-4)
    np.testing.assert_allclose(points.color, [[10, 20, 30]] * 3)

    projections = block.auto_tie_projections
    got = sorted(
        (int(p), int(i), tuple(xy))
        for p, i, xy in zip(
            projections.point_index,
            projections.image_index,
            projections.position,
            strict=True,
        )
    )
    expected = sorted(
        (point, CAMERA_IDS.index(uid), tuple(np.subtract(pixel, 0.5)))
        for point, uid, pixel in OBSERVATIONS
        if uid != CAMERA_IDS[2]
    )
    assert got == expected


def test_control_points(synthetic):
    block, _, _ = synthetic
    markers = block.markers
    assert markers.name.tolist() == [
        "GCP1", "CHK1", "UNCAL", "MTP_CHK", "MTP_CHK_UNCAL"
    ]
    assert [g.type for g in markers] == [
        MarkerType.XYZ_CONTROL, MarkerType.XYZ_CHECK, MarkerType.XYZ_CHECK,
        MarkerType.IMAGE_ONLY, MarkerType.IMAGE_ONLY,
    ]
    np.testing.assert_allclose(
        markers.position[[0, 1, 3]],
        np.array([[1.01, 2.02, -70.03], [4.04, 5.05, -71.06], [9.0, 10.0, -73.0]])
        - SHIFT,
    )
    assert markers[2].position is None  # no calibrated position: not the prior
    assert markers[4].position is None
    np.testing.assert_allclose(
        markers.position_prior[:3],
        np.array([[1.0, 2.0, -70.0], [4.0, 5.0, -71.0], [6.0, 7.0, -72.0]]) - SHIFT,
    )
    np.testing.assert_allclose(
        markers[0].position_covariance, np.diag([0.01, 0.02, 0.03]) ** 2
    )
    for marker in markers[3:]:
        assert marker.position_prior is None
        assert marker.position_covariance is None
    marks = block.marker_projections
    assert marks.point_index.tolist() == [0, 1, 3, 4]
    assert marks.image_index.tolist() == [1, 0, 1, 0]
    np.testing.assert_allclose(
        marks.position, [[10.5, 11.5], [20.5, 21.5], [40.5, 41.5], [50.5, 51.5]]
    )
    assert markers["GCP1"].projections.images.name.tolist() == ["IMG_1.JPG"]

    mtps = block.manual_tie_points
    np.testing.assert_allclose(mtps.position, [np.array([7.0, 8.0, -72.0]) - SHIFT])
    assert np.isnan(mtps.color).all()
    mtp_marks = block.manual_tie_projections
    assert mtp_marks.image_index.tolist() == [0, 1]
    assert mtp_marks.point_index.tolist() == [0, 0]
    np.testing.assert_allclose(mtp_marks.position, [[30.5, 31.5], [32.5, 33.5]])
    assert mtps[0].track_length == 2


def test_metadata_and_atpackage_round_trip(synthetic, tmp_path):
    data, root, _ = synthetic
    assert dict(data.metadata) == {
        "opf.project_id": "project-id",
        "opf.project_name": "Synthetic",
    }
    with pytest.warns(UserWarning):
        block = AtPackage.from_opf(root)  # the folder holding project.opf
    out = tmp_path / "block.at.gpkg"
    block.to_atpackage(out)
    back = AtPackage.from_atpackage(out)
    assert len(back.auto_tie_projections) == 5
    assert back.crs is not None
    assert back.markers.type.tolist() == block.markers.type.tolist()
    assert back.markers["MTP_CHK"].position_prior is None
    np.testing.assert_array_equal(back.markers.position, block.markers.position)


@pytest.mark.filterwarnings("ignore:OPF:UserWarning")
def test_rejects_unsupported_input(tmp_path):
    (tmp_path / "x.opf").write_text('{"format": "something-else"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not an OPF project"):
        read_opf(tmp_path / "x.opf")

    fisheye = {
        "type": "fisheye",
        "principal_point_px": [1, 1],
        "affine": [1, 0, 0, 1],
        "polynomial": [0, 1],
        "is_p0_zero": True,
        "is_symmetric_affine": True,
    }
    with pytest.raises(NotImplementedError, match="fisheye"):
        read_opf(write_project(tmp_path / "fisheye", sensor_internals=fisheye))

    with pytest.raises(NotImplementedError, match="non-uniform"):
        read_opf(write_project(tmp_path / "scale", scale=(1.0, 1.0, 0.3048)))

    with pytest.raises(FileNotFoundError):
        read_opf(tmp_path / "missing.opf")


# --- real Pix4D export (not in the repository: data/ is gitignored) -----------


def project_points(points, position, rotvec, parameters):
    """Pixels of world points in one image, in the package's conventions."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6 = parameters
    camera = (points - position) @ Rotation.from_rotvec(rotvec).as_matrix()
    assert (camera[:, 2] > 0).all()
    x, y = camera[:, 0] / camera[:, 2], camera[:, 1] / camera[:, 2]
    r2 = x * x + y * y
    radial = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (
        1 + k4 * r2 + k5 * r2**2 + k6 * r2**3
    )
    xd = radial * x + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = radial * y + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.column_stack([fx * xd + cx, fy * yd + cy])


@pytest.mark.skipif(not ZATOR.is_dir(), reason="real OPF test dataset not available")
def test_real_export_reprojects_tie_points():
    block = AtPackage.from_opf(ZATOR / "project.opf")
    assert len(block.images) == 55
    assert len(block.auto_tie_points) == 239486
    assert len(block.auto_tie_projections) == 798394
    assert block.crs.to_epsg() is None and "CS2000/18" in block.crs.name

    positions = block.images.position
    priors = block.images.position_prior
    assert np.abs(positions - priors).max() < 1.0  # RTK priors vs calibrated, metres
    assert 5.5e6 < positions[:, 1].min() and 6.6e6 < positions[:, 0].min()  # E, N order

    errors = np.empty(len(block.auto_tie_projections))
    for image in block.images:
        projections = image.auto_tie_projections
        predicted = project_points(
            projections.points.position,
            image.position,
            image.rotation,
            image.camera.parameters,
        )
        errors[projections.rows] = np.linalg.norm(
            predicted - projections.position, axis=1
        )
    assert np.median(errors) < 0.6
    assert np.sqrt(np.mean(errors**2)) < 1.0


@pytest.mark.parametrize(
    ("uri", "name", "path"),
    [
        ("../images/a%20b.jpg", "a b.jpg", "{base}/images/a b.jpg"),
        ("file:///C:/images/a%20b.jpg", "a b.jpg", "C:/images/a b.jpg"),
        ("file://localhost/C:/images/a.jpg", "a.jpg", "C:/images/a.jpg"),
        ("file://server/share/a.jpg", "a.jpg", "//server/share/a.jpg"),
        ("C:/images/a.tif#page=2", "a.tif", "C:/images/a.tif#page=2"),
        ("https://host/img/a.jpg", "a.jpg", "https://host/img/a.jpg"),
    ],
)
def test_image_path_from_uri(tmp_path, uri, name, path):
    from atpackage.io.opf.read import _image_path

    base = tmp_path / "opf"
    expected = path.format(base=tmp_path.as_posix())
    assert _image_path(uri, base) == (name, expected)
