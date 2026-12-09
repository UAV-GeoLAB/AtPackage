"""Reader of Pix4D Open Photogrammetry Format (OPF) projects.

Reads the calibration of an OPF project (``project.opf`` plus the files it
references) into the package tables. Specification:
https://pix4d.github.io/opf-spec/.

What is read:

* ``cameras``: perspective sensors with their calibrated internals (input
  internals for sensors without calibration) as ``FULL_OPENCV``: fx = fy = f,
  k1..k3 = R1..R3, p1 = T1, p2 = T2, k4..k6 = 0.
* ``images``: calibrated cameras in camera list order, with priors from the
  projected input cameras. Cameras without calibration are skipped.
* ``auto_tie_points`` / ``auto_tie_projections``: the calibration's sparse
  point cloud and its ``OPF_mesh_primitive_matches`` observations.
* ``gcps`` / ``gcp_projections`` and ``manual_tie_points`` /
  ``manual_tie_projections``: GCPs and MTPs of the input control points.
  ``position`` is left empty for GCPs without a calibrated position.

Conventions:

* World coordinates are the base CRS of the scene reference frame, in
  easting, northing, height order (the processing CRS minus its shift). This
  is the axis order pyproj uses with ``always_xy=True``, also for CRSs whose
  official order is northing first.
* OPF omega-phi-kappa are converted with
  :func:`atpackage.rotation.opk_to_camera_rotvec`.
* Pixel coordinates (principal points and image observations) follow the
  OpenCV frame: x right, y down, (0, 0) at the centre of the top-left pixel.
  OPF puts (0, 0) at the top-left corner of that pixel, so 0.5 px is
  subtracted from both coordinates.
* ``position_covariance`` holds the prior sigmas (OPF has no posterior
  covariances). ``rotation_covariance`` is left empty.
* Image paths are the camera list URIs resolved against the camera list file.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import SplitResult, unquote, urlsplit

import numpy as np
import pandas as pd
from pyproj import CRS

from ...crs import as_spatial_ref_sys
from ...rotation import opk_to_camera_rotvec
from ...schema.enums import CameraDistortionModelType, GcpType
from ...schema.geopackage import UNDEFINED_CARTESIAN, SpatialRefSys
from ...schema.tables import (
    AUTO_TIE_POINTS,
    AUTO_TIE_PROJECTIONS,
    CAMERAS,
    FLOAT64_BLOB_DTYPE,
    GCP_PROJECTIONS,
    GCPS,
    IMAGES,
    MANUAL_TIE_POINTS,
    MANUAL_TIE_PROJECTIONS,
    METADATA,
    Table,
)
from .._package_data import PackageData
from ._gltf import read_sparse_cloud

PROJECT_FORMAT = "application/opf-project+json"
PROJECT_EXTENSION = ".opf"

_FULL_OPENCV = CameraDistortionModelType.FULL_OPENCV.value.key

# OPF pixel origin: top-left corner of the top-left pixel; OpenCV: its centre.
_OPF_TO_OPENCV_PIXEL = -0.5


def _to_opencv_pixels(xy: Any) -> np.ndarray:
    """OPF pixel coordinates -> OpenCV pixel coordinates (same axes)."""
    return np.asarray(xy, dtype=np.float64) + _OPF_TO_OPENCV_PIXEL


def read_opf(path: str | os.PathLike[str]) -> PackageData:
    """Read the calibration of an OPF project.

    ``path`` is the project file (usually ``project.opf``) or a directory
    holding exactly one ``.opf`` file. Requires a ``calibration`` item.
    Data that can't be stored (uncalibrated cameras, observations in them,
    control points without coordinates) is skipped with a warning.
    """
    project = _Project.open(_project_file(Path(path)).resolve())
    frame = _world_frame(project)

    calibration = project.single_item("calibration")
    calibrated = project.load(calibration, "opf-calibrated-cameras+json")
    camera_list = project.load(
        project.single_item("camera_list"), "opf-camera-list+json"
    )
    input_item = project.single_item("input_cameras")
    input_cameras = project.load(input_item, "opf-input-cameras+json")
    projected = None
    if project.items("projected_input_cameras"):
        projected = project.load(
            project.single_item("projected_input_cameras"),
            "opf-projected-input-cameras+json",
        )

    cameras, images, image_ids = _images(
        project.resource_path(
            project.single_item("camera_list"), "opf-camera-list+json"
        ),
        camera_list,
        input_cameras,
        calibrated,
        projected,
        frame,
    )
    tables: dict[str, pd.DataFrame] = {CAMERAS.name: cameras, IMAGES.name: images}

    cloud_path = project.optional_resource_path(calibration, "gltf+json")
    if cloud_path is not None:
        tables.update(_tie_points(cloud_path, image_ids, frame))

    tables.update(_control_points(project, calibration, image_ids, frame))
    tables[METADATA.name] = _metadata(project.data)

    all_tables = (
        CAMERAS,
        IMAGES,
        AUTO_TIE_POINTS,
        AUTO_TIE_PROJECTIONS,
        MANUAL_TIE_POINTS,
        MANUAL_TIE_PROJECTIONS,
        GCPS,
        GCP_PROJECTIONS,
        METADATA,
    )
    validated = {
        table.name: table.schema.validate(tables[table.name])
        if table.name in tables
        else table.empty()
        for table in all_tables
    }
    return PackageData(validated, frame.crs)


# --- project structure --------------------------------------------------------


def _project_file(path: Path) -> Path:
    if path.is_dir():
        candidates = sorted(path.glob(f"*{PROJECT_EXTENSION}"))
        if len(candidates) != 1:
            raise ValueError(
                f"{path}: expected one {PROJECT_EXTENSION} file, not {len(candidates)}"
            )
        return candidates[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _format_matches(format_: str, suffix: str) -> bool:
    # The spec writes some formats with and some without "application/".
    return format_.split("/")[-1] == suffix.split("/")[-1]


@dataclass(frozen=True)
class _Project:
    path: Path
    data: dict[str, Any]

    @classmethod
    def open(cls, path: Path) -> _Project:
        data = _load_json(path)
        if data.get("format") != PROJECT_FORMAT:
            raise ValueError(
                f"{path} is not an OPF project (format {data.get('format')!r})"
            )
        version = str(data.get("version", ""))
        if not version.startswith("1."):
            raise ValueError(
                f"{path}: OPF version {version!r} is not supported (1.x is)"
            )
        return cls(path, data)

    def items(self, item_type: str) -> list[dict[str, Any]]:
        return [
            item for item in self.data.get("items", []) if item["type"] == item_type
        ]

    def single_item(self, item_type: str) -> dict[str, Any]:
        found = self.items(item_type)
        if len(found) != 1:
            raise ValueError(
                f"{self.path}: expected one {item_type!r} item, found {len(found)}"
            )
        return found[0]

    def optional_resource_path(self, item: dict[str, Any], format_: str) -> Path | None:
        uris = [
            r["uri"] for r in item["resources"] if _format_matches(r["format"], format_)
        ]
        if len(uris) > 1:
            raise ValueError(
                f"{self.path}: item {item['type']!r} has several {format_!r}"
            )
        return self.path.parent / unquote(uris[0]) if uris else None

    def resource_path(self, item: dict[str, Any], format_: str) -> Path:
        path = self.optional_resource_path(item, format_)
        if path is None:
            raise ValueError(
                f"{self.path}: item {item['type']!r} has no {format_!r} resource"
            )
        return path

    def load(self, item: dict[str, Any], format_: str) -> dict[str, Any]:
        return _load_json(self.resource_path(item, format_))


# --- coordinates --------------------------------------------------------------


@dataclass(frozen=True)
class _WorldFrame:
    """Processing CRS -> world: ``world = (processing - shift) / scale``."""

    shift: np.ndarray
    scale: float
    crs: SpatialRefSys

    def to_world(self, xyz: Any) -> np.ndarray:
        return (np.asarray(xyz, dtype=np.float64) - self.shift) / self.scale

    def sigmas_to_world(self, sigmas: Any) -> np.ndarray:
        return np.asarray(sigmas, dtype=np.float64) / self.scale


def _world_frame(project: _Project) -> _WorldFrame:
    if not project.items("scene_reference_frame"):
        return _WorldFrame(np.zeros(3), 1.0, UNDEFINED_CARTESIAN)
    frame = project.load(
        project.single_item("scene_reference_frame"), "opf-scene-reference-frame+json"
    )
    definition = frame["crs"]["definition"]
    base_to_canonical = frame["base_to_canonical"]
    scale = np.asarray(base_to_canonical["scale"], dtype=np.float64)
    # Rotations stay valid only if processing and world differ by a translation
    # and a uniform scale.
    if not np.allclose(scale, scale[0], rtol=1e-12, atol=0.0):
        raise NotImplementedError(
            f"{project.path}: non-uniform base_to_canonical scale {scale.tolist()} "
            "is not supported"
        )
    _check_axis_order(
        CRS.from_user_input(definition),
        bool(base_to_canonical["swap_xy"]),
        project.path,
    )
    return _WorldFrame(
        shift=np.asarray(base_to_canonical["shift"], dtype=np.float64),
        scale=float(scale[0]),
        crs=as_spatial_ref_sys(definition),
    )


def _check_axis_order(crs: CRS, swap_xy: bool, path: Path) -> None:
    """The processing axes must be the easting-first axes of the base CRS.

    OPF swaps X and Y of left-handed base CRSs, which for map projections are
    the northing-first ones (e.g. EPSG:2177). The swapped axes are then the
    easting-first order used for world coordinates.
    """
    horizontal = crs.sub_crs_list[0] if crs.is_compound else crs
    axes = horizontal.axis_info
    if len(axes) < 2:
        return
    northing_first = axes[0].direction.lower() in ("north", "south")
    if northing_first != swap_xy:
        raise NotImplementedError(
            f"{path}: swap_xy = {swap_xy} with {horizontal.name!r} "
            f"(first axis {axes[0].direction}) is not supported"
        )


# --- cameras and images -------------------------------------------------------


def _blobs(values: Any) -> list[bytes]:
    """One little-endian float64 blob per row of a 2D array."""
    array = np.ascontiguousarray(values, dtype=FLOAT64_BLOB_DTYPE)
    if len(array) == 0:
        return []
    row = np.dtype((np.void, array.shape[1] * array.itemsize))
    return array.view(row).ravel().tolist()


def _diagonal_covariances(sigmas: np.ndarray) -> np.ndarray:
    """(N, 9) row-major covariance matrices with ``sigmas**2`` on the diagonal."""
    covariances = np.zeros((len(sigmas), 9))
    covariances[:, [0, 4, 8]] = np.square(sigmas)
    return covariances


def _perspective_parameters(internals: dict[str, Any], sensor: str) -> list[float]:
    if internals["type"] != "perspective":
        raise NotImplementedError(
            f"sensor {sensor!r}: {internals['type']!r} cameras are not supported"
        )
    f = internals["focal_length_px"]
    cx, cy = _to_opencv_pixels(internals["principal_point_px"]).tolist()
    k1, k2, k3 = internals.get("radial_distortion", [0.0, 0.0, 0.0])
    t1, t2 = internals.get("tangential_distortion", [0.0, 0.0])
    # fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6 (verified by reprojection:
    # OPF T1, T2 are OpenCV p1, p2 without change).
    return [f, f, cx, cy, k1, k2, t1, t2, k3, 0.0, 0.0, 0.0]


def _cameras(
    input_cameras: dict[str, Any], calibrated: dict[str, Any], used: set[int]
) -> tuple[pd.DataFrame, dict[int, int]]:
    calibrated_internals = {
        s["id"]: s["internals"] for s in calibrated.get("sensors", [])
    }
    rows = [s for s in input_cameras["sensors"] if s["id"] in used]
    missing = used - {s["id"] for s in rows}
    if missing:
        raise ValueError(f"calibrated cameras use unknown sensors {sorted(missing)}")
    names, widths, heights, parameters, pixel_sizes = [], [], [], [], []
    for sensor in rows:
        name = sensor.get("name") or str(sensor["id"])
        internals = calibrated_internals.get(sensor["id"], sensor["internals"])
        names.append(name)
        widths.append(sensor["image_size_px"][0])
        heights.append(sensor["image_size_px"][1])
        parameters.append(_perspective_parameters(internals, name))
        pixel_size_um = sensor.get("pixel_size_um")
        pixel_sizes.append(np.nan if pixel_size_um is None else pixel_size_um * 1e-6)
    df = pd.DataFrame(
        {
            "name": names,
            "model": pd.array([_FULL_OPENCV] * len(rows), dtype="Int8"),
            "width": pd.array(widths, dtype="UInt32"),
            "height": pd.array(heights, dtype="UInt32"),
            "parameters": pd.Series(_blobs(parameters) if rows else [], dtype=object),
            "sensor_pixel_size": pd.Series(pixel_sizes, dtype=np.float64),
        }
    )
    return df, {sensor["id"]: index for index, sensor in enumerate(rows)}


_DRIVE_IN_URI_PATH = re.compile(r"^/[A-Za-z]:")


def _file_uri_path(parts: SplitResult) -> Path:
    """Local path of a ``file:`` URI (``Path.from_uri`` needs Python 3.13)."""
    path = unquote(parts.path)
    if parts.netloc and parts.netloc != "localhost":  # file://server/share/a.jpg
        return Path(f"//{parts.netloc}{path}")
    if _DRIVE_IN_URI_PATH.match(path):  # file:///C:/images/a.jpg
        path = path[1:]
    return Path(path)


def _image_path(uri: str, base: Path) -> tuple[str, str]:
    """(name, path) of a camera list URI."""
    parts = urlsplit(uri)
    if len(parts.scheme) > 1 and parts.scheme != "file":  # remote; 1 letter = drive
        return PurePosixPath(unquote(parts.path)).name, uri
    if parts.scheme == "file":
        local = _file_uri_path(parts)
    elif len(parts.scheme) == 1:  # Windows path such as C:/images/a.jpg
        local = Path(unquote(uri.split("#")[0]))
    else:
        local = base / unquote(parts.path)
    path = Path(os.path.normpath(local)).as_posix()
    if parts.fragment:  # e.g. #page=2 of a multi-page image
        path += "#" + parts.fragment
    return local.name, path


def _images(
    camera_list_path: Path,
    camera_list: dict[str, Any],
    input_cameras: dict[str, Any],
    calibrated: dict[str, Any],
    projected: dict[str, Any] | None,
    frame: _WorldFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """cameras, images and the OPF camera id of each image row."""
    poses = {c["id"]: c for c in calibrated["cameras"]}
    listed = [c for c in camera_list["cameras"] if c["id"] in poses]
    skipped = len(camera_list["cameras"]) - len(listed)
    if skipped:
        _warn(f"{skipped} cameras without calibration are skipped")
    cameras, sensor_index = _cameras(
        input_cameras, calibrated, {poses[c["id"]]["sensor_id"] for c in listed}
    )

    capture_of: dict[int, dict[str, Any]] = {}
    for capture in input_cameras["captures"]:
        for camera in capture["cameras"]:
            capture_of[camera["id"]] = capture
    priors = {c["id"]: c for c in (projected or {}).get("captures", [])}

    n = len(listed)
    names, paths, times = [], [], []
    position_prior = np.full((n, 3), np.nan)
    position_sigma = np.full((n, 3), np.nan)
    opk_prior = np.full((n, 3), np.nan)
    for row, camera in enumerate(listed):
        name, path = _image_path(camera["uri"], camera_list_path.parent)
        names.append(name)
        paths.append(path)
        capture = capture_of.get(camera["id"])
        times.append(None if capture is None else capture.get("time"))
        prior = _capture_prior(capture, camera["id"], priors)
        if prior is None:
            continue
        if "geolocation" in prior:
            position_prior[row] = frame.to_world(prior["geolocation"]["position"])
            position_sigma[row] = frame.sigmas_to_world(prior["geolocation"]["sigmas"])
        if "orientation" in prior:
            opk_prior[row] = prior["orientation"]["angles_deg"]

    pose = [poses[c["id"]] for c in listed]
    position = frame.to_world([p["position"] for p in pose]).reshape(n, 3)
    rotation = opk_to_camera_rotvec(
        np.array([p["orientation_deg"] for p in pose]).reshape(n, 3), degrees=True
    )
    has_position = ~np.isnan(position_prior).any(axis=1)
    has_rotation = ~np.isnan(opk_prior).any(axis=1)
    rotation_prior = np.full((n, 3), np.nan)
    if has_rotation.any():
        rotation_prior[has_rotation] = opk_to_camera_rotvec(
            opk_prior[has_rotation], degrees=True
        )

    images = pd.DataFrame(
        {
            "name": names,
            "path": paths,
            "camera_index": pd.array(
                [sensor_index[p["sensor_id"]] for p in pose], dtype="UInt8"
            ),
            "position": pd.Series(_blobs(position), dtype=object),
            "position_prior": _optional_blobs(position_prior, has_position),
            "position_covariance": _optional_blobs(
                _diagonal_covariances(position_sigma), has_position
            ),
            "rotation": pd.Series(_blobs(rotation), dtype=object),
            "rotation_prior": _optional_blobs(rotation_prior, has_rotation),
            "rotation_covariance": pd.Series([None] * n, dtype=object),
            "timestamp": _timestamps(times),
            "strip_index": pd.array([pd.NA] * n, dtype="UInt8"),
        }
    )
    image_ids = np.array([c["id"] for c in listed], dtype=np.uint64)
    return cameras, images, image_ids


def _capture_prior(
    capture: dict[str, Any] | None, camera_id: int, priors: dict[int, dict[str, Any]]
) -> dict[str, Any] | None:
    """Projected prior of the capture, for its reference camera only.

    In a rig, the capture prior is the pose of the reference camera; the
    other cameras are offset by the rig relatives.
    """
    if capture is None or capture["id"] not in priors:
        return None
    reference = capture.get("reference_camera_id")
    if reference is None and len(capture["cameras"]) == 1:
        reference = capture["cameras"][0]["id"]
    return priors[capture["id"]] if reference == camera_id else None


def _optional_blobs(values: np.ndarray, present: np.ndarray) -> pd.Series:
    blobs: list[bytes | None] = [None] * len(values)
    for row, blob in zip(np.flatnonzero(present), _blobs(values[present]), strict=True):
        blobs[row] = blob
    return pd.Series(blobs, dtype=object)


def _timestamps(times: list[str | None]) -> pd.Series:
    """ISO 8601 times as naive UTC; times without a zone are taken as UTC."""
    parsed = pd.to_datetime(pd.Series(times, dtype=object), utc=True, format="ISO8601")
    return parsed.dt.tz_localize(None).astype("datetime64[us]")


def _image_indices(image_ids: np.ndarray, camera_ids: np.ndarray) -> np.ndarray:
    """Row of each OPF camera id in the images table, -1 if it isn't there."""
    result = np.full(len(camera_ids), -1, dtype=np.int64)
    if len(image_ids) == 0 or len(camera_ids) == 0:
        return result
    order = np.argsort(image_ids)
    sorted_ids = image_ids[order]
    slot = np.minimum(np.searchsorted(sorted_ids, camera_ids), len(sorted_ids) - 1)
    found = sorted_ids[slot] == camera_ids
    result[found] = order[slot[found]]
    return result


def _projections(
    table: Table, image_index: np.ndarray, point_index: np.ndarray, pixels: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_index": pd.array(image_index, dtype="UInt32"),
            # tie_point_index, or gcp_index for gcp_projections
            table.columns[1].name: pd.array(point_index, dtype="Int64"),
            "position": pd.Series(_blobs(pixels.reshape(-1, 2)), dtype=object),
        },
        columns=[c.name for c in table.columns],
    )


# --- tie points ---------------------------------------------------------------


def _tie_points(
    path: Path, image_ids: np.ndarray, frame: _WorldFrame
) -> dict[str, pd.DataFrame]:
    cloud = read_sparse_cloud(path)
    colors = (
        _blobs(cloud.colors)
        if cloud.colors is not None
        else [None] * len(cloud.positions)
    )
    points = pd.DataFrame(
        {
            "position": pd.Series(
                _blobs(frame.to_world(cloud.positions)), dtype=object
            ),
            "color": pd.Series(colors, dtype=object),
        }
    )
    if cloud.observation_cameras is None:
        _warn(f"{path.name}: no image points; auto_tie_projections is empty")
        return {AUTO_TIE_POINTS.name: points}

    image_index = _image_indices(image_ids, cloud.observation_cameras)
    keep = image_index >= 0
    if not keep.all():
        _warn(f"{int((~keep).sum())} tie point observations in skipped cameras dropped")
    projections = _projections(
        AUTO_TIE_PROJECTIONS,
        image_index[keep],
        cloud.observation_points[keep],
        _to_opencv_pixels(cloud.pixel_coordinates[keep]),
    )
    return {AUTO_TIE_POINTS.name: points, AUTO_TIE_PROJECTIONS.name: projections}


# --- control points -----------------------------------------------------------


def _control_points(
    project: _Project,
    calibration: dict[str, Any],
    image_ids: np.ndarray,
    frame: _WorldFrame,
) -> dict[str, pd.DataFrame]:
    if not project.items("input_control_points"):
        return {}
    inputs = project.load(
        project.single_item("input_control_points"), "opf-input-control-points+json"
    )
    projected: dict[str, dict[str, Any]] = {}
    if project.items("projected_control_points"):
        data = project.load(
            project.single_item("projected_control_points"),
            "opf-projected-control-points+json",
        )
        projected = {p["id"]: p for p in data.get("projected_gcps", [])}
    calibrated_path = project.optional_resource_path(
        calibration, "opf-calibrated-control-points+json"
    )
    calibrated: dict[str, list[float]] = {}
    if calibrated_path is not None:
        data = _load_json(calibrated_path)
        calibrated = {p["id"]: p["coordinates"] for p in data.get("points", [])}

    tables = _gcps(inputs.get("gcps", []), projected, calibrated, image_ids, frame)
    tables.update(_mtps(inputs.get("mtps", []), calibrated, image_ids, frame))
    return tables


def _marks(
    table: Table, points: Iterable[dict[str, Any]], image_ids: np.ndarray
) -> pd.DataFrame:
    camera_ids, point_index, pixels = [], [], []
    for index, point in enumerate(points):
        for mark in point.get("marks", []):
            camera_ids.append(mark["camera_id"])
            point_index.append(index)
            pixels.append(mark["position_px"])
    image_index = _image_indices(
        np.asarray(image_ids), np.array(camera_ids, dtype=np.uint64)
    )
    keep = image_index >= 0
    if not keep.all():
        _warn(f"{int((~keep).sum())} {table.name} in skipped cameras are dropped")
    return _projections(
        table,
        image_index[keep],
        np.asarray(point_index, dtype=np.int64)[keep],
        _to_opencv_pixels(pixels).reshape(-1, 2)[keep],
    )


def _gcps(
    gcps: list[dict[str, Any]],
    projected: dict[str, dict[str, Any]],
    calibrated: dict[str, list[float]],
    image_ids: np.ndarray,
    frame: _WorldFrame,
) -> dict[str, pd.DataFrame]:
    kept = [g for g in gcps if g["id"] in projected]
    if len(kept) < len(gcps):
        _warn(
            f"{len(gcps) - len(kept)} GCPs without projected coordinates are skipped "
            "(the project has no projected control points for them)"
        )
    uncalibrated = [g["id"] for g in kept if g["id"] not in calibrated]
    if uncalibrated:
        _warn(f"GCPs {uncalibrated} have no calibrated position; it is left empty")
    n = len(kept)
    prior = frame.to_world([projected[g["id"]]["coordinates"] for g in kept]).reshape(
        n, 3
    )
    sigmas = frame.sigmas_to_world(
        [projected[g["id"]]["sigmas"] for g in kept]
    ).reshape(n, 3)
    position = np.full((n, 3), np.nan)
    for row, gcp in enumerate(kept):
        if gcp["id"] in calibrated:
            position[row] = frame.to_world(calibrated[gcp["id"]])
    has_position = ~np.isnan(position).any(axis=1)
    types = [
        GcpType.XYZ_CHECK if g.get("is_checkpoint") else GcpType.XYZ_CONTROL
        for g in kept
    ]
    points = pd.DataFrame(
        {
            "name": [g["id"] for g in kept],
            "type": pd.array([int(t) for t in types], dtype="UInt8"),
            "position": _optional_blobs(position, has_position),
            "position_prior": pd.Series(_blobs(prior), dtype=object),
            "position_covariance": pd.Series(
                _blobs(_diagonal_covariances(sigmas)), dtype=object
            ),
        },
        columns=[c.name for c in GCPS.columns],
    )
    return {
        GCPS.name: points,
        GCP_PROJECTIONS.name: _marks(GCP_PROJECTIONS, kept, image_ids),
    }


def _mtps(
    mtps: list[dict[str, Any]],
    calibrated: dict[str, list[float]],
    image_ids: np.ndarray,
    frame: _WorldFrame,
) -> dict[str, pd.DataFrame]:
    kept = [m for m in mtps if m["id"] in calibrated]
    if len(kept) < len(mtps):
        _warn(f"{len(mtps) - len(kept)} MTPs without calibrated position are skipped")
    position = frame.to_world([calibrated[m["id"]] for m in kept]).reshape(len(kept), 3)
    points = pd.DataFrame(
        {
            "position": pd.Series(_blobs(position), dtype=object),
            "color": pd.Series([None] * len(kept), dtype=object),
        }
    )
    return {
        MANUAL_TIE_POINTS.name: points,
        MANUAL_TIE_PROJECTIONS.name: _marks(MANUAL_TIE_PROJECTIONS, kept, image_ids),
    }


# --- metadata -----------------------------------------------------------------


def _metadata(project: dict[str, Any]) -> pd.DataFrame:
    values = {
        "opf.project_id": project.get("id"),
        "opf.project_name": project.get("name"),
    }
    values = {k: str(v) for k, v in values.items() if v not in (None, "")}
    return pd.DataFrame(
        {
            "key": pd.Series(list(values), dtype="str"),
            "value": pd.Series(list(values.values()), dtype="str"),
        }
    )


def _warn(message: str) -> None:
    warnings.warn(f"OPF: {message}", UserWarning, stacklevel=3)
