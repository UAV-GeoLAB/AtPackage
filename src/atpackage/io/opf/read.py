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
* ``markers`` / ``marker_projections``: the GCPs of the input control points
  (control or check), then the checkpoint MTPs as ``IMAGE_ONLY`` markers
  (OPF: they "do not affect" the calibration). ``position`` is left empty
  for markers without a calibrated position.
* ``manual_tie_points`` / ``manual_tie_projections``: the other MTPs.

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
from pyproj import CRS

from ...crs import as_spatial_ref_sys
from ...rotation import opk_to_camera_rotvec
from ...schema.enums import CameraDistortionModelType, MarkerType
from ...schema.geopackage import UNDEFINED_CARTESIAN, SpatialRefSys
from ...schema.tables import (
    AUTO_TIE_POINTS,
    AUTO_TIE_PROJECTIONS,
    CAMERAS,
    IMAGES,
    MANUAL_TIE_POINTS,
    MANUAL_TIE_PROJECTIONS,
    MARKER_PROJECTIONS,
    MARKERS,
    Columns,
    Table,
    parse_timestamps,
)
from .._package_data import PackageData, projection_columns
from ._gltf import read_sparse_cloud

PROJECT_FORMAT = "application/opf-project+json"
PROJECT_EXTENSION = ".opf"

_FULL_OPENCV = CameraDistortionModelType.FULL_OPENCV.value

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
    control points without coordinates) is skipped with a warning. The tables
    are checked when a block is built from them or they are written.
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
    tables: dict[str, Columns] = {CAMERAS.name: cameras, IMAGES.name: images}

    cloud_path = project.optional_resource_path(calibration, "gltf+json")
    if cloud_path is not None:
        tables.update(_tie_points(cloud_path, image_ids, frame))

    tables.update(_control_points(project, calibration, image_ids, frame))
    return PackageData(tables, _metadata(project.data), frame.crs)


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


def _diagonal_covariances(sigmas: np.ndarray) -> np.ndarray:
    """(N, 3, 3) covariance matrices with ``sigmas**2`` on the diagonal."""
    covariances = np.zeros((len(sigmas), 3, 3))
    covariances[:, [0, 1, 2], [0, 1, 2]] = np.square(sigmas)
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
) -> tuple[Columns, dict[int, int]]:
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
    n = len(rows)
    model = _FULL_OPENCV
    columns = {
        "name": names,
        "model": np.full(n, model.key),
        "model_name": [model.name] * n,
        "parameter_count": np.full(n, model.number_of_parameters),
        "parameter_description": [model.parameter_description] * n,
        "width": np.array(widths, dtype=np.int64),
        "height": np.array(heights, dtype=np.int64),
        "parameters": [np.array(p, dtype=np.float64) for p in parameters],
        "sensor_pixel_size": np.array(pixel_sizes, dtype=np.float64),
    }
    return columns, {sensor["id"]: index for index, sensor in enumerate(rows)}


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
) -> tuple[Columns, Columns, np.ndarray]:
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

    covariance = _diagonal_covariances(position_sigma)
    covariance[~has_position] = np.nan
    position_prior[~has_position] = np.nan
    images = {
        "name": names,
        "path": paths,
        "camera_index": np.array(
            [sensor_index[p["sensor_id"]] for p in pose], dtype=np.int64
        ),
        "position": position,
        "position_prior": position_prior,
        "position_covariance": covariance,
        "rotation": rotation,
        "rotation_prior": rotation_prior,
        "timestamp": parse_timestamps(times),
    }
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


# --- tie points ---------------------------------------------------------------


def _tie_points(
    path: Path, image_ids: np.ndarray, frame: _WorldFrame
) -> dict[str, Columns]:
    cloud = read_sparse_cloud(path)
    points = {"position": frame.to_world(cloud.positions)}
    if cloud.colors is not None:
        points["color"] = np.asarray(cloud.colors, dtype=np.float64)
    if cloud.observation_cameras is None:
        _warn(f"{path.name}: no image points; auto_tie_projections is empty")
        return {AUTO_TIE_POINTS.name: points}

    image_index = _image_indices(image_ids, cloud.observation_cameras)
    keep = image_index >= 0
    if not keep.all():
        _warn(f"{int((~keep).sum())} tie point observations in skipped cameras dropped")
    projections = projection_columns(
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
) -> dict[str, Columns]:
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

    mtps = inputs.get("mtps", [])
    check_mtps = [m for m in mtps if m.get("is_checkpoint")]
    tables = _markers(
        inputs.get("gcps", []), check_mtps, projected, calibrated, image_ids, frame
    )
    tables.update(
        _mtps([m for m in mtps if not m.get("is_checkpoint")], calibrated,
              image_ids, frame)
    )
    return tables


def _marks(
    table: Table, points: Iterable[dict[str, Any]], image_ids: np.ndarray
) -> Columns:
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
    return projection_columns(
        table,
        image_index[keep],
        np.asarray(point_index, dtype=np.int64)[keep],
        _to_opencv_pixels(pixels).reshape(-1, 2)[keep],
    )


def _markers(
    gcps: list[dict[str, Any]],
    check_mtps: list[dict[str, Any]],
    projected: dict[str, dict[str, Any]],
    calibrated: dict[str, list[float]],
    image_ids: np.ndarray,
    frame: _WorldFrame,
) -> dict[str, Columns]:
    """GCPs (with reference), then checkpoint MTPs as IMAGE_ONLY markers."""
    kept = [g for g in gcps if g["id"] in projected]
    if len(kept) < len(gcps):
        _warn(
            f"{len(gcps) - len(kept)} GCPs without projected coordinates are skipped "
            "(the project has no projected control points for them)"
        )
    uncalibrated = [g["id"] for g in kept if g["id"] not in calibrated]
    if uncalibrated:
        _warn(f"GCPs {uncalibrated} have no calibrated position; it is left empty")
    uncalibrated = [m["id"] for m in check_mtps if m["id"] not in calibrated]
    if uncalibrated:
        _warn(
            f"checkpoint MTPs {uncalibrated} have no calibrated position; "
            "it is left empty"
        )
    n, m = len(kept), len(check_mtps)
    # IMAGE_ONLY rows (the checkpoint MTPs) have no reference: NaN = NULL.
    prior = np.full((n + m, 3), np.nan)
    prior[:n] = frame.to_world(
        [projected[g["id"]]["coordinates"] for g in kept]
    ).reshape(n, 3)
    sigmas = frame.sigmas_to_world(
        [projected[g["id"]]["sigmas"] for g in kept]
    ).reshape(n, 3)
    covariance = np.full((n + m, 3, 3), np.nan)
    covariance[:n] = _diagonal_covariances(sigmas)
    points = [*kept, *check_mtps]
    position = np.full((n + m, 3), np.nan)
    for row, point in enumerate(points):
        if point["id"] in calibrated:
            position[row] = frame.to_world(calibrated[point["id"]])
    types = [
        MarkerType.XYZ_CHECK if g.get("is_checkpoint") else MarkerType.XYZ_CONTROL
        for g in kept
    ] + [MarkerType.IMAGE_ONLY] * m
    columns = {
        "name": [p["id"] for p in points],
        "type": np.array([int(t) for t in types], dtype=np.int64),
        "position": position,
        "position_prior": prior,
        "position_covariance": covariance,
    }
    return {
        MARKERS.name: columns,
        MARKER_PROJECTIONS.name: _marks(MARKER_PROJECTIONS, points, image_ids),
    }


def _mtps(
    mtps: list[dict[str, Any]],
    calibrated: dict[str, list[float]],
    image_ids: np.ndarray,
    frame: _WorldFrame,
) -> dict[str, Columns]:
    kept = [m for m in mtps if m["id"] in calibrated]
    if len(kept) < len(mtps):
        _warn(f"{len(mtps) - len(kept)} MTPs without calibrated position are skipped")
    position = frame.to_world([calibrated[m["id"]] for m in kept]).reshape(len(kept), 3)
    points = {"position": position}
    return {
        MANUAL_TIE_POINTS.name: points,
        MANUAL_TIE_PROJECTIONS.name: _marks(MANUAL_TIE_PROJECTIONS, kept, image_ids),
    }


# --- metadata -----------------------------------------------------------------


def _metadata(project: dict[str, Any]) -> dict[str, str]:
    values = {
        "opf.project_id": project.get("id"),
        "opf.project_name": project.get("name"),
    }
    return {k: str(v) for k, v in values.items() if v not in (None, "")}


def _warn(message: str) -> None:
    warnings.warn(f"OPF: {message}", UserWarning, stacklevel=3)
