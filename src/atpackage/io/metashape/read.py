"""Reader of Agisoft Metashape projects, through the Metashape Python API.

Needs the ``Metashape`` module (Metashape Pro, or its stand-alone Python
module); it is imported only when a function here is called, so the rest of
the package works without it.

What is read from one chunk:

* ``cameras``: frame sensors used by aligned images, with their adjusted
  calibration as the ``METASHAPE`` model: the parameters of the Metashape
  frame camera (f, K1..K4, P1, P2, B1, B2) unchanged, and the principal point
  as package pixel coordinates (see
  :class:`atpackage.schema.enums.CameraDistortionModelType`).
* ``images``: aligned regular cameras in chunk order, with priors from the
  camera references.
* ``auto_tie_points`` / ``auto_tie_projections``: valid tie points and their
  projections in the aligned cameras.
* ``gcps`` / ``gcp_projections``: regular markers with reference coordinates
  (reference enabled: control point, disabled: check point). ``position`` is
  left empty for markers without an estimated position.
* ``manual_tie_points`` / ``manual_tie_projections``: regular markers without
  reference coordinates.

Conventions:

* World coordinates, chosen with ``crs``:

  - ``"ecef"``: the geocentric CRS of the chunk CRS datum;
  - ``"enu"``: a topocentric east-north-up frame on that datum, with its
    origin on the ellipsoid below the centre of the chunk region;
  - ``"crs"``: the chunk CRS itself (easting, northing, height), or the
    chunk's local coordinates for a chunk that isn't georeferenced.

* ``position`` is the projection centre; ``rotation`` is the camera ->
  world rotation of Metashape's camera frame (x right, y down, z forward).
  In ``"crs"`` mode the rotation refers to the local frame of the chunk CRS at
  each image (as Metashape reports omega-phi-kappa).
* Camera references are GNSS antenna positions and the yaw-pitch-roll (or
  omega-phi-kappa) of the camera body frame. They are reduced to the
  projection centre and the camera frame with the sensor's GPS/INS offset and
  the estimated camera rotation, so ``position_prior`` is comparable with
  ``position``. Only enabled references are read, and only for cameras of
  master sensors.
* ``position_covariance`` of images and GCPs holds the prior accuracy
  (reference accuracy, or the chunk default), rotated to the world axes.
  ``rotation_covariance`` is left empty.
* Pixel coordinates follow OpenCV: (0, 0) at the centre of the top-left
  pixel. Metashape puts (0, 0) at the corner of the image, so 0.5 px is
  subtracted from principal points and image measurements.
* Timestamps come from the EXIF ``DateTimeOriginal`` (with
  ``SubSecTimeOriginal`` and ``OffsetTimeOriginal`` if present); times without
  an offset are taken as UTC.

Transformations to a CRS with a geoid-based vertical datum need the geoid
grid. The stand-alone ``Metashape`` module has no geoids folder, and Metashape
crashes the Python process (it doesn't raise) when the grid is missing:
register it first through ``geoids_dir`` or ``geoids`` (or
``Metashape.CoordinateSystem.addGeoid``).
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pyproj import CRS
from pyproj.exceptions import CRSError
from scipy.spatial.transform import Rotation

from ...crs import as_spatial_ref_sys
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

if TYPE_CHECKING:
    import Metashape

type OutputCrs = Literal["enu", "ecef", "crs"]
OUTPUT_CRS: tuple[str, ...] = ("enu", "ecef", "crs")

# Suffixes of the geoid grids registered by register_geoids.
GEOID_EXTENSIONS: tuple[str, ...] = (".tif", ".tiff", ".gtx")

_METASHAPE_MODEL = CameraDistortionModelType.METASHAPE.value.key

# Metashape pixel origin: top-left corner of the image; OpenCV: centre of the
# top-left pixel.
_METASHAPE_TO_OPENCV_PIXEL = -0.5

# Camera frame -> body frame of the GPS/INS offset, by sensor axes.
_AERIAL_FLIP = np.diag([1.0, -1.0, -1.0])
_TERRESTRIAL_FLIP = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
])


def read_metashape(
    path: str | os.PathLike[str],
    chunk_name: str | None = None,
    crs: OutputCrs = "enu",
    *,
    geoids: Iterable[str | os.PathLike[str]] = (),
    geoids_dir: str | os.PathLike[str] | None = None,
) -> PackageData:
    """Read one chunk of a Metashape project (``.psx``) read-only.

    ``chunk_name`` is the chunk label; ``None`` takes the active chunk.
    ``crs`` selects the world coordinates (see the module docstring).
    ``geoids`` are geoid grids to register before reading; ``geoids_dir`` is
    a folder whose grids are all registered (see :func:`register_geoids`),
    e.g. the ``geoids`` folder of a Metashape Pro installation.
    """
    import Metashape

    if geoids_dir is not None:
        register_geoids(geoids_dir)
    for geoid in geoids:
        Metashape.CoordinateSystem.addGeoid(str(geoid))
    document = Metashape.Document()
    document.open(str(path), read_only=True, ignore_lock=True)
    return read_chunk(_select_chunk(document, chunk_name), crs)


def register_geoids(folder: str | os.PathLike[str]) -> list[Path]:
    """Register every geoid grid in ``folder`` with Metashape; returns them.

    Grids are the files with a :data:`GEOID_EXTENSIONS` suffix, e.g.
    ``C:/Program Files/Agisoft/Metashape Pro/geoids``. Subfolders aren't
    searched.
    """
    import Metashape

    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"geoids folder {folder} doesn't exist")
    grids = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in GEOID_EXTENSIONS
    )
    if not grids:
        _warn(f"no geoid grids ({', '.join(GEOID_EXTENSIONS)}) in {folder}")
    for grid in grids:
        Metashape.CoordinateSystem.addGeoid(str(grid))
    return grids


def read_chunk(chunk: Metashape.Chunk, crs: OutputCrs = "enu") -> PackageData:
    """Read an open Metashape chunk (e.g. ``Metashape.app.document.chunk``)."""
    if crs not in OUTPUT_CRS:
        raise ValueError(f"crs must be one of {OUTPUT_CRS}, not {crs!r}")
    frame = _world_frame(chunk, crs)
    cameras, images, aligned = _images(chunk, frame)
    image_rows = {camera.key: row for row, camera in enumerate(aligned)}

    tables: dict[str, pd.DataFrame] = {CAMERAS.name: cameras, IMAGES.name: images}
    tables.update(_tie_points(chunk, aligned, frame))
    tables.update(_markers(chunk, image_rows, frame))
    tables[METADATA.name] = _metadata(chunk, crs)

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


def _select_chunk(document: Metashape.Document, label: str | None) -> Metashape.Chunk:
    if label is None:
        if document.chunk is None:
            raise ValueError("the project has no active chunk")
        return document.chunk
    found = [chunk for chunk in document.chunks if chunk.label == label]
    if len(found) != 1:
        labels = [chunk.label for chunk in document.chunks]
        raise ValueError(
            f"expected one chunk labelled {label!r}, found {len(found)} in {labels}"
        )
    return found[0]


# --- Metashape <-> numpy ------------------------------------------------------


def _vector(values: Any) -> Metashape.Vector:
    import Metashape

    return Metashape.Vector([float(v) for v in values])


def _array(vector: Metashape.Vector) -> np.ndarray:
    return np.array([vector[i] for i in range(vector.size)], dtype=np.float64)


def _matrix(matrix: Metashape.Matrix) -> np.ndarray:
    rows, _ = matrix.size
    return np.array([_array(matrix.row(i)) for i in range(rows)], dtype=np.float64)


def _xyz(vector: Metashape.Vector) -> tuple[float, float, float]:
    return vector.x, vector.y, vector.z


def _pyproj_crs(crs: Metashape.CoordinateSystem) -> CRS:
    """pyproj CRS of a Metashape CRS: authority code, then WKT1, then WKT2.

    Metashape's WKT2 has no AXIS nodes, which PROJ rejects; its WKT1 is read
    with the default easting, northing (, height) axes.
    """
    if crs.authority:
        try:
            return CRS.from_user_input(crs.authority.replace("::", ":"))
        except CRSError:
            pass
    try:
        return CRS.from_wkt(crs.wkt)
    except CRSError:
        return CRS.from_wkt(crs.wkt2)


def _topocentric_crs(geographic: CRS, lon: float, lat: float, h: float) -> CRS:
    """East-north-up topocentric CRS at (lon, lat, h) on ``geographic``'s datum."""
    if geographic.is_geographic and len(geographic.axis_info) == 3:
        geographic = geographic.to_2d()

    def parameter(name: str, value: float, unit: str, code: int) -> dict[str, Any]:
        return {
            "name": name,
            "value": value,
            "unit": unit,
            "id": {"authority": "EPSG", "code": code},
        }

    def axis(name: str, abbreviation: str, direction: str) -> dict[str, Any]:
        return {
            "name": name,
            "abbreviation": abbreviation,
            "direction": direction,
            "unit": "metre",
        }

    return CRS.from_json_dict({
        "type": "ProjectedCRS",
        "name": f"Topocentric ENU (lat {lat:.9f}, lon {lon:.9f}, h {h:.3f})",
        "base_crs": geographic.to_json_dict(),
        "conversion": {
            "name": "Topocentric",
            "method": {
                "name": "Geographic/topocentric conversions",
                "id": {"authority": "EPSG", "code": 9837},
            },
            "parameters": [
                parameter("Latitude of topocentric origin", lat, "degree", 8834),
                parameter("Longitude of topocentric origin", lon, "degree", 8835),
                parameter("Ellipsoidal height of topocentric origin", h, "metre", 8836),
            ],
        },
        "coordinate_system": {
            "subtype": "Cartesian",
            "axis": [
                axis("Easting", "E", "east"),
                axis("Northing", "N", "north"),
                axis("Ellipsoidal height", "U", "up"),
            ],
        },
    })


# --- coordinates --------------------------------------------------------------


@dataclass(frozen=True)
class _WorldFrame:
    """Chunk internal coordinates -> cartesian (geocentric) -> world.

    ``cartesian`` is the geocentric CRS of the chunk CRS; ``None`` for chunks
    that aren't georeferenced, whose cartesian coordinates are the chunk's
    local coordinates and also the world coordinates.
    """

    kind: str
    crs: SpatialRefSys
    internal_to_cartesian_matrix: np.ndarray  # 4x4, with scale
    projected: Metashape.CoordinateSystem | None  # chunk CRS
    cartesian: Metashape.CoordinateSystem | None
    cartesian_to_topocentric: np.ndarray | None  # 4x4, "enu" only

    @property
    def internal_rotation(self) -> np.ndarray:
        """Rotation part of internal -> cartesian, without its scale."""
        linear = self.internal_to_cartesian_matrix[:3, :3]
        return linear / np.cbrt(np.linalg.det(linear))

    def internal_to_cartesian(self, xyz: Any) -> np.ndarray:
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        matrix = self.internal_to_cartesian_matrix
        return xyz @ matrix[:3, :3].T + matrix[:3, 3]

    def to_world(self, xyz: Any) -> np.ndarray:
        """Cartesian points (N, 3) -> world coordinates (N, 3)."""
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if self.cartesian is None or self.kind == "ecef":
            return xyz.copy()
        if self.kind == "enu":
            matrix = self.cartesian_to_topocentric
            return xyz @ matrix[:3, :3].T + matrix[:3, 3]
        import Metashape

        transform = Metashape.CoordinateSystem.transform
        cartesian, projected = self.cartesian, self.projected
        return np.array(
            [_xyz(transform(_vector(p), cartesian, projected)) for p in xyz],
            dtype=np.float64,
        ).reshape(-1, 3)

    def world_axes(self, xyz: Any) -> Rotation:
        """Rotations from cartesian axes to world axes at cartesian points."""
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        n = len(xyz)
        if self.cartesian is None or self.kind == "ecef":
            return Rotation.from_matrix(np.broadcast_to(np.eye(3), (n, 3, 3)))
        if self.kind == "enu":
            return Rotation.from_matrix(
                np.broadcast_to(self.cartesian_to_topocentric[:3, :3], (n, 3, 3))
            )
        return Rotation.from_matrix(
            [_matrix(self.projected.localframe(_vector(p)))[:3, :3] for p in xyz]
        )

    def reference_to_cartesian(
        self, location: Metashape.Vector, crs: Metashape.CoordinateSystem | None
    ) -> np.ndarray:
        """Reference coordinates in ``crs`` -> cartesian point (3,)."""
        if self.cartesian is None or crs is None:
            return _array(location)[:3]
        import Metashape

        return np.array(
            _xyz(Metashape.CoordinateSystem.transform(location, crs, self.cartesian))
        )

    def reference_axes(
        self, crs: Metashape.CoordinateSystem | None, point: np.ndarray
    ) -> Rotation:
        """Rotation from the local frame of ``crs`` at ``point`` to world axes."""
        if self.cartesian is None or crs is None:
            return Rotation.identity()
        local = Rotation.from_matrix(_matrix(crs.localframe(_vector(point)))[:3, :3])
        return self.world_axes(point)[0] * local.inv()


def _world_frame(chunk: Metashape.Chunk, kind: str) -> _WorldFrame:
    import Metashape

    matrix = chunk.transform.matrix
    to_cartesian = np.eye(4) if matrix is None else _matrix(matrix)
    projected = chunk.crs
    cartesian = None if projected is None else projected.geoccs
    if cartesian is None:
        if kind != "crs":
            raise ValueError(
                f"chunk {chunk.label!r} isn't georeferenced; only crs='crs' "
                "(its local coordinates) can be read"
            )
        return _WorldFrame(kind, UNDEFINED_CARTESIAN, to_cartesian, None, None, None)

    if kind == "ecef":
        return _WorldFrame(
            kind,
            as_spatial_ref_sys(_pyproj_crs(cartesian)),
            to_cartesian,
            projected,
            cartesian,
            None,
        )
    if kind == "crs":
        return _WorldFrame(
            kind,
            as_spatial_ref_sys(_pyproj_crs(projected)),
            to_cartesian,
            projected,
            cartesian,
            None,
        )

    # "enu": Metashape's local frame at the region centre. Its origin is the
    # point that maps to (0, 0, 0), on the ellipsoid below the given point.
    region_centre = to_cartesian @ np.append(_array(chunk.region.center)[:3], 1.0)
    to_topocentric = _matrix(cartesian.localframe(_vector(region_centre[:3])))
    rotation, translation = to_topocentric[:3, :3], to_topocentric[:3, 3]
    origin = -np.linalg.solve(rotation, translation)
    geographic = projected.geogcs
    lon, lat, h = _xyz(
        Metashape.CoordinateSystem.transform(_vector(origin), cartesian, geographic)
    )
    crs = _topocentric_crs(_pyproj_crs(geographic), lon, lat, h)
    return _WorldFrame(
        kind,
        as_spatial_ref_sys(crs),
        to_cartesian,
        projected,
        cartesian,
        to_topocentric,
    )


# --- table helpers ------------------------------------------------------------


def _blobs(values: Any) -> list[bytes]:
    """One little-endian float64 blob per row of a 2D array."""
    array = np.ascontiguousarray(values, dtype=FLOAT64_BLOB_DTYPE)
    if len(array) == 0:
        return []
    row = np.dtype((np.void, array.shape[1] * array.itemsize))
    return array.view(row).ravel().tolist()


def _optional_blobs(values: np.ndarray, present: np.ndarray) -> pd.Series:
    blobs: list[bytes | None] = [None] * len(values)
    for row, blob in zip(np.flatnonzero(present), _blobs(values[present]), strict=True):
        blobs[row] = blob
    return pd.Series(blobs, dtype=object)


def _covariance(sigmas: np.ndarray, local_to_world: Rotation) -> np.ndarray:
    """Row-major 3x3 covariance (9,) of local sigmas, in world axes."""
    matrix = local_to_world.as_matrix()
    return (matrix @ np.diag(np.square(sigmas)) @ matrix.T).ravel()


def _to_opencv_pixels(xy: Any) -> np.ndarray:
    return np.asarray(xy, dtype=np.float64) + _METASHAPE_TO_OPENCV_PIXEL


def _projections(
    table: Table, image_index: Any, point_index: Any, pixels: np.ndarray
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


# --- cameras and images -------------------------------------------------------


def _camera_parameters(sensor: Metashape.Sensor) -> list[float]:
    import Metashape

    if sensor.type != Metashape.Sensor.Type.Frame:
        raise NotImplementedError(
            f"sensor {sensor.label!r}: {sensor.type} sensors are not supported"
        )
    c = sensor.calibration
    # The API also has P3, P4 (undocumented in the manual, never estimated by
    # optimizeCameras); the METASHAPE model has no place for them.
    if c.p3 or c.p4:
        raise ValueError(
            f"sensor {sensor.label!r}: calibration has P3 = {c.p3}, P4 = {c.p4}; "
            "the METASHAPE camera model supports only f, cx, cy, K1-K4, P1, P2, "
            "B1, B2 (set P3 and P4 to zero)"
        )
    # Metashape measures cx, cy from the image centre, with (0, 0) at the
    # image corner; the package wants pixel coordinates of the OpenCV frame.
    cx = 0.5 * sensor.width + c.cx + _METASHAPE_TO_OPENCV_PIXEL
    cy = 0.5 * sensor.height + c.cy + _METASHAPE_TO_OPENCV_PIXEL
    # f, cx, cy, k1, k2, k3, k4, p1, p2, b1, b2
    return [c.f, cx, cy, c.k1, c.k2, c.k3, c.k4, c.p1, c.p2, c.b1, c.b2]


def _cameras(sensors: list[Metashape.Sensor]) -> pd.DataFrame:
    pixel_sizes = [
        s.pixel_width * 1e-3 if s.pixel_width else np.nan for s in sensors
    ]  # mm -> m
    return pd.DataFrame({
        "name": [s.label or str(s.key) for s in sensors],
        "model": pd.array([_METASHAPE_MODEL] * len(sensors), dtype="Int8"),
        "width": pd.array([s.width for s in sensors], dtype="UInt32"),
        "height": pd.array([s.height for s in sensors], dtype="UInt32"),
        "parameters": pd.Series(
            _blobs([_camera_parameters(s) for s in sensors]) if sensors else [],
            dtype=object,
        ),
        "sensor_pixel_size": pd.Series(pixel_sizes, dtype=np.float64),
    })


def _antenna(sensor: Metashape.Sensor) -> tuple[Rotation, np.ndarray]:
    """Rotation and offset of the GPS/INS body frame in the camera frame.

    Estimated values, falling back to the reference values, then to zero.
    Body -> cartesian rotation = camera -> cartesian rotation * this rotation.
    """
    import Metashape

    antenna = sensor.antenna
    location = _first_not_none(antenna.location, antenna.location_ref, None)
    rotation = _first_not_none(antenna.rotation, antenna.rotation_ref, None)
    location = np.zeros(3) if location is None else _array(location)[:3]
    rotation_matrix = (
        np.eye(3)
        if rotation is None
        else _matrix(Metashape.Utils.ypr2mat(rotation))[:3, :3]
    )
    terrestrial = getattr(sensor, "axes", None) == Metashape.Sensor.Axes.Terrestrial
    flip = _TERRESTRIAL_FLIP if terrestrial else _AERIAL_FLIP
    return Rotation.from_matrix(flip @ rotation_matrix), flip @ location


def _is_master(sensor: Metashape.Sensor) -> bool:
    master = sensor.master
    return master is None or master.key == sensor.key


def _images(
    chunk: Metashape.Chunk, frame: _WorldFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[Metashape.Camera]]:
    """cameras, images and the Metashape camera of each image row."""
    import Metashape

    regular = [c for c in chunk.cameras if c.type == Metashape.Camera.Type.Regular]
    aligned = [c for c in regular if c.transform is not None]
    if len(aligned) < len(regular):
        _warn(f"{len(regular) - len(aligned)} cameras without alignment are skipped")

    sensors: dict[int, Metashape.Sensor] = {}
    for camera in aligned:
        sensors.setdefault(camera.sensor.key, camera.sensor)
    sensor_rows = {key: row for row, key in enumerate(sensors)}
    cameras = _cameras(list(sensors.values()))

    n = len(aligned)
    if n == 0:
        return cameras, IMAGES.empty(), aligned
    poses = np.array([_matrix(c.transform) for c in aligned]).reshape(n, 4, 4)
    centres = frame.internal_to_cartesian(poses[:, :3, 3])
    camera_to_cartesian = Rotation.from_matrix(
        frame.internal_rotation @ poses[:, :3, :3]
    )
    position = frame.to_world(centres)
    rotation = (frame.world_axes(centres) * camera_to_cartesian).as_rotvec()

    position_prior, covariance, rotation_prior = _camera_priors(
        chunk, aligned, camera_to_cartesian, centres, frame
    )
    has_position = ~np.isnan(position_prior).any(axis=1)
    has_rotation = ~np.isnan(rotation_prior).any(axis=1)

    paths = [_image_path(c) or c.label for c in aligned]
    images = pd.DataFrame({
        "name": [Path(p).name for p in paths],
        "path": paths,
        "camera_index": pd.array(
            [sensor_rows[c.sensor.key] for c in aligned], dtype="UInt8"
        ),
        "position": pd.Series(_blobs(position), dtype=object),
        "position_prior": _optional_blobs(position_prior, has_position),
        "position_covariance": _optional_blobs(covariance, has_position),
        "rotation": pd.Series(_blobs(rotation), dtype=object),
        "rotation_prior": _optional_blobs(rotation_prior, has_rotation),
        "rotation_covariance": pd.Series([None] * n, dtype=object),
        "timestamp": _timestamps([_exif_time(c) for c in aligned]),
        "strip_index": pd.array([pd.NA] * n, dtype="UInt8"),
    })
    return cameras, images, aligned


def _camera_priors(
    chunk: Metashape.Chunk,
    aligned: list[Metashape.Camera],
    camera_to_cartesian: Rotation,
    centres: np.ndarray,
    frame: _WorldFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position priors, their covariances and rotation priors; NaN if absent.

    The reference is the antenna position and the body-frame rotation, as in
    Metashape's comparison of estimated and reference values:
    antenna = centre + R_camera * offset, R_body = R_camera * R_antenna.
    """
    import Metashape

    n = len(aligned)
    position_prior = np.full((n, 3), np.nan)
    covariance = np.full((n, 9), np.nan)
    rotation_prior = np.full((n, 3), np.nan)
    reference_crs = getattr(chunk, "camera_crs", None) or chunk.crs
    default_accuracy = chunk.camera_location_accuracy

    for row, camera in enumerate(aligned):
        sensor = camera.sensor
        reference = camera.reference
        if not _is_master(sensor):
            continue
        antenna_rotation, antenna_offset = _antenna(sensor)
        camera_rotation = camera_to_cartesian[row]

        point = centres[row]
        if reference.location is not None and _enabled(reference, "location"):
            antenna = frame.reference_to_cartesian(reference.location, reference_crs)
            centre = antenna - camera_rotation.apply(antenna_offset)
            position_prior[row] = frame.to_world(centre)[0]
            accuracy = _first_not_none(reference.location_accuracy, default_accuracy)
            covariance[row] = _covariance(
                _array(accuracy)[:3], frame.reference_axes(reference_crs, antenna)
            )
            point = antenna

        if reference.rotation is not None and _enabled(reference, "rotation"):
            body_to_local = Rotation.from_matrix(
                _matrix(
                    Metashape.Utils.euler2mat(reference.rotation, chunk.euler_angles)
                )[:3, :3]
            )
            # local -> world, then the body frame back to the camera frame.
            camera_to_world = (
                frame.reference_axes(reference_crs, point)
                * body_to_local
                * antenna_rotation.inv()
            )
            rotation_prior[row] = camera_to_world.as_rotvec()

    return position_prior, covariance, rotation_prior


def _enabled(reference: Any, kind: str) -> bool:
    """Location or rotation reference flag (older versions have one flag)."""
    return bool(getattr(reference, f"{kind}_enabled", reference.enabled))


def _first_not_none(*values: Any) -> Any:
    """First value that isn't None (the last one if all are)."""
    return next((v for v in values if v is not None), values[-1])


def _image_path(camera: Metashape.Camera) -> str | None:
    photo = camera.photo
    if photo is None or not photo.path:
        return None
    return Path(os.path.normpath(photo.path)).as_posix()


def _meta(meta: Any, key: str) -> str | None:
    try:
        value = meta[key]
    except (KeyError, IndexError):
        return None
    return value or None


def _exif_time(camera: Metashape.Camera) -> str | None:
    """ISO 8601 time of the EXIF DateTimeOriginal, with sub-seconds and offset."""
    if camera.photo is None:
        return None
    meta = camera.photo.meta
    value = _meta(meta, "Exif/DateTimeOriginal") or _meta(meta, "Exif/DateTime")
    if value is None or len(value) < 19:
        return None
    date, _, time = value.strip().partition(" ")
    iso = f"{date.replace(':', '-')}T{time}"
    subseconds = _meta(meta, "Exif/SubSecTimeOriginal")
    if subseconds and subseconds.strip().isdigit():
        iso += "." + subseconds.strip()
    offset = _meta(meta, "Exif/OffsetTimeOriginal")
    if offset:
        iso += offset.strip()
    return iso


def _timestamps(times: list[str | None]) -> pd.Series:
    """ISO 8601 times as naive UTC; times without a zone are taken as UTC."""
    parsed = pd.to_datetime(
        pd.Series(times, dtype=object), utc=True, format="ISO8601", errors="coerce"
    )
    return parsed.dt.tz_localize(None).astype("datetime64[us]")


# --- tie points ---------------------------------------------------------------


def _tie_points(
    chunk: Metashape.Chunk, aligned: list[Metashape.Camera], frame: _WorldFrame
) -> dict[str, pd.DataFrame]:
    tie_points = chunk.tie_points
    if tie_points is None:
        return {}
    points = [p for p in tie_points.points if p.valid]
    if not points:
        return {}
    coords = np.array(
        [(p.coord.x, p.coord.y, p.coord.z, p.coord.w) for p in points],
        dtype=np.float64,
    ).reshape(-1, 4)
    finite = coords[:, 3] != 0
    if not finite.all():
        _warn(f"{int((~finite).sum())} tie points at infinity are skipped")
    coords = coords[finite]
    track_ids = np.array([p.track_id for p in points], dtype=np.int64)[finite]
    xyz = frame.internal_to_cartesian(coords[:, :3] / coords[:, 3:])

    track_colors = [track.color for track in tie_points.tracks]
    point_of_track = np.full(len(track_colors), -1, dtype=np.int64)
    point_of_track[track_ids] = np.arange(len(track_ids))
    colors: list[bytes | None] = [None] * len(track_ids)
    if len(track_ids) and track_colors and len(track_colors[0]) >= 3:
        rgb = np.array([color[:3] for color in track_colors], dtype=np.float64)
        colors = _blobs(rgb[track_ids])

    points_df = pd.DataFrame({
        "position": pd.Series(_blobs(frame.to_world(xyz)), dtype=object),
        "color": pd.Series(colors, dtype=object),
    })

    image_index, point_index, pixels = [], [], []
    for row, camera in enumerate(aligned):
        try:
            projections = tie_points.projections[camera]
        except (KeyError, IndexError):
            continue
        if not projections:
            continue
        data = np.array(
            [(p.coord.x, p.coord.y, p.track_id) for p in projections],
            dtype=np.float64,
        ).reshape(-1, 3)
        tracks = data[:, 2].astype(np.int64)
        valid = (tracks >= 0) & (tracks < len(point_of_track))
        points_of_row = np.full(len(tracks), -1, dtype=np.int64)
        points_of_row[valid] = point_of_track[tracks[valid]]
        keep = points_of_row >= 0
        image_index.append(np.full(int(keep.sum()), row, dtype=np.int64))
        point_index.append(points_of_row[keep])
        pixels.append(data[keep, :2])

    projections_df = _projections(
        AUTO_TIE_PROJECTIONS,
        np.concatenate(image_index) if image_index else np.zeros(0, np.int64),
        np.concatenate(point_index) if point_index else np.zeros(0, np.int64),
        _to_opencv_pixels(np.concatenate(pixels) if pixels else np.zeros((0, 2))),
    )
    return {
        AUTO_TIE_POINTS.name: points_df,
        AUTO_TIE_PROJECTIONS.name: projections_df,
    }


# --- markers ------------------------------------------------------------------


def _marks(
    marker: Metashape.Marker, image_rows: dict[int, int]
) -> list[tuple[int, float, float]]:
    """(image row, x, y) of the pinned projections in images of the package."""
    marks = []
    for camera, projection in marker.projections.items():
        if not projection.pinned or camera.key not in image_rows:
            continue
        marks.append((image_rows[camera.key], projection.coord.x, projection.coord.y))
    return marks


def _marker_projections(
    table: Table, marks: list[list[tuple[int, float, float]]]
) -> pd.DataFrame:
    image_index, point_index, pixels = [], [], []
    for index, point_marks in enumerate(marks):
        for row, x, y in point_marks:
            image_index.append(row)
            point_index.append(index)
            pixels.append((x, y))
    return _projections(
        table,
        np.asarray(image_index, dtype=np.int64),
        np.asarray(point_index, dtype=np.int64),
        _to_opencv_pixels(np.asarray(pixels, dtype=np.float64).reshape(-1, 2)),
    )


def _markers(
    chunk: Metashape.Chunk, image_rows: dict[int, int], frame: _WorldFrame
) -> dict[str, pd.DataFrame]:
    import Metashape

    reference_crs = getattr(chunk, "marker_crs", None) or chunk.crs
    default_accuracy = chunk.marker_location_accuracy

    gcp_names, gcp_types, gcp_position, gcp_prior, gcp_covariance = [], [], [], [], []
    gcp_marks: list[list[tuple[int, float, float]]] = []
    mtp_position: list[np.ndarray] = []
    mtp_marks: list[list[tuple[int, float, float]]] = []
    skipped: list[str] = []
    unestimated: list[str] = []
    for marker in chunk.markers:
        if marker.type != Metashape.Marker.Type.Regular:
            continue
        reference = marker.reference
        position = marker.position
        estimated = (
            None
            if position is None
            else frame.internal_to_cartesian(_array(position)[:3])[0]
        )
        if reference.location is None:
            if estimated is None:
                skipped.append(marker.label)
                continue
            mtp_position.append(estimated)
            mtp_marks.append(_marks(marker, image_rows))
            continue

        prior = frame.reference_to_cartesian(reference.location, reference_crs)
        if estimated is None:
            unestimated.append(marker.label)
            estimated = np.full(3, np.nan)
        accuracy = _first_not_none(reference.accuracy, default_accuracy)
        gcp_names.append(marker.label)
        gcp_types.append(
            GcpType.XYZ_CONTROL if reference.enabled else GcpType.XYZ_CHECK
        )
        gcp_position.append(estimated)
        gcp_prior.append(prior)
        axes = frame.reference_axes(reference_crs, prior)
        gcp_covariance.append(_covariance(_array(accuracy)[:3], axes))
        gcp_marks.append(_marks(marker, image_rows))
    if skipped:
        _warn(f"markers {skipped} have neither reference nor estimated position")
    if unestimated:
        _warn(f"GCPs {unestimated} have no estimated position; it is left empty")

    tables: dict[str, pd.DataFrame] = {}
    if gcp_names:
        n = len(gcp_names)
        position = np.reshape(gcp_position, (n, 3))
        has_position = ~np.isnan(position).any(axis=1)
        world_position = np.full((n, 3), np.nan)
        world_position[has_position] = frame.to_world(position[has_position])
        tables[GCPS.name] = pd.DataFrame(
            {
                "name": gcp_names,
                "type": pd.array([int(t) for t in gcp_types], dtype="UInt8"),
                "position": _optional_blobs(world_position, has_position),
                "position_prior": pd.Series(
                    _blobs(frame.to_world(np.reshape(gcp_prior, (n, 3)))),
                    dtype=object,
                ),
                "position_covariance": pd.Series(
                    _blobs(np.reshape(gcp_covariance, (n, 9))), dtype=object
                ),
            },
            columns=[c.name for c in GCPS.columns],
        )
        tables[GCP_PROJECTIONS.name] = _marker_projections(GCP_PROJECTIONS, gcp_marks)
    if mtp_position:
        n = len(mtp_position)
        tables[MANUAL_TIE_POINTS.name] = pd.DataFrame({
            "position": pd.Series(
                _blobs(frame.to_world(np.reshape(mtp_position, (n, 3)))), dtype=object
            ),
            "color": pd.Series([None] * n, dtype=object),
        })
        tables[MANUAL_TIE_PROJECTIONS.name] = _marker_projections(
            MANUAL_TIE_PROJECTIONS, mtp_marks
        )
    return tables


# --- metadata -----------------------------------------------------------------


def _metadata(chunk: Metashape.Chunk, crs: str) -> pd.DataFrame:
    import Metashape

    values = {
        "metashape.chunk_label": chunk.label,
        "metashape.version": getattr(Metashape, "version", None),
        "metashape.output_crs": crs,
    }
    # str() first: comparing some Metashape objects with "" raises TypeError.
    values = {k: str(v) for k, v in values.items() if v is not None}
    values = {k: v for k, v in values.items() if v}
    return pd.DataFrame({
        "key": pd.Series(list(values), dtype="str"),
        "value": pd.Series(list(values.values()), dtype="str"),
    })


def _warn(message: str) -> None:
    warnings.warn(f"Metashape: {message}", UserWarning, stacklevel=3)
