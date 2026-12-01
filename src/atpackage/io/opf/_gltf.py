"""Reading OPF-glTF point clouds: positions, colors and tie point matches.

OPF stores point clouds as glTF 2.0 JSON (``.gltf``) with external,
little-endian binary buffers. The sparse point cloud of a calibration carries
the ``OPF_mesh_primitive_matches`` extension, which links every point to its
image observations. See
https://pix4d.github.io/opf-spec/specification/point_cloud.html.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_COMPONENT_TYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_COMPONENT_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

# OPF data is z-up; glTF scenes are y-up. OPF writers put this rotation
# (z-up -> y-up, column-major) in the node matrix so that glTF viewers show the
# cloud upright. It is not part of the transformation to the processing CRS.
OPF_AXIS_ROTATION = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

_MATCHES = "OPF_mesh_primitive_matches"
_OFFSET_BITS = 40  # pointIndexRanges: 40-bit match offset + 24-bit match count


@dataclass(frozen=True)
class SparseCloud:
    """Tie points of an OPF-glTF point cloud and their image observations.

    ``positions`` (N, 3) are in the processing CRS. ``colors`` (N, 3) are 0-255
    RGB, or ``None`` without ``COLOR_0``. Observation ``k`` is the measurement
    of point ``observation_points[k]`` in camera ``observation_cameras[k]``
    (an OPF camera id) at ``pixel_coordinates[k]``; the observations are
    ``None`` when the cloud has no matches or no image points.
    """

    positions: np.ndarray
    colors: np.ndarray | None
    observation_points: np.ndarray | None
    observation_cameras: np.ndarray | None
    pixel_coordinates: np.ndarray | None


class _GltfReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.gltf: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        self._buffers: dict[int, bytes] = {}

    def _buffer(self, index: int) -> bytes:
        if index not in self._buffers:
            uri = self.gltf["buffers"][index].get("uri")
            if uri is None or uri.startswith("data:"):
                raise ValueError(
                    f"{self.path}: buffer {index} is not an external file "
                    "(OPF requires external .bin buffers; GLB is not supported)"
                )
            self._buffers[index] = (self.path.parent / uri).read_bytes()
        return self._buffers[index]

    def accessor(self, index: int) -> np.ndarray:
        """Accessor values, shape (count,) for SCALAR or (count, n) for VECn."""
        accessor = self.gltf["accessors"][index]
        if "sparse" in accessor or "bufferView" not in accessor:
            raise ValueError(f"{self.path}: accessor {index} is sparse or empty")
        view = self.gltf["bufferViews"][accessor["bufferView"]]
        if view.get("byteStride"):
            raise ValueError(f"{self.path}: interleaved buffer views are not supported")
        dtype = np.dtype(_COMPONENT_TYPES[accessor["componentType"]]).newbyteorder("<")
        n = _COMPONENT_COUNTS[accessor["type"]]
        count = accessor["count"]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        data = self._buffer(view["buffer"])
        values = np.frombuffer(data, dtype=dtype, count=count * n, offset=start)
        return values.reshape(count, n) if n > 1 else values

    def mesh_nodes(self) -> list[tuple[np.ndarray, dict[str, Any]]]:
        """(world matrix, mesh) of every node with a mesh in the default scene."""
        nodes = self.gltf.get("nodes", [])
        scenes = self.gltf.get("scenes")
        if scenes:
            roots = scenes[self.gltf.get("scene", 0)]["nodes"]
        else:
            roots = range(len(nodes))
        found: list[tuple[np.ndarray, dict[str, Any]]] = []

        def visit(index: int, parent: np.ndarray) -> None:
            node = nodes[index]
            if "translation" in node or "rotation" in node or "scale" in node:
                raise ValueError(f"{self.path}: node TRS transforms are not supported")
            local = np.array(node.get("matrix", np.eye(4).ravel()), dtype=np.float64)
            world = parent @ local.reshape(4, 4).T  # glTF matrices are column-major
            if "mesh" in node:
                found.append((world, self.gltf["meshes"][node["mesh"]]))
            for child in node.get("children", []):
                visit(child, world)

        for root in roots:
            visit(root, np.eye(4))
        return found


def _decode_point_index_ranges(ranges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(offset, count) per point from pairs of uint32 forming one LE uint64."""
    packed = ranges[:, 0].astype(np.uint64) | (
        ranges[:, 1].astype(np.uint64) << np.uint64(32)
    )
    offset = packed & np.uint64((1 << _OFFSET_BITS) - 1)
    count = packed >> np.uint64(_OFFSET_BITS)
    return offset.astype(np.int64), count.astype(np.int64)


def _camera_uids(values: list[Any]) -> np.ndarray:
    # Drafts up to 1.0-draft7 wrote camera UIDs as hex strings.
    uids = [int(v, 16) if isinstance(v, str) else int(v) for v in values]
    return np.array(uids, dtype=np.uint64)


def read_sparse_cloud(path: Path) -> SparseCloud:
    """Read all point primitives of an OPF-glTF point cloud into one cloud."""
    reader = _GltfReader(path)
    positions, colors = [], []
    obs_points, obs_cameras, obs_pixels = [], [], []
    has_colors = has_observations = True
    n_points = 0
    to_processing = np.linalg.inv(OPF_AXIS_ROTATION)

    for world, mesh in reader.mesh_nodes():
        transform = to_processing @ world
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) != 0:
                raise ValueError(
                    f"{path}: only point primitives (mode 0) are supported"
                )
            attributes = primitive["attributes"]
            local = reader.accessor(attributes["POSITION"]).astype(np.float64)
            positions.append(local @ transform[:3, :3].T + transform[:3, 3])

            if "COLOR_0" in attributes:
                colors.append(_colors_0_255(reader, attributes["COLOR_0"]))
            else:
                has_colors = False

            matches = primitive.get("extensions", {}).get(_MATCHES)
            if matches is None or "imagePoints" not in matches:
                has_observations = False
            else:
                points, cameras, pixels = _observations(reader, matches, len(local))
                obs_points.append(points + n_points)
                obs_cameras.append(cameras)
                obs_pixels.append(pixels)
            n_points += len(local)

    if not positions:
        raise ValueError(f"{path}: no point primitives")
    return SparseCloud(
        positions=np.concatenate(positions),
        colors=np.concatenate(colors) if has_colors else None,
        observation_points=np.concatenate(obs_points) if has_observations else None,
        observation_cameras=np.concatenate(obs_cameras) if has_observations else None,
        pixel_coordinates=np.concatenate(obs_pixels) if has_observations else None,
    )


def _colors_0_255(reader: _GltfReader, index: int) -> np.ndarray:
    accessor = reader.gltf["accessors"][index]
    rgb = reader.accessor(index)[:, :3].astype(np.float64)
    if accessor["componentType"] == 5126:  # float colors are already 0-1
        return rgb * 255.0
    max_value = np.iinfo(_COMPONENT_TYPES[accessor["componentType"]]).max
    return rgb * (255.0 / max_value)


def _observations(
    reader: _GltfReader, matches: dict[str, Any], n_points: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observations of one primitive, ordered by point (local point indices)."""
    offset, count = _decode_point_index_ranges(
        reader.accessor(matches["pointIndexRanges"])
    )
    if len(offset) != n_points:
        raise ValueError(
            f"{reader.path}: {len(offset)} pointIndexRanges for {n_points} points"
        )
    camera_slots = reader.accessor(matches["cameraIds"])
    pixels = reader.accessor(matches["imagePoints"]["pixelCoordinates"])
    total = int(count.sum())
    # Offsets need not be sorted (points are stored in partition order), so each
    # point's observations are found from its own offset.
    first_of_point = np.cumsum(count) - count
    index = np.repeat(offset - first_of_point, count) + np.arange(total)
    if total and (index.max() >= len(camera_slots) or index.min() < 0):
        raise ValueError(f"{reader.path}: pointIndexRanges point outside the matches")
    points = np.repeat(np.arange(n_points), count)
    cameras = _camera_uids(matches["cameraUids"])[camera_slots[index]]
    return points, cameras, pixels[index].astype(np.float64)
