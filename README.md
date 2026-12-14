# AtPackage

AtPackage is a format for transferring photogrammetric blocks of images between
different software, together with a Python package that reads and writes it.

> **Status:** early development. The file format and the API may still change.

## The format

An AtPackage file uses the `.at.gpkg` extension and is a valid
[OGC GeoPackage](https://www.geopackage.org/) (SQLite), so GIS software such as
QGIS can open it directly.

It holds these tables:

| Table | Content |
|---|---|
| `cameras` | Camera models and their parameters: each row stores the model key, name, parameter count and parameter description (see below) |
| `images` | Image paths, poses, priors and covariances, timestamps, strips |
| `auto_tie_points`, `auto_tie_projections` | Automatic tie points and their image measurements |
| `manual_tie_points`, `manual_tie_projections` | Manual tie points and their image measurements |
| `markers`, `marker_projections` | Control, check and image-only markers and their image measurements (at most one per marker and image) |
| `metadata` | Key-value block metadata: format version, block CRS and your own keys |
| `gis_images`, `gis_markers` | Point layers for display in GIS, derived from `images` and `markers` |

Conventions:

- **Pose:** `position` is the projection centre in world coordinates.
  `rotation` is a rotation vector (axis × angle in radians, angle ≤ π) from
  camera to world, as in Agisoft Metashape. The camera axes are x right,
  y down and z along the viewing direction.
- **Pixel coordinates** (principal points and image measurements) follow
  OpenCV: x right, y down, and (0, 0) at the centre of the top-left pixel.
- **CRS:** world coordinates use a single block CRS. It can be a compound
  CRS (horizontal + vertical, e.g. `EPSG:2180+9651`), a 3D CRS (geocentric
  ECEF, geographic 3D, or topocentric east-north-up at a given origin), or a
  2D CRS when the height reference is unknown. It is stored in
  `gpkg_spatial_ref_sys` as WKT2 (GeoPackage extension `gpkg_crs_wkt_1_1`),
  plus WKT1 where WKT1 can express it. The metadata key `atpackage.srs_id`
  points to it.
- **GIS layers** use WGS 84 for geocentric and topocentric blocks, the
  horizontal part for compound blocks, and the block CRS otherwise. For
  geocentric and topocentric blocks, `position_x/y/z` are longitude, latitude
  (degrees) and ellipsoidal height, and omega-phi-kappa refer to the local
  east-north-up frame at each image. Otherwise, they are the block's own
  coordinates and axes. Omega-phi-kappa are always in degrees.
- **Vectors and matrices** are stored as little-endian float64 blobs.
  Covariances are 3×3 matrices in row-major order.
- **Camera models:** `model` is a key of
  `atpackage.schema.enums.CameraDistortionModelType`: well-known models
  (COLMAP-style distortion models, plus the full Metashape frame model
  `METASHAPE`), `INVALID` (-1) and `CUSTOM` (-2). Every row also stores
  `model_name`, `parameter_count` and `parameter_description` (comma-separated
  parameter names), so the file describes itself. For a well-known model they
  must equal the enum's values; a `CUSTOM` model has its own name (not one of
  the predefined names) and a description listing `parameter_count`
  parameters. SQL `CHECK` constraints enforce this in the file too.
- **Markers:** `type` is a `MarkerType`: control markers (`XYZ_CONTROL`,
  `XY_CONTROL`, `Z_CONTROL`) constrain the adjustment with their reference
  coordinates; check markers (`XYZ_CHECK`, `XY_CHECK`, `Z_CHECK`) have
  reference coordinates but only measure its quality; `IMAGE_ONLY` markers
  have no reference coordinates and don't take part either: they are only
  measured in images. `position_prior` and `position_covariance` are NULL
  exactly for `IMAGE_ONLY` markers (enforced by SQL `CHECK` constraints too);
  change a marker to or from `IMAGE_ONLY` with `marker.set_reference(...)`.
  `position` is the adjusted position of control markers, and the position
  computed from the final orientation for the others.
- **Format version:** stored in the metadata key `atpackage.format_version`.
  A package reads only its own version; convert files written by an older
  atpackage (format 0.2 or later) with
  `uv run python tools/migrate_atpackage.py OLD.at.gpkg NEW.at.gpkg`.

## Installation

Requires Python 3.12 or newer. The package isn't on PyPI yet, so install it
from a clone of this repository:

```bash
uv pip install .            # or: pip install .
uv pip install ".[pandas]"  # with the optional DataFrame export
```

## Usage

A block keeps each table as columns of numpy arrays. Collections give whole
columns as arrays; items are light proxies of single rows:

```python
import numpy as np
from atpackage import AtPackage, CameraDistortionModel, CameraDistortionModelType

block = AtPackage.from_atpackage("block.at.gpkg")
block = AtPackage.from_opf("pix4d_project/project.opf")  # Pix4D OPF calibration
block.crs                          # pyproj.CRS, or None for an unreferenced block

# Collections: whole columns as read-only numpy arrays.
block.images.position              # (N, 3)
block.images.opk()                 # omega, phi, kappa in degrees, (N, 3)
block.auto_tie_points.track_length # number of images seeing each point
far = block.images[block.images.position[:, 2] > 120]  # mask, slice or positions

# Items: one row; relations without scanning the tables.
image = block.images["DJI_0349.JPG"]          # or block.images[0]
image.position, image.camera.model, image.rotation_matrix
image.auto_tie_projections.position           # (n, 2) pixels in this image
point = block.auto_tie_points[42]
point.projections.images.name                 # images measuring the point

# Changes are checked like new data, then written into the block.
far.position_prior = None
image.name = "renamed.jpg"
block.cameras[0].set_calibration(
    CameraDistortionModel.custom("MY_POLY", "f, cx, cy, a1, a2"),
    [3700.0, 2639.5, 1979.5, 1e-3, 0.0],
)
block.images.append(name="new.jpg", path="img/new.jpg", camera_index=0,
                    position=[0, 0, 100], rotation=[np.pi, 0, 0])
# Measure a GCP (or tie point) in an image: replaces the measurement of that
# point in that image, or adds one. The image: an Image, its row or its name.
block.markers["GCP_01"].set_projection(image, (1523.4, 980.2))
# Removing images or points also removes their projections.
block.remove(block.auto_tie_points[block.auto_tie_points.track_length < 3])

block.metadata["operator"] = "survey team"
block.to_atpackage("block.at.gpkg", overwrite=True)
# Only some tables (the tables they refer to are added, the rest stay empty):
block.to_atpackage("poses.at.gpkg", tables={"cameras", "images", "markers"})

block.images.to_dataframe()        # needs pandas; vectors as position_x/y/z
```

A new block is built from tables given as column name -> values; tables you
don't pass start empty, nullable columns you don't pass are NULL:

```python
block = AtPackage(
    cameras={"name": ["cam"], "model": [CameraDistortionModelType.PINHOLE.value.key],
             "width": [6000], "height": [4000],
             "parameters": [[4000.0, 4000.0, 2999.5, 1999.5]]},
    images={"name": ["a.jpg"], "path": ["img/a.jpg"], "camera_index": [0],
            "position": [[637000.0, 486000.0, 300.0]], "rotation": [[np.pi, 0, 0]]},
    crs="EPSG:2180+9651",  # or any pyproj CRS input, e.g. a WKT2 string
    metadata={"project": "Example block"},
)
```

Every value is checked against the schema (`atpackage.schema.tables`),
references between tables included; a failed check raises
`atpackage.ValidationError` and leaves the block unchanged. Items and
selections taken before a removal from their table raise
`atpackage.StaleReferenceError`. Loops over many items run at Python speed:
use the column arrays of collections for bulk work.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
```
