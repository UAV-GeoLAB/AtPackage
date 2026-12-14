from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum


class MarkerType(IntEnum):
    """Role of a marker in the adjustment.

    Control markers constrain it with their reference coordinates; check
    markers have reference coordinates but don't constrain it (they measure
    its quality); IMAGE_ONLY markers have no reference coordinates and don't
    constrain it either: they are only measured in images, and their
    position is computed from the final orientation.
    """

    XYZ_CONTROL = 0
    XY_CONTROL = 1
    Z_CONTROL = 2
    XYZ_CHECK = 3
    XY_CHECK = 4
    Z_CHECK = 5
    IMAGE_ONLY = 6

MarkerTypeNames = {x.name for x in MarkerType}
MarkerTypeValues = {x.value for x in MarkerType}

# Keys of the two camera models that aren't well-known models.
CUSTOM_MODEL_KEY = -2
INVALID_MODEL_KEY = -1


def split_parameter_description(description: str) -> tuple[str, ...]:
    """Parameter names of a comma-separated description, e.g. ``"f, cx, cy"``."""
    return tuple(name.strip() for name in description.split(","))


@dataclass(frozen=True)
class CameraDistortionModel:
    """A camera (distortion) model: its key, name and parameters.

    The well-known models are the members of :class:`CameraDistortionModelType`.
    Any other model is stored as a custom model (key ``CUSTOM_MODEL_KEY``) with
    its own name and parameter description, see :meth:`custom`.
    """

    key: int
    name: str
    number_of_parameters: int | None
    parameter_description: str | None

    @classmethod
    def custom(cls, name: str, parameter_description: str) -> CameraDistortionModel:
        """A custom model; the description lists its parameters, comma-separated.

        E.g. ``CameraDistortionModel.custom("MY_POLY", "f, cx, cy, a1, a2")``.
        The name must not be the name of a well-known model, ``CUSTOM`` or
        ``INVALID``.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("a custom camera model needs a non-empty name")
        if name in RESERVED_MODEL_NAMES:
            raise ValueError(
                f"{name!r} is the name of a predefined camera model; use "
                "CameraDistortionModelType for it or choose another name"
            )
        if not isinstance(parameter_description, str):
            raise TypeError("parameter_description must be a string")
        names = split_parameter_description(parameter_description)
        if not all(names):
            raise ValueError(
                f"parameter description {parameter_description!r} must be "
                "comma-separated, non-empty parameter names"
            )
        return cls(CUSTOM_MODEL_KEY, name, len(names), parameter_description)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Names of the parameters, in order; empty if the model has none."""
        if self.parameter_description is None:
            return ()
        return split_parameter_description(self.parameter_description)

    @property
    def is_custom(self) -> bool:
        return self.key == CUSTOM_MODEL_KEY

    @property
    def is_well_known(self) -> bool:
        return self.key >= 0


class CameraDistortionModelType(Enum):
    """Well-known camera models, plus the CUSTOM and INVALID placeholders.

    The cameras table stores the key, name, parameter count and parameter
    description of every camera's model; for these models they must equal
    the values here.
    """

    CUSTOM=CameraDistortionModel(CUSTOM_MODEL_KEY, "CUSTOM", None, None)
    INVALID=CameraDistortionModel(INVALID_MODEL_KEY, "INVALID", None, None)
    SIMPLE_PINHOLE = CameraDistortionModel(0, "SIMPLE_PINHOLE", 3, "f, cx, cy")
    PINHOLE = CameraDistortionModel(1, "PINHOLE", 4, "fx, fy, cx, cy")
    SIMPLE_RADIAL = CameraDistortionModel(2, "SIMPLE_RADIAL", 4, "f, cx, cy, k")
    RADIAL = CameraDistortionModel(3, "RADIAL", 5, "f, cx, cy, k1, k2")
    OPENCV = CameraDistortionModel(
        4, "OPENCV", 8, "fx, fy, cx, cy, k1, k2, p1, p2"
    )
    OPENCV_FISHEYE = CameraDistortionModel(
        5, "OPENCV_FISHEYE", 8, "fx, fy, cx, cy, k1, k2, k3, k4"
    )
    FULL_OPENCV = CameraDistortionModel(
        6, "FULL_OPENCV", 12, "fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6"
    )
    FOV = CameraDistortionModel(7, "FOV", 5, "fx, fy, cx, cy, omega")
    SIMPLE_RADIAL_FISHEYE = CameraDistortionModel(
        8, "SIMPLE_RADIAL_FISHEYE", 4, "f, cx, cy, k"
    )
    RADIAL_FISHEYE = CameraDistortionModel(
        9, "RADIAL_FISHEYE", 5, "f, cx, cy, k1, k2"
    )
    THIN_PRISM_FISHEYE = CameraDistortionModel(
        10,
        "THIN_PRISM_FISHEYE",
        12,
        "fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1",
    )
    RAD_TAN_THIN_PRISM_FISHEYE = CameraDistortionModel(
        11,
        "RAD_TAN_THIN_PRISM_FISHEYE",
        16,
        "fx, fy, cx, cy, k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3",
    )
    SIMPLE_DIVISION = CameraDistortionModel(
        12, "SIMPLE_DIVISION", 4, "f, cx, cy, k"
    )
    DIVISION = CameraDistortionModel(13, "DIVISION", 5, "fx, fy, cx, cy, k")
    SIMPLE_FISHEYE = CameraDistortionModel(14, "SIMPLE_FISHEYE", 3, "f, cx, cy")
    FISHEYE = CameraDistortionModel(15, "FISHEYE", 4, "fx, fy, cx, cy")
    EUCM = CameraDistortionModel(16, "EUCM", 6, "fx, fy, cx, cy, alpha, beta")
    EQUIRECTANGULAR = CameraDistortionModel(17, "EQUIRECTANGULAR", 2, "w,h")
    SKEWED_PINHOLE = CameraDistortionModel(
        18, "SKEWED_PINHOLE", 5, "fx, fy, cx, cy, s"
    )
    # Agisoft Metashape frame camera, as documented in the Metashape manual,
    # with Metashape's own parameter meanings (P1, P2 are NOT OpenCV's p1, p2:
    # OpenCV p1 = P2, p2 = P1). For camera coordinates X, Y, Z:
    #   x = X / Z, y = Y / Z, r2 = x^2 + y^2
    #   radial = 1 + k1 r2 + k2 r2^2 + k3 r2^3 + k4 r2^4
    #   x' = x radial + p1 (r2 + 2 x^2) + 2 p2 x y
    #   y' = y radial + p2 (r2 + 2 y^2) + 2 p1 x y
    #   u = cx + x' (f + b1) + y' b2
    #   v = cy + y' f
    # cx, cy are package pixel coordinates (OpenCV: (0, 0) at the centre of
    # the top-left pixel), i.e. Metashape's w / 2 + cx - 0.5, h / 2 + cy - 0.5.
    METASHAPE = CameraDistortionModel(
        19,
        "METASHAPE",
        11,
        "f, cx, cy, k1, k2, k3, k4, p1, p2, b1, b2",
    )

CameraDistortionModelTypeKeys = {x.value.key for x in CameraDistortionModelType}
CameraDistortionModelTypeValues = {x.value for x in CameraDistortionModelType}

# Models by key: the well-known ones (key >= 0) and INVALID; CUSTOM has none.
PREDEFINED_MODELS: dict[int, CameraDistortionModel] = {
    m.value.key: m.value
    for m in CameraDistortionModelType
    if m.value.key != CUSTOM_MODEL_KEY
}
WELL_KNOWN_MODELS: dict[int, CameraDistortionModel] = {
    key: model for key, model in PREDEFINED_MODELS.items() if key >= 0
}
# Names a custom model can't take.
RESERVED_MODEL_NAMES = frozenset(m.value.name for m in CameraDistortionModelType)


def camera_model(model: CameraDistortionModelType | CameraDistortionModel | int
                 ) -> CameraDistortionModel:
    """The model of an enum member, a model, or the key of a predefined model."""
    if isinstance(model, CameraDistortionModelType):
        model = model.value
    if isinstance(model, CameraDistortionModel):
        if model.key == CUSTOM_MODEL_KEY:
            # Re-checks name and description of hand-made custom models.
            return CameraDistortionModel.custom(
                model.name, model.parameter_description  # type: ignore[arg-type]
            )
        if PREDEFINED_MODELS.get(model.key) != model:
            raise ValueError(f"{model} doesn't match the predefined model")
        return model
    key = int(model)
    if key == CUSTOM_MODEL_KEY:
        raise ValueError(
            "a custom camera model needs a name and a parameter description: "
            "use CameraDistortionModel.custom(name, description)"
        )
    if key not in PREDEFINED_MODELS:
        raise ValueError(f"unknown camera model key {key}")
    return PREDEFINED_MODELS[key]
