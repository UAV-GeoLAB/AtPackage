import Metashape

TERRESTIAL_FLIP = Metashape.Matrix([
    [1,  0,  0,  0],
    [0,  0, -1,  0],
    [0,  1,  0,  0],
    [0,  0,  0,  1]
])

AERIAL_FLIP = Metashape.Matrix([
    [1,  0,  0,  0],
    [0, -1,  0,  0],
    [0,  0, -1,  0],
    [0,  0,  0,  1]
])


def get_cartesian_crs(crs: Metashape.CoordinateSystem) -> Metashape.CoordinateSystem:
    cartesian_crs = crs.geoccs
    if cartesian_crs is None:
        cartesian_crs = Metashape.CoordinateSystem('LOCAL')
    return cartesian_crs

def get_antenna_transform(self, sensor: Metashape.Sensor):
    location = sensor.antenna.location
    if location is None:
        location = sensor.antenna.location_ref
    if location is None:
        location = Metashape.Vector([0.0, 0.0, 0.0])

    rotation = sensor.antenna.rotation
    if rotation is None:
        rotation = sensor.antenna.rotation_ref
    if rotation is None:
        rotation = Metashape.Vector([0.0, 0.0, 0.0])

    transform = Metashape.Matrix.Translation(location) * Metashape.Matrix.Rotation(Metashape.Utils.ypr2mat(rotation))

    if sensor.Axes == Metashape.Sensor.Axes.Aerial:
        return AERIAL_FLIP * transform

    return TERRESTIAL_FLIP * transform


chunk: Metashape.Chunk = None
camera: Metashape.Camera = None

projected_crs = chunk.crs
chunk_to_cartesian = chunk.transform.matrix
if chunk.camera_crs:
    chunk_to_cartesian = Metashape.CoordinateSystem.datumTransform(projected_crs, chunk.camera_crs) * chunk_to_cartesian
    projected_crs = chunk.camera_crs

cartesian_crs = get_cartesian_crs(projected_crs)
antenna_transform = get_antenna_transform(camera.sensor)
camera_transform = chunk_to_cartesian * camera.transform

# ECEF
location_geocentric = camera_transform.translation() + camera_transform.rotation() * antenna_transform.translation()
rotation_geocentric = camera_transform.rotation() * antenna_transform.rotation()

# ENU
topocentric_origin = chunk_to_cartesian.mulp(chunk.region.center)
geocentric_to_topocentric = cartesian_crs.localframe(topocentric_origin)
location_topocentric = geocentric_to_topocentric.mulp(location_geocentric)
rotation_topocentric = geocentric_to_topocentric.rotation() * rotation_geocentric

# PROJECTED
localframe = projected_crs.localframe(location_geocentric)
location_projected = Metashape.CoordinateSystem.transform(location_geocentric, cartesian_crs, projected_crs)
rotation_projected = localframe.rotation() * rotation_geocentric
