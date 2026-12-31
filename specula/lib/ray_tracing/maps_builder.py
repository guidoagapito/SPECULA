"""From an OpticalSystem to the maps used by SPECULA (TracedMaps).

For each source and each pixel of the sensor pupil, find the ray that arrives there, and store:

- where it crosses the entrance pupil and each DM, in metres on the sky side;
- the optical path difference (OPD) of the design, with its tilt apart;
- the relative intensity, and the cosine of the incidence angle on the DMs.

The sensor is ideal: a perfect lens after the image of the system collimates the light, and
the sensor is where this lens forms the image of the entrance pupil.

FRAMES. In an OpticalSystem the light goes toward +z, so the sky is at -z. A star of
SPECULA in the direction (theta_x, theta_y) crosses the altitude h at x = theta * h + x_pupil: its
light goes toward -theta. The x, y axes of the optical design are taken as those of SPECULA.

FIRST ORDER. Near the axis, the position on any surface after the pupil is

    u = J (x_pupil + h theta)

with J a 2x2 matrix and h the altitude the surface is conjugated to. J contains the size of
the pupil image, and its rotation and inversion. These are removed from the maps, and
all the rest (distortion, anamorphosis, tilt of a DM) is left. J is always the one of the
NOMINAL system: if a surface is displaced, its effect is in the maps.

Lengths in metres and angles in radians, unless a unit is given.

Example (specula.init() must come before the import, as for all the data objects)::

    import numpy as np
    import specula
    specula.init(-1)
    from specula.lib.ray_tracing import read_zmx
    from specula.lib.ray_tracing.maps_builder import make_traced_maps

    system = read_zmx('my_system.zmx')
    maps = make_traced_maps(system,
                            sources={'on_axis': (0, 0, np.inf), 'lgs1': (45, 0, 90e3)},
                            dms={'DM0': 0.0, 'DM5': 5000.0},
                            pixel_pupil=160, pixel_pitch=0.05)
    maps.save('my_maps.fits')
"""
from dataclasses import dataclass
import warnings

import numpy as np

from specula.data_objects.traced_maps import TracedMaps
from specula.lib.ray_tracing import tracer as rt
from specula.lib.ray_tracing.optical_system import MM, OpticalSystem, check_ideal_lenses

ASEC2RAD = np.pi / 180 / 3600
PUPIL = 'pupil'                     # name of the entrance pupil in the maps

FOCAL_LENS = 1.0                    # focal length of the ideal lens, any value is good [m]
DX, DTHETA = 1e-3, 1e-6             # steps of the derivatives on the axis [pupil radius], [rad]
MAX_RADIUS = 1e4                    # reference sphere if the exit pupil is at infinity [m]
MARGIN = 1.05                       # the inversion uses rays a little outside the pupil
LANDING_TOLERANCE = 1e-3            # error of the position on the sensor [pixel]
# A DM further than this from the given altitude is probably the wrong surface
ALTITUDE_TOLERANCE = 500.0, 0.1     # [m], fraction of the altitude
OUTSIDE_WARNING = 0.5               # part of the pupil out of the grid of pixels [pixel]
FOCUS_WARNING_NM = 100.0            # defocus RMS on axis


def make_traced_maps(system: OpticalSystem, sources: dict, dms: dict, pixel_pupil: int,
                     pixel_pitch: float, magnification: dict = None,
                     verbose: bool = True) -> TracedMaps:
    """Trace the sources through an optical system and make the maps for SPECULA.

    Parameters
    ----------
    system : OpticalSystem
        Telescope and instrument, up to the image. It can have displaced surfaces, but not
        the image.
    sources : dict
        {name: (r [arcsec], phi [deg], distance [m])}, with the names and directions of the
        simulation. The distance is np.inf for a star; for an LGS it is its height at zenith
        multiplied by the airmass.
    dms : dict
        {name of the surface: height of its layer in SPECULA [m]}. A DM can be a mirror or a plane
        (a drawing without the reflection): the cosine of the incidence angle is used in both
        cases. The centre of the DM is the vertex of the surface.
    pixel_pupil : int
        Number of pixels of the pupil.
    pixel_pitch : float
        Size of a pixel [m].
    magnification : dict, optional
        {name of the DM: size on the entrance pupil / size on the DM}, for example the pitch of
        the actuators in SPECULA divided by the real one. Default: calculated from the
        size of the beam on the DM, without the stretch due to the tilt of the DM.
    verbose : bool
        Print a summary of the surfaces and of the sources.

    Returns
    -------
    maps : TracedMaps
        The entrance pupil has the name 'pupil', the DMs have the names of the system. The
        pixels outside the entrance pupil have intensity 0.
    """
    magnification = magnification or {}
    _check_input(system, sources, dms, magnification, pixel_pupil, pixel_pitch)

    tracer, nominal = _Tracer(system), _Tracer(system.nominal())
    frames = {name: _dm_frame(nominal, name, height, magnification.get(name), verbose)
              for name, height in dms.items()}
    sensor = _Sensor(nominal)
    _check_focus(nominal, sensor)

    n_sources, n_surfaces, n = len(sources), 1 + len(dms), pixel_pupil
    x_pixel, y_pixel, _ = rt.square_grid(n * pixel_pitch, n)
    coords = np.zeros((n_sources, n_surfaces, 2, n, n))
    weight = np.ones((n_sources, n_surfaces, n, n))
    opd_nm, intensity = np.zeros((n_sources, n, n)), np.zeros((n_sources, n, n))
    opd_tilt = np.zeros((n_sources, 2))
    cut = []                                    # sources with the pupil out of the grid

    for i, (source_name, (r, phi, distance)) in enumerate(sources.items()):
        theta = r * ASEC2RAD * np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])

        # 1. Points of the entrance pupil of the rays that land on the centres of the pixels
        x_pupil, y_pupil, traced, centre, outside = _find_rays(
            tracer, sensor, source_name, theta, distance, x_pixel, y_pixel, pixel_pitch)
        lit = traced & (np.hypot(x_pupil, y_pupil) <= tracer.radius)
        if not lit.any():
            raise ValueError(f'source {source_name}: no light on the pixels. The pupil has a diameter '
                             f'of {2 * tracer.radius:g} m and its centre is at ({centre[0]:.3g}, '
                             f'{centre[1]:.3g}) m, pixel_pitch is {pixel_pitch:g} m')
        if outside > OUTSIDE_WARNING:
            cut.append(f'{source_name} ({outside:.1f} pixels)')
        coords[i, 0] = x_pupil, y_pupil

        # 2. Where they cross the DMs
        rays, hits = tracer.trace(x_pupil[traced], y_pupil[traced], theta, distance)
        for k, (name, frame) in enumerate(frames.items(), start=1):
            # the pixels that are not traced have no light: position of a perfect system
            cone = 1 - dms[name] / distance     # 1 for a star
            coords[i, k] = theta[0] * dms[name] + cone * x_pupil, theta[1] * dms[name] + cone * y_pupil
            coords[i, k][:, traced] = frame.to_sky(hits[name].p[:, :2]).T
            weight[i, k][traced] = hits[name].cos_inc

        # 3. Light on a pixel = area of the entrance pupil that feeds it. relative_intensity is for
        # a map from the pupil to the sensor and gives 1/|J|. This map goes from the sensor to the
        # pupil, so the intensity is |J|
        intensity[i] = np.where(lit, 1 / rt.relative_intensity(x_pupil, y_pupil, pixel_pitch), 0)

        # 4. OPD of the design
        tracer.check_ideal_lenses(theta, distance)
        opd = np.zeros((n, n))
        opd[traced] = _design_opd(tracer, sensor, rays, theta, distance) * 1e9
        opd_nm[i], opd_tilt[i] = TracedMaps.remove_tilt(opd, lit, pixel_pitch)
        opd_nm[i][~lit] = 0
        if verbose:
            print(f'{source_name}: OPD {np.std(opd_nm[i][lit]):.1f} nm RMS without tilt, '
                  f'tilt ({opd_tilt[i, 0]:.3f}, {opd_tilt[i, 1]:.3f}) arcsec, pupil centre on the '
                  f'sensor ({centre[0] / pixel_pitch:.2f}, {centre[1] / pixel_pitch:.2f}) pixels')

    if cut:
        warnings.warn(f'{system.name}: a part of the pupil is out of the grid of {n} pixels, its light is '
                      f'lost: {", ".join(cut)}')
    return TracedMaps(pixel_pitch, list(sources), [s[:2] for s in sources.values()],
                      [s[2] for s in sources.values()], [PUPIL] + list(dms), [0.0] + list(dms.values()),
                      coords, opd_nm, opd_tilt, intensity, weight)


def _check_input(system, sources, dms, magnification, pixel_pupil, pixel_pitch):
    if pixel_pupil < 2:
        raise ValueError(f'pixel_pupil must be at least 2, got {pixel_pupil}')
    if not 0 < pixel_pitch < np.inf:
        raise ValueError(f'pixel_pitch must be positive, got {pixel_pitch}')
    system._image_name()                        # error if there is no image
    if system.rows[-1].moves:
        raise ValueError(f'{system.name}: the image is displaced, but the sensor follows the nominal '
                         'image. To put it out of focus change the thickness before it')
    if np.isfinite(system.object_distance):
        raise ValueError(f'{system.name}: the distance of the sources is given in `sources`, the '
                         'system must have no object_distance')
    if not sources:
        raise ValueError('at least one source is needed')
    for name, (_, _, distance) in sources.items():
        if not distance > 0:
            raise ValueError(f'source {name}: the distance must be positive, got {distance}')
        if dms and distance <= max(dms.values()):
            raise ValueError(f'source {name}: its distance {distance} m is below a DM')
    for name in dms:
        if system._row(name).kind not in ('mirror', 'plane'):
            raise ValueError(f'{name}: a DM must be a mirror or a plane')
        if name == PUPIL:
            raise ValueError(f'the name {PUPIL!r} is kept for the entrance pupil')
    unknown = set(magnification) - set(dms)
    if unknown:
        raise ValueError(f'magnification given for {sorted(unknown)}, which are not in `dms`')


# ---------------------------------------------------------------- rays

class _Tracer:
    """Rays from the sources of SPECULA through an OpticalSystem"""

    def __init__(self, system: OpticalSystem):
        self.name = system.name
        self.radius = system.pupil_diameter / 2 * MM
        self.dx = DX * self.radius              # step of the derivatives [m]
        self.surfaces = system.surfaces()
        self.last_optic, _ = system._last_optics(self.surfaces)

    def _start(self, x, y, theta, distance):
        back = 20 * self.radius                 # the rays start before all the surfaces
        # the light goes toward -theta, along +z
        if np.isinf(distance):
            direction = np.array([-np.tan(theta[0]), -np.tan(theta[1]), 1.0])
            return rt.ngs_rays(x, y, direction / np.linalg.norm(direction), back=back)
        source = [theta[0] * distance, theta[1] * distance, -distance]
        back = min(back, 0.9 * distance)        # not before the source
        return rt.point_source_rays(x, y, source, back=back)

    def check_ideal_lenses(self, theta, distance):
        x, y, _ = rt.square_grid(2 * self.radius, 32)
        inside = np.hypot(x, y) <= self.radius
        rays = self._start(x[inside], y[inside], theta, distance)
        check_ideal_lenses(self.name, rays, self.surfaces[:self.last_optic + 1])

    def trace(self, x, y, theta, distance=np.inf):
        """Trace the rays through the points (x, y) of the entrance pupil.

        Returns the rays after the last optic and {name of the surface: hit}. Error if a
        ray is lost.
        """
        x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
        rays, hits = rt.trace(self._start(x, y, theta, distance), self.surfaces[:self.last_optic + 1])
        _, more_hits = rt.trace(rays, self.surfaces[self.last_optic + 1:])
        hits = {hit.name: hit for hit in hits + more_hits}
        for hit in hits.values():
            if not hit.valid.all():
                raise ValueError(f'{self.name}: {np.sum(~hit.valid)} rays of {len(x)} do not reach '
                                 f'{hit.name!r}. The rays traced are also a few pixels outside '
                                 'the pupil')
        return rays, hits


def _first_order(position, dx):
    """J (2x2) and K (2x2) of a surface near the axis: u = J x_pupil + K theta.

    position(x, y, theta) returns the points on the surface, shape (n_rays, 2). dx: step on
    the pupil [m].
    """
    j, k = np.zeros((2, 2)), np.zeros((2, 2))
    for axis in range(2):
        step = np.eye(2)[axis]
        j[:, axis] = (position(*(dx * step), (0, 0)) - position(*(-dx * step), (0, 0)))[0] / (2 * dx)
        k[:, axis] = (position(0, 0, DTHETA * step) - position(0, 0, -DTHETA * step))[0] / (2 * DTHETA)
    return j, k


@dataclass
class _Frame:
    """From the local coordinates of a surface to the sky side.

    scale: size on the surface / size on the entrance pupil.
    rotation (2x2): from the axes of the sky to those of the surface, inversions included.
    """
    scale: float
    rotation: np.ndarray

    def to_sky(self, u):
        return u @ self.rotation / self.scale   # for each point: R^T u / scale


def _nominal_rotation(j):
    """Rotation (or reflection) nearest to J: J = U S V^T -> U V^T"""
    u, _, vt = np.linalg.svd(j)
    return u @ vt


def _dm_frame(nominal, name, height, magnification, verbose):
    def position(x, y, theta):
        return nominal.trace(x, y, theta)[1][name].p[:, :2]

    j, k = _first_order(position, nominal.dx)
    if abs(np.linalg.det(j)) < 1e-12:           # beam a million times smaller than the pupil
        raise ValueError(f'{name}: the surface is in a focus, it cannot be a DM')
    altitude = np.trace(np.linalg.solve(j, k)) / 2
    if abs(altitude - height) > ALTITUDE_TOLERANCE[0] + ALTITUDE_TOLERANCE[1] * abs(height):
        raise ValueError(f'{name}: the given height is {height:.0f} m, but the surface is conjugated '
                         f'to {altitude:.0f} m')

    # |det J| is the area of the beam on the DM. The tilt of the DM stretches it by 1 / cos
    cos_inc = nominal.trace(0, 0, (0, 0))[1][name].cos_inc[0]
    scale = np.sqrt(abs(np.linalg.det(j)) * cos_inc)
    if magnification is not None:
        if not 0.8 < magnification * scale < 1.25:
            raise ValueError(f'{name}: the given magnification is {magnification:g}, but the '
                             f'beam gives {1 / scale:g}')
        scale = 1 / magnification

    frame = _Frame(scale, _nominal_rotation(j))
    if verbose:
        r = frame.rotation
        mirrored = ' and mirrored' if np.linalg.det(r) < 0 else ''
        print(f'{name}: conjugated to {altitude:.1f} m (layer at {height:g} m), magnification '
              f'{1 / scale:.4f}, axes turned by {np.rad2deg(np.arctan2(r[1, 0], r[0, 0])):.3f} deg{mirrored}')
    return frame


class _Sensor:
    """Ideal sensor after the image of the nominal system, and positions of the ideal images.

    Its axis is the ray through the centre of the pupil of a star on the axis.
    """

    def __init__(self, nominal: _Tracer):
        self.nominal = nominal
        self.image = nominal.surfaces[-1]
        rays, hits = nominal.trace(0, 0, (0, 0))
        self.centre, self.axis = hits[self.image.name].P[0], rays.D[0]
        # x, y axes perpendicular to the axis, x near to that of the image
        x_axis = self.image.rot[:, 0] - (self.image.rot[:, 0] @ self.axis) * self.axis
        x_axis /= np.linalg.norm(x_axis)
        self.xy_axes = np.stack([x_axis, np.cross(self.axis, x_axis)], axis=1)      # (3, 2)

        # The position is linear in the distance from the lens, and so are J and K. The
        # sensor is conjugated to the pupil where K = K0 + distance * K1 = 0 (least squares)
        def at_distance(distance):
            def position(x, y, theta):
                return self._after_lens(nominal.trace(x, y, theta)[0], distance)
            return _first_order(position, nominal.dx)

        k0, k1 = at_distance(0.0)[1], at_distance(1.0)[1]
        k1 = k1 - k0
        self.distance = -np.sum(k0 * k1) / np.sum(k1 * k1)
        j = at_distance(self.distance)[0]
        self.frame = _Frame(np.sqrt(abs(np.linalg.det(j))), _nominal_rotation(j))
        self._focus_star = self._focus(np.inf)

    def reference_radius(self, centre):
        """Radius [m] of the reference sphere: from the exit pupil to the ideal image `centre`.

        Negative if the exit pupil is before the image, positive if it is after: there the
        light has crossed the focus and diverges, so the curvature of the wave is opposite.

        The sensor is conjugated to the pupil, so it sees the phase that the light has on the
        exit pupil. The radius matters if the rays do not arrive on the ideal image: at a
        distance e from it, a wrong radius changes the OPD by about e^2 / 2 * (1/R - 1/R_right).

        The ideal lens forms on the sensor the image of the exit pupil. From the equation of
        the lens, the exit pupil is at z = -f^2 / (distance - f) from the centre of the image.
        """
        inverse_z = -(self.distance - FOCAL_LENS) / FOCAL_LENS**2
        if abs(inverse_z) < 1 / MAX_RADIUS:     # telecentric system
            return -MAX_RADIUS                  # the two sides are the same
        radius = 1 / inverse_z - (centre - self.centre) @ self.axis
        return np.clip(radius, -MAX_RADIUS, MAX_RADIUS)

    def _on_plane(self, rays, z):
        """Positions and slopes of the rays on the plane at z [m] after the centre of the image"""
        along = rays.D @ self.axis
        slopes = rays.D @ self.xy_axes / along[:, None]
        from_centre = rays.P - self.centre
        to_plane = z - from_centre @ self.axis
        return from_centre @ self.xy_axes + slopes * to_plane[:, None], slopes

    def _after_lens(self, rays, distance):
        p, slopes = self._on_plane(rays, FOCAL_LENS)
        return p + distance * (slopes - p / FOCAL_LENS)

    def position(self, rays):
        """Where the rays land on the sensor, on the sky side [m]"""
        return self.frame.to_sky(self._after_lens(rays, self.distance))

    def _focus(self, distance):
        """Paraxial focus of a source on the axis [m], from the centre of the image"""
        dx = self.nominal.dx
        x, y = np.array([dx, -dx, 0, 0]), np.array([0, 0, dx, -dx])
        p, slopes = self._on_plane(self.nominal.trace(x, y, (0, 0), distance)[0], 0.0)
        # rays on the two sides of the axis: p + z * slopes = 0 (least squares)
        p, slopes = p[::2] - p[1::2], slopes[::2] - slopes[1::2]
        return -np.sum(p * slopes) / np.sum(slopes**2)

    def ideal_image(self, theta, distance):
        """Where a system without distortion forms the image of the source.

        On the image surface of the system, with a constant plate scale. For a source at a
        finite distance, the surface moves along the axis as the paraxial focus.
        """
        origin = self.image.vertex + (self._focus(distance) - self._focus_star) * self.axis
        normal = self.image.rot[:, 2]

        def chief_position(theta):              # local (x, y), on the plane tangent to the image
            rays, _ = self.nominal.trace(0, 0, theta)
            p, d = rays.P[0] - origin, rays.D[0]
            return (p - (p @ normal) / (d @ normal) * d) @ self.image.rot[:, :2]

        x, y = chief_position((0, 0))
        for axis in range(2):
            step = DTHETA * np.eye(2)[axis]
            plate_scale = (chief_position(step) - chief_position(-step)) / (2 * DTHETA)
            x, y = np.array([x, y]) + plate_scale * theta[axis]
        sag = self.image.sag(np.array([x]), np.array([y]))[0]
        return origin + self.image.rot @ np.array([x, y, sag])


# ---------------------------------------------------------------- maps of a source

def _find_rays(tracer, sensor, source_name, theta, distance, x_pixel, y_pixel, pixel_pitch):
    """Points of the entrance pupil of the rays that land on the centres of the pixels.

    Returns x, y, the mask of the pixels traced (those with light, and at least 2 pixels
    around them), the centre of the pupil on the sensor and how much the pupil goes out of the
    grid [pixel]. In the pixels that are not traced x, y are the positions of the pixels.
    """
    def pupil_to_sensor(x, y):
        return sensor.position(tracer.trace(x, y, theta, distance)[0]).T

    # Circle around the image of the pupil on the sensor. The centre is not zero for the
    # stars in the field
    x_centre, y_centre = pupil_to_sensor(0, 0)
    phi = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    x_edge, y_edge = pupil_to_sensor(tracer.radius * np.cos(phi), tracer.radius * np.sin(phi))
    radius = np.hypot(x_edge - x_centre, y_edge - y_centre).max() + 2 * pixel_pitch
    traced = np.hypot(x_pixel - x_centre, y_pixel - y_centre) <= radius

    fit_radius = MARGIN * (tracer.radius + 2 * pixel_pitch)
    x_fit, y_fit, _ = rt.square_grid(2 * fit_radius, 48)
    inside = np.hypot(x_fit, y_fit) <= fit_radius
    x, y = x_pixel.copy(), y_pixel.copy()
    x[traced], y[traced], errors = rt.invert_map(pupil_to_sensor, x_fit[inside], y_fit[inside],
                                                 x_pixel[traced], y_pixel[traced])
    worst = errors[-1].max() / pixel_pitch
    if not worst < LANDING_TOLERANCE:
        raise ValueError(f'source {source_name}: rays not found on the sensor, error {worst:.1e} pixels')
    outside = np.abs([x_edge, y_edge]).max() / pixel_pitch - len(x_pixel) / 2
    return x, y, traced, (x_centre[0], y_centre[0]), outside


def _design_opd(tracer, sensor, rays, theta, distance):
    """OPD [m] on the sphere centred on the ideal image. rays: after the last optic.

    OpticalSystem.opd() uses another radius: there the sphere is centred on the chief ray, and
    the radius matters much less.
    """
    chief, _ = tracer.trace(0, 0, theta, distance)
    centre = sensor.ideal_image(theta, distance)
    radius = sensor.reference_radius(centre)
    if abs(radius) < 1e-9:
        raise ValueError(f'{tracer.name}: the image is on the exit pupil')
    opd = rt.opd_reference_sphere(rays, chief, centre, abs(radius), after_center=radius > 0)
    if np.isnan(opd).any():
        raise ValueError(f'{tracer.name}: the rays pass too far from the ideal image')
    return opd


def _check_focus(nominal, sensor):
    """Warning if the image of the system is not in the focus of a star on the axis"""
    x, y, _ = rt.square_grid(2 * nominal.radius, 32)
    r = np.hypot(x, y) / nominal.radius
    x, y, r = x[r <= 1], y[r <= 1], r[r <= 1]
    opd = _design_opd(nominal, sensor, nominal.trace(x, y, (0, 0))[0], (0, 0), np.inf) * 1e9
    basis = np.stack([np.ones_like(r), x, y, r**2], axis=1)
    defocus = np.std(np.linalg.lstsq(basis, opd, rcond=None)[0][3] * r**2)
    if defocus > FOCUS_WARNING_NM:
        warnings.warn(f'{nominal.name}: a star on the axis is out of focus on the image surface, '
                      f'{defocus:.0f} nm RMS. This defocus is in the OPD of all the sources')
