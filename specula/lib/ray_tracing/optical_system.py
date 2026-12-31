"""Optical system described as in Zemax: a list of surfaces, one after the other.

UNITS: millimetres and degrees everywhere in this file, as in Zemax. tracer.py, which
does the calculations, uses metres and radians.

Conventions, the same as Zemax:

- the light enters along +z; each thickness moves along the local z axis to the next
  surface, and it is negative after a mirror;
- field = (x, y) angles of the light in degrees: with a positive y angle the rays go
  toward +y. This is the OPPOSITE of the direction of the star in SPECULA;
- a coordinate break moves all the surfaces that follow it.

The entrance pupil is a disc in the plane z = 0, centred on the origin: the plane tangent to
the first surface (if the system does not start with a coordinate break). The stop
cannot be another surface. Surfaces have no edge: no ray is stopped by an aperture.

Example, a Cassegrain telescope::

    from specula.lib.ray_tracing import OpticalSystem

    s = OpticalSystem('Cassegrain', pupil_diameter=1000)
    s.mirror('M1', radius=-6000, conic=-1, thickness=-2250)
    s.mirror('M2', radius=-2000, conic=-2.777778, thickness=3000)
    s.image('focus')
    s.table()
    s.plot_spot(field=(0, 0.1))
    s.displaced('M2', dy=0.5).plot_spot(field=(0, 0.1))     # M2 out of place by 0.5 mm
"""
import copy
import warnings
from dataclasses import dataclass, field as dataclass_field

import numpy as np

from specula.lib.ray_tracing import tracer as rt

MM = 1e-3

# Sellmeier coefficients (B, C [um^2]) and wavelength range [um].
# N-BK7: Schott catalogue. F_SILICA (fused silica): Malitson 1965.
GLASSES = {
    'N-BK7': ((1.03961212, 0.231792344, 1.01046945),
              (0.00600069867, 0.0200179144, 103.560653), (0.31, 2.5)),
    'F_SILICA': ((0.6961663, 0.4079426, 0.8974794),
                 (0.0684043**2, 0.1162414**2, 9.896161**2), (0.21, 3.71)),
}


FALSE_OPD_WARNING_NM = 10.0     # see check_ideal_lenses


def check_glass(name: str):
    if name not in GLASSES:
        raise ValueError(f'unknown glass {name!r}: known glasses are {", ".join(GLASSES)}. '
                         'The refractive index can be given as a number')


def glass_index(name: str, wavelength: float) -> float:
    """Refractive index of a glass at `wavelength` [um]: n^2 = 1 + sum_i B_i w^2 / (w^2 - C_i)"""
    check_glass(name)
    b, c, (w_min, w_max) = GLASSES[name]
    if not w_min <= wavelength <= w_max:
        raise ValueError(f'{name}: wavelength {wavelength} um is outside {w_min}-{w_max} um')
    w2 = wavelength**2
    return np.sqrt(1 + sum(b_i * w2 / (w2 - c_i) for b_i, c_i in zip(b, c)))


@dataclass
class Row:
    """One line of the listing. Lengths in mm, angles in degrees.

    kind: 'mirror', 'lens', 'ideal' (ideal lens), 'plane', 'image' or 'break'.
    parameters: arguments of rt.CoordBreak for a break, focal length of an ideal lens,
    terms added to the conic for a mirror or a lens.
    moves: displacements (dx, dy, dz, tilt_x, tilt_y, tilt_z) of this surface only.
    """
    name: str
    kind: str
    thickness: float = 0.0
    radius: float = np.inf
    conic: float = 0.0
    glass: object = None
    parameters: dict = dataclass_field(default_factory=dict)
    moves: list = dataclass_field(default_factory=list)


class OpticalSystem:
    """A sequence of surfaces, with the tools to look at it.

    Parameters
    ----------
    name : str
        Name of the system, used in the titles.
    pupil_diameter : float
        Diameter of the entrance pupil [mm].
    wavelength : float, optional
        Wavelength [um]. Needed only if there are glasses given by name.
    object_distance : float, optional
        Distance [mm] of the source from the entrance pupil, along z. Default: a star. The
        field is always the angle of the ray through the centre of the pupil.
    """

    def __init__(self, name: str, pupil_diameter: float, wavelength: float = None,
                 object_distance: float = np.inf):
        if not pupil_diameter > 0:
            raise ValueError(f'pupil_diameter must be positive, got {pupil_diameter}')
        if not object_distance > 0:
            raise ValueError(f'object_distance must be positive, got {object_distance}')
        self.name = name
        self.object_distance = object_distance
        self.pupil_diameter = pupil_diameter
        self.wavelength = wavelength
        self.rows = []

    # ------------------------------------------------------------ description

    def mirror(self, name: str, radius: float = np.inf, conic: float = 0.0, thickness: float = 0.0,
               asphere=None, zernike: dict = None, xy: dict = None, norm_radius: float = None):
        """Add a mirror.

        Parameters
        ----------
        name : str
            Name of the surface, unique in the system.
        radius : float
            Radius of curvature [mm]: positive if the centre of curvature is toward +z.
            Default: flat.
        conic : float
            Conic constant (0: sphere, -1: paraboloid).
        thickness : float
            Distance to the next surface [mm], along the local z.
        asphere : list, optional
            Coefficients of r^2, r^4, r^6, ... with r in mm and the sag in mm.
        zernike : dict, optional
            {Noll index: coefficient [mm]}, normalised to unit RMS on the disc of `norm_radius`.
        xy : dict, optional
            {(i, j): coefficient [mm]} of (x / norm_radius)^i (y / norm_radius)^j.
        norm_radius : float, optional
            Normalisation radius [mm], needed by `zernike` and `xy`.
        """
        self._add_optic(Row(name, 'mirror', thickness, radius, conic),
                        asphere, zernike, xy, norm_radius)

    def lens(self, name: str, radius: float = np.inf, thickness: float = 0.0, glass=None,
             conic: float = 0.0, asphere=None, zernike: dict = None, xy: dict = None,
             norm_radius: float = None):
        """Add ONE face of a lens: a lens is made by two calls.

        `glass` is the material after this face: a name (see GLASSES), a refractive index, or
        None for air. The other parameters are the same as mirror().
        """
        if isinstance(glass, str):
            check_glass(glass)
        elif glass is not None and (isinstance(glass, bool) or not 0 < glass < np.inf):
            raise ValueError(f'{name}: glass must be a name, None or a positive refractive index, '
                             f'got {glass}')
        self._add_optic(Row(name, 'lens', thickness, radius, conic, glass),
                        asphere, zernike, xy, norm_radius)

    def plane(self, name: str, thickness: float = 0.0):
        """Add a plane that does nothing to the light: a stop, a DM, a place to look at."""
        self._add(Row(name, 'plane', thickness))

    def ideal_lens(self, name: str, focal: float, thickness: float = 0.0):
        """Add a perfect thin lens of focal length `focal` [mm] (Paraxial surface in Zemax).

        The OPD is right only if the light arrives collimated, see check_ideal_lenses.
        """
        if focal == 0 or not np.isfinite(focal):
            raise ValueError(f'{name}: focal must be finite and not zero, got {focal}')
        self._add(Row(name, 'ideal', thickness, parameters=dict(focal=focal)))

    def image(self, name: str = 'image', radius: float = np.inf, conic: float = 0.0):
        """Add the image surface, flat by default. It must be the last one."""
        if radius == 0:
            raise ValueError(f'{name}: radius cannot be 0, leave it out for a flat surface')
        self._add(Row(name, 'image', 0.0, radius, conic))

    def coord_break(self, dx: float = 0.0, dy: float = 0.0, tilt_x: float = 0.0,
                    tilt_y: float = 0.0, tilt_z: float = 0.0, order: int = 0,
                    thickness: float = 0.0):
        """Move and tilt the axes of all the surfaces that follow.

        dx, dy [mm], tilts [degrees]. order = 0: decentre, then tilt about x, y, z;
        order = 1: tilt about z, y, x, then decentre. The break with opposite values and the
        other order undoes it.
        """
        if order not in (0, 1):
            raise ValueError(f'order must be 0 or 1, got {order}')
        self._add(Row('', 'break', thickness,
                      parameters=dict(dx=dx, dy=dy, tilt_x=tilt_x, tilt_y=tilt_y,
                                      tilt_z=tilt_z, order=order)))

    def displaced(self, name: str, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                  tilt_x: float = 0.0, tilt_y: float = 0.0, tilt_z: float = 0.0) -> 'OpticalSystem':
        """Copy of the system with one surface out of place. The original does not change.

        The surface moves by (dx, dy, dz) [mm] along its own axes, then it turns about its
        vertex by the tilts [degrees] about x, y, z. The surfaces that follow and the
        incoming beam do not move. Displacing again a surface starts from its last position.
        """
        moved = copy.deepcopy(self)
        moved._row(name).moves.append((dx, dy, dz, tilt_x, tilt_y, tilt_z))
        return moved

    def nominal(self) -> 'OpticalSystem':
        """Copy of the system with all the surfaces back in place (see displaced)."""
        system = copy.deepcopy(self)
        for row in system.rows:
            row.moves = []
        return system

    def table(self):
        """Print the list of the surfaces."""
        print(f'{self.name}: pupil diameter {self.pupil_diameter:g} mm'
              + (f', wavelength {self.wavelength:g} um' if self.wavelength else '')
              + (f', source at {self.object_distance:g} mm'
                 if np.isfinite(self.object_distance) else ''))
        width = max([len(row.name) for row in self.rows] + [4])
        print(f'{"#":>3s}  {"name":{width}s}  {"type":6s}  {"radius [mm]":>14s}  '
              f'{"thickness [mm]":>14s}  {"conic":>10s}  {"glass":8s}  other')
        for i, row in enumerate(self.rows, start=1):
            optic = row.kind in ('mirror', 'lens') or np.isfinite(row.radius)
            radius = f'{row.radius:.10g}' if optic else ''
            conic = f'{row.conic:.7g}' if optic else ''
            glass = '' if row.glass is None else str(row.glass)
            # zero is not printed, but the order of a break always matters
            other = [f'{key} {value}' for key, value in row.parameters.items()
                     if key == 'order' or (value is not None and value != 0)]
            for move in row.moves:
                labels = ('dx', 'dy', 'dz', 'tilt_x', 'tilt_y', 'tilt_z')
                other.append('DISPLACED: ' + ', '.join(f'{key} {value:g}' for key, value
                                                       in zip(labels, move) if value != 0))
            print(f'{i:3d}  {row.name:{width}s}  {row.kind:6s}  {radius:>14s}  '
                  f'{row.thickness:14.10g}  {conic:>10s}  {glass:8s}  {", ".join(other)}'.rstrip())

    # ------------------------------------------------------------ results

    def surfaces(self) -> list:
        """The surfaces placed in space, for tracer.py: METRES and RADIANS."""
        elements = []                           # (element, thickness)
        for row in self.rows:
            if row.kind == 'break':
                p = row.parameters
                elements.append((_break(p['dx'], p['dy'], p['tilt_x'], p['tilt_y'], p['tilt_z'],
                                        p['order']), row.thickness * MM))
                continue
            before, after = [], []
            for dx, dy, dz, tilt_x, tilt_y, tilt_z in row.moves:
                shift, tilt = _break(dx, dy), _break(0, 0, tilt_x, tilt_y, tilt_z)
                before += [(shift, dz * MM), (tilt, 0.0)]
                # back to the nominal axes: opposite steps, the last one first
                after = [(tilt.inverse(), -dz * MM), (shift.inverse(), 0.0)] + after
            elements += before + [(self._surface(row), 0.0)] + after
            elements.append((rt.CoordBreak(), row.thickness * MM))
        return rt.build_sequential(elements)

    def footprint(self, name: str, field=(0.0, 0.0), n: int = 32):
        """Where the rays cross a surface.

        Parameters
        ----------
        name : str
            Name of the surface.
        field : tuple
            Angles (x, y) of the light [degrees].
        n : int
            Number of rays along the diameter of the pupil.

        Returns
        -------
        x, y : 1D arrays
            Local coordinates [mm]. NaN for the rays that do not reach the surface.
        """
        index = self._optical_rows().index(self._row(name))
        x, y, _ = self._pupil_grid(n)
        _, hits = self._trace(self.surfaces(), field, x, y)
        p = np.where(hits[index].valid[:, None], hits[index].p, np.nan) / MM
        return p[:, 0], p[:, 1]

    def spot(self, field=(0.0, 0.0), n: int = 32):
        """Positions x, y [mm] of the rays on the image, from the chief ray."""
        name = self._image_name()
        x, y = self.footprint(name, field, n)
        _, hits = self._trace(self.surfaces(), field, np.zeros(1), np.zeros(1))
        return x - hits[-1].p[0, 0] / MM, y - hits[-1].p[0, 1] / MM

    def opd(self, field=(0.0, 0.0), remove_tilt: bool = False, n: int = 64) -> np.ndarray:
        """Map of the optical path difference over the entrance pupil.

        Path of each ray minus path of the chief ray, on the sphere centred where the chief
        ray crosses the image: positive for a longer path. Its radius is the distance along the
        chief ray from the last curved surface to the image. Flat surfaces do not count, so that a
        fold or a window close to the focus do not give a very small sphere. Zemax uses the
        exit pupil: the two maps are slightly different when the aberrations are large.

        Parameters
        ----------
        field : tuple
            Angles (x, y) of the light [degrees].
        remove_tilt : bool
            Remove the best fit tilt: the sphere is centred on the image given by
            all the rays, not on that of the chief ray.
        n : int
            Number of points along the diameter of the pupil.

        Returns
        -------
        opd : 2D array
            OPD [nm], [row, column] = [y, x], NaN outside the pupil.
        """
        self._image_name()                      # error if there is no image
        surfaces = self.surfaces()
        last_optic, last = self._last_optics(surfaces)
        optics = surfaces[:last_optic + 1]
        x, y, inside = self._pupil_grid(n)
        check_ideal_lenses(self.name, self._rays(field, x, y), optics)
        zero = np.zeros(1)
        rays, _ = self._trace(optics, field, x, y)
        chief, _ = self._trace(optics, field, zero, zero)
        _, chief_hits = self._trace(surfaces, field, zero, zero)
        centre = chief_hits[-1].P[0]
        radius = reference_radius(surfaces, chief_hits, last)
        if radius < 1e-9:                       # [m], zero but for the rounding
            raise ValueError(f'{self.name}: the image is on the last curved surface, '
                             'the OPD is not defined')
        opd = rt.opd_reference_sphere(rays, chief, centre, radius) * 1e9
        if remove_tilt:
            ok = np.isfinite(opd)
            basis = np.stack([np.ones_like(x), x, y], axis=1)
            coef = np.linalg.lstsq(basis[ok], opd[ok], rcond=None)[0]
            opd = opd - coef[1] * x - coef[2] * y
        opd_map = np.full(inside.shape, np.nan)
        opd_map[inside] = opd
        return opd_map

    # ------------------------------------------------------------ plots
    # matplotlib is imported only here: the calculations do not need it

    def plot_layout(self, field=(0.0, 0.0), view: str = 'yz', n_rays: int = 7, ax=None):
        """Drawing of the system with a fan of rays. view: 'yz' or 'xz'. Returns the axes."""
        import matplotlib.pyplot as plt
        if view not in ('yz', 'xz'):
            raise ValueError(f"view must be 'yz' or 'xz', got {view!r}")
        side = 'xyz'.index(view[0])             # vertical axis of the drawing
        surfaces, rows = self.surfaces(), self._optical_rows()
        fan = np.linspace(-1, 1, n_rays) * self.pupil_diameter / 2 * MM
        x, y = (fan, 0 * fan) if view == 'xz' else (0 * fan, fan)
        rays_in = self._rays(field, x, y)
        _, hits = self._trace(surfaces, field, x, y)

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 5))
        # the drawn rays start before all the surfaces
        # (surface, ray, xyz) [m]. A ray is drawn up to the last surface that it reaches
        points = np.array([np.where(hit.valid[:, None], hit.P, np.nan) for hit in hits])
        z_min, z_max = np.nanmin(points[:, :, 2]), np.nanmax(points[:, :, 2])
        size = max(z_max - z_min, self.pupil_diameter * MM)
        length = (points[0, :, 2] - z_min + 0.1 * size) / rays_in.D[:, 2]
        start = points[0] - length[:, None] * rays_in.D
        path = np.concatenate([start[None], points]) / MM
        ax.plot(path[:, :, 2], path[:, :, side], color='tab:orange', lw=0.7)

        for row, surface, hit in zip(rows, surfaces, hits):
            # profile of the surface where the light falls, in the plane of the drawing
            ends = hit.p[hit.valid]
            if len(ends) == 0:
                continue
            across = np.linspace(0, 1, 50)
            # along the segment that joins the extreme rays
            u = ends[0, 0] + across * (ends[-1, 0] - ends[0, 0])
            v = ends[0, 1] + across * (ends[-1, 1] - ends[0, 1])
            profile = surface.vertex + np.stack([u, v, surface.sag(u, v)], axis=1) @ surface.rot.T
            style = dict(mirror=dict(color='black', lw=2), lens=dict(color='tab:blue', lw=1.5),
                         ideal=dict(color='tab:blue', lw=1.5, ls='--'),
                         plane=dict(color='gray', lw=1, ls='--'),
                         image=dict(color='tab:red', lw=2))[row.kind]
            ax.plot(profile[:, 2] / MM, profile[:, side] / MM, **style)
            top = profile[np.argmax(profile[:, side])] / MM
            ax.annotate(row.name, (top[2], top[side]), xytext=(0, 4), textcoords='offset points',
                        ha='center', fontsize=8)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('z [mm]')
        ax.set_ylabel(f'{view[0]} [mm]')
        ax.set_title(f'{self.name}, field {_field_label(field)}')
        return ax

    def plot_spot(self, field=(0.0, 0.0), n: int = 32, ax=None):
        """Spot diagram on the image, from the chief ray. Returns the axes."""
        import matplotlib.pyplot as plt
        x, y = self.spot(field, n)
        ok = np.isfinite(x)
        rms = np.sqrt(np.var(x[ok]) + np.var(y[ok]))        # about the centroid
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 5))
        ax.plot(x * 1e3, y * 1e3, '.', ms=3)
        ax.plot(0, 0, 'r+')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('x from the chief ray [um]')
        ax.set_ylabel('y from the chief ray [um]')
        ax.set_title(f'{self.name}, field {_field_label(field)}\nRMS radius {rms * 1e3:.3g} um')
        return ax

    def plot_opd(self, field=(0.0, 0.0), remove_tilt: bool = False, n: int = 64, ax=None):
        """Map of the OPD over the entrance pupil. Returns the axes."""
        import matplotlib.pyplot as plt
        opd = self.opd(field, remove_tilt, n)
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5))
        r = self.pupil_diameter / 2
        im = ax.imshow(opd, origin='lower', extent=[-r, r, -r, r])
        ax.figure.colorbar(im, ax=ax, label='OPD [nm]')
        ax.set_xlabel('x on the entrance pupil [mm]')
        ax.set_ylabel('y on the entrance pupil [mm]')
        ax.set_title(f'{self.name}, field {_field_label(field)}\nRMS {np.nanstd(opd):.3g} nm'
                     + (', tilt removed' if remove_tilt else ''))
        return ax

    # ------------------------------------------------------------ internal

    def _add(self, row: Row):
        if self.rows and self.rows[-1].kind == 'image':
            raise ValueError(f'{self.name}: the image must be the last surface')
        if row.kind != 'break' and row.name in self._names():
            raise ValueError(f'{self.name}: there is already a surface named {row.name!r}')
        self.rows.append(row)

    def _add_optic(self, row: Row, asphere, zernike, xy, norm_radius):
        if row.radius == 0:
            raise ValueError(f'{row.name}: radius cannot be 0, leave it out for a flat surface')
        row.parameters = dict(asphere=list(asphere or []), zernike=dict(zernike or {}),
                              xy=dict(xy or {}), norm_radius=norm_radius)
        # empty terms are not kept
        row.parameters = {key: value for key, value in row.parameters.items() if value}
        if ('zernike' in row.parameters or 'xy' in row.parameters) and not norm_radius:
            raise ValueError(f'{row.name}: zernike and xy need norm_radius')
        self._add(row)

    def _optical_rows(self) -> list:
        """The rows without the coordinate breaks: one for each surface of the tracer."""
        return [row for row in self.rows if row.kind != 'break']

    def _names(self) -> list:
        return [row.name for row in self._optical_rows()]

    def _row(self, name: str) -> Row:
        if name not in self._names():
            raise ValueError(f'{self.name}: no surface named {name!r}. '
                             f'Surfaces: {", ".join(self._names())}')
        return self._optical_rows()[self._names().index(name)]

    def _image_name(self) -> str:
        if not self.rows or self.rows[-1].kind != 'image':
            raise ValueError(f'{self.name}: there is no image, add it with image()')
        return self.rows[-1].name

    def _surface(self, row: Row) -> rt.Surface:
        """Surface of the tracer (metres), not yet placed in space."""
        p = row.parameters
        if row.kind == 'ideal':
            return rt.Surface(row.name, 'ideal_lens', focal=p['focal'] * MM)
        if row.kind in ('plane', 'image'):
            return rt.Surface(row.name, 'dummy', curv=1 / (row.radius * MM), conic=row.conic)
        return rt.Surface(
            row.name, 'mirror' if row.kind == 'mirror' else 'refract',
            curv=1 / (row.radius * MM), conic=row.conic, n_after=self._index_after(row),
            # sag [mm] = a_i r^(2i), r in mm: a_i [mm^(1 - 2i)] -> [m^(1 - 2i)]
            asphere=[a * MM**(1 - 2 * i) for i, a in enumerate(p.get('asphere', []), start=1)],
            zernike={j: a * MM for j, a in p.get('zernike', {}).items()},
            xy={ij: a * MM for ij, a in p.get('xy', {}).items()},
            norm_radius=p['norm_radius'] * MM if 'norm_radius' in p else None)

    def _last_optics(self, surfaces: list):
        """Index of the last mirror or lens, and of the last one that is not flat"""
        optical = [i for i, s in enumerate(surfaces) if s.kind != 'dummy']
        if not optical:
            raise ValueError(f'{self.name}: no mirror or lens, the OPD is not defined')
        not_flat = [i for i in optical if surfaces[i].curv != 0 or surfaces[i].has_departure
                    or surfaces[i].kind == 'ideal_lens']
        return optical[-1], not_flat[-1] if not_flat else optical[-1]

    def _index_after(self, row: Row) -> float:
        if row.glass is None:
            return 1.0
        if not isinstance(row.glass, str):
            return float(row.glass)
        if self.wavelength is None:
            raise ValueError(f'{row.name}: glass {row.glass} needs the wavelength of the system')
        return glass_index(row.glass, self.wavelength)

    def _pupil_grid(self, n: int):
        """Points of the entrance pupil [m], and the 2D mask of the grid they come from."""
        xx, yy, _ = rt.square_grid(self.pupil_diameter * MM, n)
        inside = np.hypot(xx, yy) <= self.pupil_diameter / 2 * MM
        return xx[inside], yy[inside], inside

    def _rays(self, field, x, y) -> rt.Rays:
        """Rays of the source through the points (x, y) [m] of the entrance pupil."""
        tan_x, tan_y = np.tan(np.deg2rad(field))
        direction = np.array([tan_x, tan_y, 1.0])
        # they start far enough to be before the first surface, also if it is tilted
        back = 10 * self.pupil_diameter * MM
        if np.isfinite(self.object_distance):
            source = -self.object_distance * MM * direction
            # not before the source
            back = min(back, 0.9 * self.object_distance * MM)
            return rt.point_source_rays(x, y, source, back=back)
        return rt.ngs_rays(x, y, direction / np.linalg.norm(direction), back=back)

    def _trace(self, surfaces: list, field, x, y):
        """Trace the rays. Error if none arrives, warning if some are lost."""
        if not surfaces:
            raise ValueError(f'{self.name}: the system has no surfaces')
        rays, hits = rt.trace(self._rays(field, x, y), surfaces)
        for hit in hits:
            if not hit.valid.any():
                raise ValueError(f'{self.name}: no ray reaches {hit.name!r}. Check the signs of '
                                 'the thicknesses (negative after a mirror) and of the radii')
        if not rays.valid.all():
            first = next(hit.name for hit in hits if not hit.valid.all())
            warnings.warn(f'{self.name}: {np.sum(~rays.valid)} rays of {len(x)} are lost, '
                          f'the first ones at {first!r}')
        return rays, hits


def reference_radius(surfaces: list, chief_hits: list, last_curved: int) -> float:
    """Radius [m] of the reference sphere: from the last curved surface to the image.

    It is measured along the chief ray. A path L in a medium of index n counts as
    L n_image / n: a flat face moves by this quantity what is seen through it.
    """
    index, distance = 1.0, 0.0
    for i, surface in enumerate(surfaces[:-1]):
        if surface.kind == 'refract':
            index = surface.n_after
        if i >= last_curved:                    # OPL = n L, so L / n = OPL / n^2
            distance += (chief_hits[i + 1].opl[0] - chief_hits[i].opl[0]) / index**2
    # the image surface does not change the medium
    return abs(distance) * index


def check_ideal_lenses(name: str, rays: rt.Rays, surfaces: list):
    """Warning if an ideal lens adds a false OPD to the rays.

    The path added by an ideal lens is exact only if the light arrives collimated: the right path
    depends on where the light comes from, and one ray does not know it. The rays go to the right
    place in any case. Here all the rays are used to find the point they come from, at the
    distance a: slope = s0 + (p - p0) / a. The lens sends them to one point, with the slopes
    s0 - p0 / f + (p - p0) (1 / a - 1 / f). All the paths between the two points must be equal:

        right path of the lens = path_from_point(after the lens) - path_from_point(before it)

    The false OPD is the path added by the lens minus this one.
    """
    if not any(surface.kind == 'ideal_lens' for surface in surfaces):
        return
    for surface in surfaces:
        rays_in = rays
        rays, hit = rt.trace_surface(rays, surface)
        if surface.kind != 'ideal_lens' or hit.valid.sum() < 2:
            continue
        direction = (rays_in.D @ surface.rot)[hit.valid]
        slopes = direction[:, :2] / np.abs(direction[:, 2:])
        p = hit.p[hit.valid]
        p0, s0 = p[:, :2].mean(axis=0), slopes.mean(axis=0)
        q = p[:, :2] - p0
        r2 = np.sum(q**2, axis=1)
        if r2.max() == 0:                       # the lens is in a focus
            continue
        inv_a = np.sum(q * (slopes - s0)) / np.sum(r2)
        inv_f = 1 / surface.focal
        right = _path_from_point(q, s0 - p0 * inv_f, inv_a - inv_f) - _path_from_point(q, s0, inv_a)
        added = rt.deflect_ideal_lens(p, direction, surface.focal)[1]
        false_opd = np.ptp(added - right) * rays_in.n * 1e9
        if false_opd > FALSE_OPD_WARNING_NM:
            warnings.warn(f'{name}: the light on the ideal lens {surface.name!r} is not collimated. The '
                          f'positions are right, but the OPD contains a false error of about '
                          f'{false_opd:.0f} nm peak to valley, tilt included')


def _path_from_point(q, s0, inv_a):
    """Path [m] from a point to the points q of a plane, minus the path to q = 0.

    The point is at the distance a = 1 / inv_a before the plane (negative: after it), and the
    ray to q = 0 has the slope s0. With the slopes s = s0 + q / a, the path

        a (sqrt(1 + s^2) - sqrt(1 + s0^2))

    is written without the difference, so that it is precise also for a -> infinity.
    """
    s = s0 + q * inv_a
    return ((inv_a * np.sum(q**2, axis=1) + 2 * q @ s0)
            / (np.sqrt(1 + np.sum(s**2, axis=1)) + np.sqrt(1 + s0 @ s0)))


def _break(dx, dy, tilt_x=0.0, tilt_y=0.0, tilt_z=0.0, order=0) -> rt.CoordBreak:
    """rt.CoordBreak (metres, radians) from mm and degrees."""
    return rt.CoordBreak(dx * MM, dy * MM, *np.deg2rad([tilt_x, tilt_y, tilt_z]), order=order)


def _field_label(field) -> str:
    return f'({field[0]:g}, {field[1]:g}) deg'
