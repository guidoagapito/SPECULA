"""Sequential ray tracer.

It uses only numpy, in double precision on the CPU: it runs before the simulation,
not at each step. It must not import anything from SPECULA, so that it can be
used, or moved to another package, by itself.

Supported surfaces: conics (plane, sphere, paraboloid, ...) plus an
optional departure (even asphere, Zernike, xy polynomial), used as mirror,
refracting surface or dummy (no deflection), and ideal paraxial lenses
for tests.

Units: metres and radians. Main conventions:

- the local frame of a surface has its origin at the vertex and z along the axis;
- a ray has a position P, a unit direction D and an optical path length opl;
- OPD = optical path of the ray - optical path of the chief ray, on a sphere centred
  on the image point: positive for a longer path.

Typical use: describe the system with Surface and CoordBreak, place it with
build_sequential(), create the rays with ngs_rays() or point_source_rays(), then
trace() and opd_reference_sphere().
"""
from dataclasses import dataclass, field, replace
from math import comb, factorial

import numpy as np

# Two real surfaces in contact: rounding can put the second one behind the first [m]
CONTACT_TOLERANCE = 1e-12

# The Zernike modes are written as polynomials of x, y, that lose precision at high orders:
# the relative error is 5e-9 at radial order 20, 3e-5 at 30, 6e-2 at 40
MAX_ZERNIKE_ORDER = 30


# ---------------------------------------------------------------- frames

def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotation_matrix(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    """Rotation about global x, then y, then z (angles in rad).

    The columns of the returned matrix are the local x, y, z axes expressed
    in the global frame. The axes stay fixed: a CoordBreak instead turns about
    the axes already tilted, so its matrices are in the other order.
    """
    return _rot_z(rz) @ _rot_y(ry) @ _rot_x(rx)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise dot product of two (N, 3) arrays."""
    return np.sum(a * b, axis=1)


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------- data

@dataclass
class Surface:
    """One sequential surface.

    kind: 'mirror', 'refract', 'ideal_lens' or 'dummy'.
    curv = 1/R and conic = k describe the conic (curv = 0: plane);
    'ideal_lens' is always the local plane z = 0.
    n_after: refractive index after the surface ('refract' only).
    focal: focal length ('ideal_lens' only).
    radius, inner_radius: clear aperture on the local (x, y) plane; rays
    outside are flagged as vignetted (they are still traced).
    Departure from the conic (added to the sag of the conic):
    asphere: coefficients a_1, a_2, ... of r^2, r^4, ... (unnormalized r);
    zernike: {Noll j: coefficient [m]} (RMS-normalized, on r / norm_radius);
    xy: {(i, j): coefficient [m]} of (x / norm_radius)^i (y / norm_radius)^j.
    """
    name: str
    kind: str
    vertex: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    curv: float = 0.0
    conic: float = 0.0
    n_after: float = 1.0
    focal: float = np.inf
    radius: float = np.inf
    inner_radius: float = 0.0
    asphere: tuple = ()
    zernike: dict = field(default_factory=dict)
    xy: dict = field(default_factory=dict)
    norm_radius: float = None

    def __post_init__(self):
        self.vertex = np.asarray(self.vertex, dtype=float)
        self.asphere = tuple(float(a_) for a_ in self.asphere)
        if self.kind not in ('mirror', 'refract', 'ideal_lens', 'dummy'):
            raise ValueError(f'unknown surface kind {self.kind!r}')
        # Zernike terms are converted once into the xy polynomial
        poly = {}
        for j, coef in self.zernike.items():
            for ij, c in zernike_to_xy(j).items():
                poly[ij] = poly.get(ij, 0.0) + coef * c
        for ij, c in self.xy.items():
            poly[ij] = poly.get(ij, 0.0) + c
        self._poly = {ij: c for ij, c in poly.items() if c != 0.0}
        if self._poly and self.norm_radius is None:
            raise ValueError('zernike / xy terms need norm_radius')
        if self.norm_radius is not None and not self.norm_radius > 0:
            raise ValueError(f'{self.name}: norm_radius must be positive, got {self.norm_radius}')
        if not 0 <= self.inner_radius < self.radius:
            raise ValueError(f'{self.name}: the clear aperture needs 0 <= inner_radius < radius, '
                             f'got {self.inner_radius} and {self.radius}')
        if not 0 < self.n_after < np.inf:
            raise ValueError(f'{self.name}: n_after must be positive and finite, got {self.n_after}')
        if self.kind == 'ideal_lens' and self.has_departure:
            raise ValueError('an ideal lens cannot have a departure')
        if self.kind == 'ideal_lens' and not (np.isfinite(self.focal) and self.focal != 0):
            raise ValueError(f'an ideal lens needs a finite focal length, not zero: got {self.focal}')

    @property
    def has_departure(self) -> bool:
        return any(a != 0.0 for a in self.asphere) or bool(self._poly)

    def sag(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Local sag z(x, y): conic (vertex branch) plus departure."""
        return self.sag_and_gradient(x, y)[0]

    def sag_and_gradient(self, x: np.ndarray, y: np.ndarray):
        """Sag s and its derivatives s_x, s_y (NaN outside the conic domain)."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        r2 = x**2 + y**2
        c, k = self.curv, self.conic
        q = 1 - (1 + k) * c**2 * r2
        root = np.sqrt(np.where(q >= 0, q, np.nan))
        s = c * r2 / (1 + root)
        # d s_conic / d(r^2), NaN on the edge of the domain where the slope is vertical
        ds_dr2 = c / (2 * np.where(root > 0, root, np.nan))
        if self.asphere:
            # Horner in r^2: sum_i a_i r^(2i) and its derivative in r^2
            a = self.asphere
            val = np.zeros_like(r2)
            der = np.zeros_like(r2)
            for i in range(len(a), 0, -1):
                val = val * r2 + a[i - 1]
                der = der * r2 + i * a[i - 1]
            s = s + val * r2
            ds_dr2 = ds_dr2 + der
        sx = 2 * x * ds_dr2
        sy = 2 * y * ds_dr2
        if self._poly:
            u, v = x / self.norm_radius, y / self.norm_radius
            for (i, j), cij in self._poly.items():
                s = s + cij * u**i * v**j
                if i > 0:
                    sx = sx + cij * i * u**(i - 1) * v**j / self.norm_radius
                if j > 0:
                    sy = sy + cij * j * u**i * v**(j - 1) / self.norm_radius
        return s, sx, sy


# ---------------------------------------------------------------- Zernike

def noll_to_nm(j: int) -> tuple[int, int]:
    """Radial order n and azimuthal frequency m of the Noll index j (j >= 1).

    m > 0: cos(m phi), m < 0: ``sin(|m| phi)``; even j -> cos, odd j -> sin.
    """
    if j < 1:
        raise ValueError(f'the Noll index starts from 1, got {j}')
    n = int((-1 + np.sqrt(8 * (j - 1) + 1)) / 2)
    p = j - n * (n + 1) // 2
    m = ((p + n % 2) // 2) * 2 - n % 2
    if m != 0 and j % 2 == 1:
        m = -m
    return n, m


def _poly_mul(a: dict, b: dict) -> dict:
    out = {}
    for (i1, j1), c1 in a.items():
        for (i2, j2), c2 in b.items():
            key = (i1 + i2, j1 + j2)
            out[key] = out.get(key, 0.0) + c1 * c2
    return out


def zernike_to_xy(j: int) -> dict:
    """Noll Zernike j (RMS-normalized on the unit disc) as {(i, k): c} of u^i v^k.

    ``Z = N R_n^|m|(rho) cos(m phi)`` (sin for m < 0), N = sqrt(n + 1) for m = 0,
    sqrt(2 (n + 1)) otherwise; rho^(n-2s) cos(m phi) =
    ``(u^2 + v^2)^((n-2s-|m|)/2) Re((u + i v)^|m|)`` (Im for sin).
    """
    n, m = noll_to_nm(j)
    if n > MAX_ZERNIKE_ORDER:
        raise ValueError(f'Zernike {j} has radial order {n}: the maximum is {MAX_ZERNIKE_ORDER}, '
                         'above it the polynomial is not precise')
    ma = abs(m)
    norm = np.sqrt(n + 1) if m == 0 else np.sqrt(2 * (n + 1))
    # angular part: Re or Im of (u + i v)^ma, binomial expansion
    ang = {}
    for q in range(ma + 1):
        # term comb(ma, q) u^(ma-q) (i v)^q; i^q is real for even q
        if (m >= 0 and q % 2 == 0) or (m < 0 and q % 2 == 1):
            sign = (-1) ** (q // 2)
            ang[(ma - q, q)] = ang.get((ma - q, q), 0.0) + sign * comb(ma, q)
    out = {}
    for s_ in range((n - ma) // 2 + 1):
        coef = ((-1) ** s_ * factorial(n - s_)
                / (factorial(s_) * factorial((n + ma) // 2 - s_)
                   * factorial((n - ma) // 2 - s_)))
        e = (n - 2 * s_ - ma) // 2              # power of (u^2 + v^2)
        r2_pow = {(2 * a_, 2 * (e - a_)): float(comb(e, a_)) for a_ in range(e + 1)}
        for key, c in _poly_mul(r2_pow, ang).items():
            out[key] = out.get(key, 0.0) + norm * coef * c
    return {key: c for key, c in out.items() if c != 0.0}


@dataclass
class Rays:
    """A bundle of N rays: positions P, unit directions D (global),
    optical path length opl, index n of the current medium, valid flag.
    free_path: distance [m] along the ray from the last surface that acts on the
    light (or from the start of the ray): dummy planes do not reset it."""
    P: np.ndarray
    D: np.ndarray
    opl: np.ndarray
    n: float = 1.0
    valid: np.ndarray = None
    free_path: np.ndarray = None

    def __post_init__(self):
        if self.valid is None:
            self.valid = np.ones(len(self.opl), dtype=bool)
        if self.free_path is None:
            self.free_path = np.zeros(len(self.opl))

    def copy(self) -> 'Rays':
        return Rays(self.P.copy(), self.D.copy(), self.opl.copy(), self.n,
                    self.valid.copy(), self.free_path.copy())


@dataclass
class Hit:
    """What the tracer records on one surface.

    p: local hit points (N, 3); u, v = p[:, 0], p[:, 1] are the map
    coordinates. cos_inc: cosine of the incidence angle. inside: within the
    clear aperture. valid: the ray reached this surface correctly.
    """
    name: str
    p: np.ndarray
    P: np.ndarray
    cos_inc: np.ndarray
    inside: np.ndarray
    valid: np.ndarray
    opl: np.ndarray


# ---------------------------------------------------------------- sequential systems

@dataclass
class CoordBreak:
    """Coordinate break, as in Zemax.

    Decenters [m] along the current local x, y; tilts [rad] about the
    local axes (right-handed). order = 0: decenter, then tilt about x, then
    y, then z (each about the already tilted axes); order = 1: tilt about
    z, y, x, then decenter. The break with negated values and the other
    order undoes it.
    """
    decenter_x: float = 0.0
    decenter_y: float = 0.0
    tilt_x: float = 0.0
    tilt_y: float = 0.0
    tilt_z: float = 0.0
    order: int = 0

    def apply(self, origin: np.ndarray, rot: np.ndarray):
        """New (origin, rot) of the local frame after the break."""
        tilt_xyz = _rot_x(self.tilt_x) @ _rot_y(self.tilt_y) @ _rot_z(self.tilt_z)
        tilt_zyx = _rot_z(self.tilt_z) @ _rot_y(self.tilt_y) @ _rot_x(self.tilt_x)
        decenter = np.array([self.decenter_x, self.decenter_y, 0.0])
        if self.order == 0:
            origin = origin + rot @ decenter
            rot = rot @ tilt_xyz
        else:
            rot = rot @ tilt_zyx
            origin = origin + rot @ decenter
        return origin, rot

    def inverse(self) -> 'CoordBreak':
        return CoordBreak(-self.decenter_x, -self.decenter_y, -self.tilt_x,
                          -self.tilt_y, -self.tilt_z, 1 - self.order)


def build_sequential(elements: list, origin=None, rot=None) -> list[Surface]:
    """Place surfaces in space from a sequential description (Zemax style).

    elements: list of (element, thickness), element a Surface (its vertex
    and rot are overwritten) or a CoordBreak. Each surface sits at the
    origin of the current local frame; the thickness then moves the origin
    along the current local z. The frame does not flip at mirrors: after a
    mirror the light travels toward -z and thicknesses are negative, as in
    Zemax. origin, rot: the starting frame (default: global frame).
    Returns the surfaces with their global vertex and rotation.
    """
    o = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    r = np.eye(3) if rot is None else np.asarray(rot, dtype=float)
    surfaces = []
    for element, thickness in elements:
        if isinstance(element, CoordBreak):
            o, r = element.apply(o, r)
        else:
            surfaces.append(replace(element, vertex=o.copy(), rot=r.copy()))
        o = o + r @ np.array([0.0, 0.0, thickness])
    return surfaces


# ---------------------------------------------------------------- sources

def ngs_direction(theta_x: float, theta_y: float) -> np.ndarray:
    """Unit propagation direction of light from a star at sky angles (rad).

    Sky at +z: the light travels toward -z, and away from the star. In OpticalSystem
    the light travels toward +z instead, as in Zemax: do not use this function there.
    """
    d = np.array([-np.tan(theta_x), -np.tan(theta_y), -1.0])
    return d / np.linalg.norm(d)


def ngs_rays(x: np.ndarray, y: np.ndarray, direction: np.ndarray,
             z_ref: float = 0.0, back: float = 1.0) -> Rays:
    """Plane-wave rays through the points (x, y, z_ref).

    The rays start a distance `back` before those points along `direction`.
    The start OPL is direction·P_start: the path from the plane
    direction·P = 0, a wavefront of the incoming plane wave.
    """
    d = np.asarray(direction, dtype=float)
    through = np.stack([x, y, np.full(len(x), float(z_ref))], axis=1)
    P = through - back * d
    D = np.tile(d, (len(x), 1))
    return Rays(P, D, P @ d)


def point_source_rays(x: np.ndarray, y: np.ndarray, source: np.ndarray,
                      z_ref: float = 0.0, back: float = 1.0) -> Rays:
    """Rays from a point source (e.g. an LGS) through the points (x, y, z_ref).

    The rays start a distance `back` before those points, close to the
    optics, so that no coordinate is ~1e5 m. The start OPL is the path from
    the source minus the path from the source to P_ref = (0, 0, z_ref),
    computed without subtracting two long lengths, to keep the precision:

        ``|P - S| - |P_ref - S| = (P - P_ref)·(P + P_ref - 2 S) / (|P - S| + |P_ref - S|)``
    """
    s = np.asarray(source, dtype=float)
    through = np.stack([x, y, np.full(len(x), float(z_ref))], axis=1)
    D = _normalize(through - s)
    P = through - back * D
    p_ref = np.array([0.0, 0.0, z_ref])
    num = _dot(P - p_ref, P + p_ref - 2 * s)
    den = np.linalg.norm(P - s, axis=1) + np.linalg.norm(p_ref - s)
    return Rays(P, D, num / den)


# ---------------------------------------------------------------- tracing

def intersect_conic(p: np.ndarray, d: np.ndarray, curv: float, conic: float,
                    forward_only: bool = True, free_path=0.0):
    """Intersection of local rays p + t d with c(x²+y²+(1+k)z²) - 2z = 0.

    Returns t (N,) and a flag `hit` (N,). Both roots are computed without
    cancellation; a root is acceptable if it lies on the vertex half of the
    conic (normal toward -z: c (1 + k) z < 1) and, with forward_only, if
    t > -free_path: the ray can go back across dummy planes, but not before the last
    surface that acted on it. Of the acceptable roots the first along the ray is taken
    (smallest ``|t|`` without forward_only). No acceptable root: hit = False.
    """
    c, k1 = curv, 1.0 + conic
    a = c * (d[:, 0]**2 + d[:, 1]**2 + k1 * d[:, 2]**2)
    b = c * (p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1] + k1 * p[:, 2] * d[:, 2]) - d[:, 2]
    g = c * (p[:, 0]**2 + p[:, 1]**2 + k1 * p[:, 2]**2) - 2 * p[:, 2]
    disc = b**2 - a * g
    real = disc >= 0
    denom = b + np.copysign(np.sqrt(np.where(real, disc, 0.0)), b)
    # root 1: the one that tends to the plane solution -g/(2b) when a -> 0
    ok1 = real & (denom != 0)
    t1 = -g / np.where(ok1, denom, 1.0)
    # root 2: t1 t2 = g / a (does not exist for a plane, a = 0). Written without g, that is
    # zero if the ray starts on the conic
    ok2 = real & (a != 0)
    t2 = -denom / np.where(ok2, a, 1.0)

    def acceptable(t, ok):
        z = p[:, 2] + t * d[:, 2]
        ok = ok & (c * k1 * z < 1)
        return ok & (t > -free_path - CONTACT_TOLERANCE) if forward_only else ok

    ok1 = acceptable(t1, ok1)
    ok2 = acceptable(t2, ok2)
    key1 = t1 if forward_only else np.abs(t1)
    key2 = t2 if forward_only else np.abs(t2)
    take2 = ok2 & (~ok1 | (key2 < key1))
    t = np.where(take2, t2, t1)
    return t, ok1 | ok2


def intersect_surface(p: np.ndarray, d: np.ndarray, surf: Surface,
                      forward_only: bool = True, max_iter: int = 50, free_path=0.0):
    """Intersection with a conic plus departure.

    Starts from the base-conic root, then Newton on
    f(t) = z(t) - s(x(t), y(t)), halving a step that increases ``|f|``.
    The base conic can be behind the ray also when the real surface is not (thin
    aspheres): then the start is the nearest root, and only the result must be forward.
    A ray that does not cross the base conic at all is lost.
    Returns t, hit (as intersect_conic) and the number of iterations.
    """
    curv = 0.0 if surf.kind == 'ideal_lens' else surf.curv
    t, hit = intersect_conic(p, d, curv, surf.conic, forward_only, free_path)
    if not surf.has_departure:
        return t, hit, 0
    if forward_only:
        t_nearest, hit_nearest = intersect_conic(p, d, curv, surf.conic, forward_only=False)
        t = np.where(hit, t, t_nearest)
        hit = hit | hit_nearest
    t = np.where(hit, t, 0.0)

    def residual(tt):
        q = p + tt[:, None] * d
        s, sx, sy = surf.sag_and_gradient(q[:, 0], q[:, 1])
        return q[:, 2] - s, d[:, 2] - sx * d[:, 0] - sy * d[:, 1]

    f, df = residual(t)
    hit = hit & np.isfinite(f)          # conic root outside the sag domain
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        step = np.where(hit, f / df, 0.0)
        step = np.where(np.isfinite(step), step, 0.0)
        t_new = t - step
        f_new, df_new = residual(t_new)
        # safeguard: halve the step where |f| grows
        for _ in range(30):
            worse = hit & ~(np.abs(f_new) <= np.abs(f))
            if not worse.any():
                break
            step = np.where(worse, step / 2, step)
            t_new = t - step
            f_new, df_new = residual(t_new)
        t, f, df = t_new, f_new, df_new
        if np.max(np.abs(step) / (1 + np.abs(t)), initial=0.0) < 1e-14:
            break
    # [m]; the second term is the rounding of p + t d, for very long paths
    tolerance = 1e-12 + 4 * np.finfo(float).eps * np.abs(t)
    ok = hit & np.isfinite(f) & (np.abs(f) < tolerance)
    if forward_only:
        ok &= t > -free_path - CONTACT_TOLERANCE
    return t, ok, n_iter


def sag_normal(p: np.ndarray, surf: Surface) -> np.ndarray:
    """Unit normal ``(s_x, s_y, -1)/|.|`` of a surface with departure."""
    _, sx, sy = surf.sag_and_gradient(p[:, 0], p[:, 1])
    return _normalize(np.stack([sx, sy, -np.ones_like(sx)], axis=1))


def conic_normal(p: np.ndarray, curv: float, conic: float) -> np.ndarray:
    """Unit normal of the conic at local points p (vertex normal = -z)."""
    n = np.stack([curv * p[:, 0], curv * p[:, 1],
                  curv * (1 + conic) * p[:, 2] - 1.0], axis=1)
    return _normalize(n)


def trace_surface(rays: Rays, surf: Surface) -> tuple[Rays, Hit]:
    """Propagate `rays` to `surf` and apply it. Returns new rays and the hit."""
    rot = surf.rot
    # local frame: p = R^T (P - V), d = R^T D  (row vectors: (P - V) @ R)
    p = (rays.P - surf.vertex) @ rot
    d = rays.D @ rot

    curv = 0.0 if surf.kind == 'ideal_lens' else surf.curv
    # Mirrors and refracting surfaces must come after the last surface that acted on the
    # ray (see intersect_conic); dummy planes and ideal lenses may be anywhere
    # (virtual segment, negative OPL)
    forward_only = surf.kind in ('mirror', 'refract')
    t, hit, _ = intersect_surface(p, d, surf, forward_only, free_path=rays.free_path)
    p_hit = p + t[:, None] * d
    opl = rays.opl + rays.n * t

    if surf.has_departure:
        # missed rays: normal at the vertex, so that no NaN propagates
        normal = sag_normal(np.where(hit[:, None], p_hit, 0.0), surf)
        # vertical slope, on the edge of the domain of the conic: the ray is lost too
        finite = np.isfinite(normal).all(axis=1)
        normal[~finite] = [0.0, 0.0, -1.0]
        hit = hit & finite
    else:
        normal = conic_normal(p_hit, curv, surf.conic)
    d_dot_n = _dot(d, normal)
    normal = normal * -np.sign(d_dot_n)[:, None]    # oriented against the ray
    cos_inc = np.abs(d_dot_n)

    r2 = p_hit[:, 0]**2 + p_hit[:, 1]**2
    inside = (r2 <= surf.radius**2) & (r2 >= surf.inner_radius**2)
    valid = rays.valid & hit & (d_dot_n != 0)      # grazing rays: invalid

    n_new = rays.n
    if surf.kind == 'mirror':
        d_new = d - 2 * _dot(d, normal)[:, None] * normal
    elif surf.kind == 'refract':
        mu = rays.n / surf.n_after
        cos2 = 1 - mu**2 * (1 - cos_inc**2)
        valid &= cos2 >= 0                           # total internal reflection
        cos_out = np.sqrt(np.where(cos2 >= 0, cos2, 0.0))
        d_new = mu * d + (mu * cos_inc - cos_out)[:, None] * normal
        n_new = surf.n_after
    elif surf.kind == 'ideal_lens':
        d_new, delta = deflect_ideal_lens(p_hit, d, surf.focal)
        opl = opl + rays.n * delta
    else:                                            # dummy
        d_new = d

    hit_rec = Hit(surf.name, p_hit, surf.vertex + p_hit @ rot.T, cos_inc,
                  inside, valid, opl.copy())
    free_path = rays.free_path + t if surf.kind == 'dummy' else np.zeros_like(t)
    out = Rays(surf.vertex + p_hit @ rot.T, _normalize(d_new @ rot.T), opl,
               n_new, valid, free_path)
    return out, hit_rec


def deflect_ideal_lens(p: np.ndarray, d: np.ndarray, focal: float):
    """Ideal paraxial lens on the local plane z = 0.

    Slopes along the light: s' = s - (x, y)/f. OPL increment
    ``sign(f) (|F'| - |F' - p|) - d·p`` (zero OPD for collimated input): with f < 0
    the focus F' is virtual, and the light goes away from it.
    """
    sign = np.where(d[:, 2] < 0, -1.0, 1.0)
    # rays parallel to the lens (d_z = 0) never reach it: any finite value is good
    dz = np.where(d[:, 2] != 0, np.abs(d[:, 2]), 1.0)
    sx = d[:, 0] / dz
    sy = d[:, 1] / dz
    sx_out = sx - p[:, 0] / focal
    sy_out = sy - p[:, 1] / focal
    d_new = _normalize(np.stack([sx_out, sy_out, sign], axis=1))
    f_point = np.stack([focal * sx, focal * sy, sign * focal], axis=1)
    delta = (np.sign(focal) * (np.linalg.norm(f_point, axis=1)
                               - np.linalg.norm(f_point - p, axis=1)) - _dot(d, p))
    return d_new, delta


def trace(rays: Rays, surfaces: list[Surface]) -> tuple[Rays, list[Hit]]:
    """Trace `rays` through the surfaces in sequence."""
    hits = []
    for surf in surfaces:
        rays, h = trace_surface(rays, surf)
        hits.append(h)
    return rays, hits


# ---------------------------------------------------------------- OPD

def to_reference_sphere(rays: Rays, center: np.ndarray, radius: float,
                        after_center: bool = None) -> Rays:
    """Extend the rays to the sphere ``|P - center| = radius``.

    A ray crosses the sphere twice, before and after the centre: ``after_center`` selects the
    crossing. None: the one nearest to where the ray is.
    """
    q = rays.P - np.asarray(center, dtype=float)
    b = _dot(rays.D, q)
    g = _dot(q, q) - radius**2
    disc = b**2 - g
    ok = disc >= 0
    t_far = -b - np.copysign(np.sqrt(np.where(ok, disc, 0.0)), b)
    t = g / np.where(t_far != 0, t_far, 1.0)
    if after_center is not None:
        # b < 0: the ray is before the centre, and the far crossing is the one after it
        t = np.where((b < 0) == after_center, t_far, t)
    out = rays.copy()
    out.P = rays.P + t[:, None] * rays.D
    out.opl = rays.opl + rays.n * t
    out.valid &= ok
    return out


def opd_reference_sphere(rays: Rays, chief: Rays, image_point: np.ndarray,
                         radius: float = None, after_center: bool = None) -> np.ndarray:
    """OPD [m] = OPL - OPL_chief on the sphere centred on the ideal image point.

    `rays` and `chief` are bundles after the last optic. Without `radius` [m] the sphere
    passes through the point where the chief ray leaves the last optic. The radius cannot
    be 0: do not trace up to the image plane. ``after_center``: see to_reference_sphere().
    NaN for the lost rays; error if the chief ray is lost, because all the others are compared
    with it.
    """
    if not chief.valid[0]:
        raise ValueError('the chief ray is lost: the OPD is not defined')
    if radius is None:
        radius = np.linalg.norm(chief.P[0] - image_point)
    if not radius > 1e-9:                       # [m], zero but for the rounding
        raise ValueError('the reference sphere has radius 0: the rays are already on the image')
    on_sphere = to_reference_sphere(rays, image_point, radius, after_center)
    chief_on_sphere = to_reference_sphere(chief, image_point, radius, after_center)
    if not chief_on_sphere.valid[0]:
        raise ValueError('the chief ray does not reach the reference sphere')
    opd = on_sphere.opl - chief_on_sphere.opl[0]
    return np.where(on_sphere.valid, opd, np.nan)


# ---------------------------------------------------------------- inversion

def _poly_basis(u: np.ndarray, v: np.ndarray, degree: int) -> np.ndarray:
    """2D monomials u^i v^j, i + j <= degree, as columns."""
    return np.stack([u**i * v**(n - i) for n in range(degree + 1)
                     for i in range(n + 1)], axis=1)


def invert_map(map_fn, x_grid: np.ndarray, y_grid: np.ndarray,
               u_target: np.ndarray, v_target: np.ndarray,
               degree: int = 5, n_newton: int = 2, step: float = 1e-6):
    """Find the start points (x, y) that land on the target points (u, v).

    map_fn(x, y) -> (u, v) traces rays from start
    points (e.g. on M1) to the sensor pupil, ignoring apertures.

    1. map_fn on the regular start grid, then a least-squares polynomial
       fit (x, y) = P(u, v) of `degree`, evaluated on the targets: first guess.
    2. n_newton Newton steps with the 2x2 Jacobian of map_fn, computed by
       finite differences with a relative `step` (two extra traces).

    Coordinates are scaled by the extent of the grids before the fit.
    Returns x, y and the landing error ``|map_fn(x, y) - target|`` after the
    fit and after each Newton step (list of arrays). The caller decides
    which targets are invalid (start point outside the aperture).
    """
    u0, v0 = map_fn(x_grid, y_grid)
    scale_x = max(np.max(np.abs(x_grid)), np.max(np.abs(y_grid)))
    scale_u = max(np.max(np.abs(u0)), np.max(np.abs(v0)))
    basis = _poly_basis(u0 / scale_u, v0 / scale_u, degree)
    coef_x = np.linalg.lstsq(basis, x_grid / scale_x, rcond=None)[0]
    coef_y = np.linalg.lstsq(basis, y_grid / scale_x, rcond=None)[0]
    basis_t = _poly_basis(u_target / scale_u, v_target / scale_u, degree)
    x = basis_t @ coef_x * scale_x
    y = basis_t @ coef_y * scale_x

    errors = []
    h = step * scale_x
    for it in range(n_newton + 1):
        u, v = map_fn(x, y)
        ru, rv = u - u_target, v - v_target
        errors.append(np.hypot(ru, rv))
        if it == n_newton:
            break
        ux, vx = map_fn(x + h, y)
        uy, vy = map_fn(x, y + h)
        j11, j21 = (ux - u) / h, (vx - v) / h      # d(u, v)/dx
        j12, j22 = (uy - u) / h, (vy - v) / h      # d(u, v)/dy
        det = j11 * j22 - j12 * j21
        # (dx, dy) = J^-1 (ru, rv), 2x2 inverse written out
        x = x - (j22 * ru - j12 * rv) / det
        y = y - (-j21 * ru + j11 * rv) / det
    return x, y, errors


# ---------------------------------------------------------------- maps

def relative_intensity(u: np.ndarray, v: np.ndarray, dx: float) -> np.ndarray:
    """Relative intensity ``1/|J|`` on a surface, from maps on a regular grid.

    It is the power per unit area of the local (u, v) plane, relative to the
    start grid: on a curved surface this is the projected area, not the
    area of the surface itself, and it is not the intensity across the
    beam. np.gradient is first order on the edge rows.

    u, v: 2D maps (same shape as the regular start grid, axis 0 = y,
    axis 1 = x, pitch dx). J = du/dx dv/dy - du/dy dv/dx.
    """
    du_dy, du_dx = np.gradient(u, dx)
    dv_dy, dv_dx = np.gradient(v, dx)
    jac = du_dx * dv_dy - du_dy * dv_dx
    return 1.0 / np.abs(jac)


def square_grid(diameter: float, n: int):
    """Regular n x n grid of points covering a square of side `diameter`.

    Returns xx, yy (2D, axis 0 = y) and the pitch. Pixel centres, no point
    exactly on the axis for even n.
    """
    dx = diameter / n
    c = (np.arange(n) - (n - 1) / 2) * dx
    xx, yy = np.meshgrid(c, c)
    return xx, yy, dx
