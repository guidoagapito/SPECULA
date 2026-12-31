'''
OpticalSystem (specula/lib/ray_tracing/optical_system.py) against optics formulas:
conics, thin lens and third-order aberrations, Cassegrain and Ritchey-Chretien,
folds, displaced surfaces, units, errors, table and plots. The tracer below it is
tested in test_ray_tracer.py.

Millimetres and degrees, OPD in nm. Light enters toward +z.
numpy only (CPU, double precision): no cpu_and_gpu here.
'''
import io
import unittest
import warnings
from contextlib import redirect_stdout

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from specula.lib.ray_tracing import optical_system
from specula.lib.ray_tracing import tracer as rt
from specula.lib.ray_tracing.optical_system import OpticalSystem, glass_index

MM = 1e-3
NM_PER_MM = 1e6
ARCSEC_DEG = 1 / 3600


def pupil_points(diameter, n):
    '''Points of the pupil, in the order returned by footprint()'''
    xx, yy, _ = rt.square_grid(diameter, n)
    inside = np.hypot(xx, yy) <= diameter / 2
    return xx[inside], yy[inside]


def fit(columns, values):
    ok = np.isfinite(values)
    basis = np.stack([c[ok] for c in columns], axis=1)
    return np.linalg.lstsq(basis, values[ok], rcond=None)[0]


def parabola(diameter=600, f=3000, name='parabola'):
    s = OpticalSystem(name, pupil_diameter=diameter)
    s.mirror('M1', radius=-2 * f, conic=-1, thickness=-f)
    s.image('focus')
    return s


def chief(system, name, field=(0.0, 0.0)):
    '''A grid of one point is the ray through the centre of the pupil'''
    x, y = system.footprint(name, field, n=1)
    return np.array([x[0], y[0]])


# M1 radius -6000, M2 radius -2000, separation D = 2250, M2 to focus B = 3000:
# magnification m = 4, focal length 12000
CASS_F, CASS_D, CASS_M = 12000, 1000, 4
B_OVER_D = 3000 / 2250
CONICS = {
    'classical': (-1.0, -((CASS_M + 1) / (CASS_M - 1))**2),
    'RC': (-1 - 2 / CASS_M**3 * B_OVER_D,
           -1 - 2 / (CASS_M - 1)**3 * (CASS_M * (2 * CASS_M - 1) + B_OVER_D))}


def cassegrain(kind, diameter=CASS_D):
    k1, k2 = CONICS[kind]
    s = OpticalSystem(kind, pupil_diameter=diameter)
    s.mirror('M1', radius=-6000, conic=k1, thickness=-2250)
    s.mirror('M2', radius=-2000, conic=k2, thickness=3000)
    s.image('focus')
    return s


class TestParabola(unittest.TestCase):

    def test_on_axis_has_no_opd(self):
        s = parabola()
        opd = s.opd()
        self.assertEqual(opd.shape, (64, 64))
        x, _, _ = rt.square_grid(600, 64)
        np.testing.assert_array_equal(np.isfinite(opd), np.hypot(x, x.T) <= 300)
        self.assertLess(np.nanmax(np.abs(opd)), 1e-3)
        self.assertLess(np.abs(np.stack(s.spot())).max(), 1e-9)

    def test_positive_field_moves_the_image_toward_plus(self):
        '''Chief ray on the vertex: image at (f tan(theta_x), f tan(theta_y))'''
        s = parabola()
        for field in ((0.0, 0.1), (0.1, 0.0), (0.2, -0.1)):
            with self.subTest(field=field):
                np.testing.assert_allclose(chief(s, 'focus', field),
                                           3000 * np.tan(np.deg2rad(field)),
                                           rtol=0, atol=1e-9)


class TestSinglet(unittest.TestCase):
    '''Plano-convex lens, f = R / (n - 1), thickness 3 mm.
    N-BK7 (Schott): n_d = 1.51680, n_F = 1.52238 at 0.4861 um.
    '''
    N_D, F, T = 1.51680, 1000.0, 3.0
    R = F * (N_D - 1)

    def lens(self, convex_first, glass='N-BK7', diameter=50, wavelength=0.5876):
        s = OpticalSystem('singlet', pupil_diameter=diameter, wavelength=wavelength)
        # back focal length: f - t/n if the curved face is first, f if it is last
        if convex_first:
            s.lens('front', radius=self.R, thickness=self.T, glass=glass)
            s.lens('back', thickness=self.F - self.T / self.N_D)
        else:
            s.lens('front', thickness=self.T, glass=glass)
            s.lens('back', radius=-self.R, thickness=self.F)
        s.image()
        return s

    def test_spherical_aberration_of_the_two_orientations(self):
        '''Third order, thin lens, object at infinity, shape factor X = +1 (curved
        face first) or -1: OPD = -h^4 / (32 n (n-1) f^3) *
        [(n+2)/(n-1) X^2 - 4 (n+1) X + (3n+2)(n-1) + n^3/(n-1)] rho^4.
        At best focus rho^4 - rho^2 is left, with RMS 1/sqrt(180).
        '''
        n, h = self.N_D, 25.0
        x, y, _ = rt.square_grid(50, 64)
        rho2 = (x**2 + y**2).ravel() / h**2
        rms = {}
        for convex_first, shape in ((True, 1), (False, -1)):
            with self.subTest(convex_first=convex_first):
                bracket = ((n + 2) / (n - 1) - 4 * (n + 1) * shape
                           + (3 * n + 2) * (n - 1) + n**3 / (n - 1))
                w040 = -h**4 / (32 * n * (n - 1) * self.F**3) * bracket * NM_PER_MM
                opd = self.lens(convex_first).opd().ravel()
                _, c2, c4 = fit([np.ones_like(rho2), rho2, rho2**2], opd)
                # thin lens formula: t/f = 0.3% is neglected
                self.assertAlmostEqual(c4 / w040, 1.0, delta=0.01)
                self.assertLess(abs(c2 / c4), 0.02)         # image at paraxial focus
                c = fit([np.ones_like(rho2), rho2], opd)
                rms[convex_first] = np.nanstd(opd - c[1] * rho2)
                self.assertAlmostEqual(rms[convex_first] / (abs(w040) / np.sqrt(180)),
                                       1.0, delta=0.02)
        self.assertAlmostEqual(rms[False] / rms[True], 3.93, delta=0.08)

    def test_focus_follows_the_wavelength(self):
        '''Ray height on the image / height in the pupil, paraxial thick lens:
        1 - t (n-1) / (n R) - d (n-1) / R, zero at the design wavelength'''
        s = self.lens(True, diameter=1)
        h, _ = pupil_points(1, 8)
        d = self.F - self.T / self.N_D
        for wavelength, n in ((0.5876, self.N_D), (0.4861, 1.52238)):
            with self.subTest(wavelength=wavelength):
                s.wavelength = wavelength
                x, _ = s.footprint('image', n=8)
                expected = 1 - self.T * (n - 1) / (n * self.R) - d * (n - 1) / self.R
                # index printed with 5 decimals: 1e-5 on the ratio
                np.testing.assert_allclose(x / h, expected, rtol=0, atol=3e-5)

    def test_glass_indices_and_numeric_glass(self):
        for name, wavelength, n in (('N-BK7', 0.5876, 1.51680), ('N-BK7', 0.6563, 1.51432),
                                    ('F_SILICA', 0.5876, 1.45846),
                                    ('F_SILICA', 0.4861, 1.46313)):
            with self.subTest(name, wavelength=wavelength):
                self.assertAlmostEqual(glass_index(name, wavelength), n, delta=2e-5)
        # a number needs no wavelength
        by_number = self.lens(True, glass=glass_index('N-BK7', 0.5876), wavelength=None)
        np.testing.assert_array_equal(by_number.opd(), self.lens(True).opd())


class TestCassegrain(unittest.TestCase):

    def test_classical_is_stigmatic_on_axis(self):
        s = cassegrain('classical')
        self.assertLess(np.nanmax(np.abs(s.opd())), 1e-3)
        self.assertLess(np.abs(np.stack(s.spot())).max(), 1e-8)

    def test_rc_has_only_fifth_order_spherical_aberration_on_axis(self):
        '''The RC conic of M1 alone would give dK h^4 / (4 R^3) = 3000 nm.
        With M2 the third order cancels: less than 1% is left, growing as D^6.'''
        left = [np.nanmax(np.abs(cassegrain('RC', d).opd())) for d in (CASS_D, CASS_D / 2)]
        single = (-1 - CONICS['RC'][0]) * 500**4 / (4 * 6000**3) * NM_PER_MM
        self.assertLess(left[0], 0.01 * single)
        # next order has a small eighth-order part: 64 within 5%
        self.assertAlmostEqual(left[0] / left[1], 64, delta=3)

    def test_coma(self):
        '''Classical: the coma of a paraboloid with the same focal ratio N = 12,
        W131 = theta f / (32 N^3) rho^3 cos(phi), positive toward the field.
        RMS without tilt: W131 / sqrt(72). The RC has no third-order coma.'''
        n_ratio = CASS_F / CASS_D
        w131 = np.deg2rad(0.1) * CASS_F / (32 * n_ratio**3) * NM_PER_MM
        xx, yy, _ = rt.square_grid(2.0, 64)             # pupil coordinates in [-1, 1]
        for field, along in (((0.0, 0.1), yy), ((0.1, 0.0), xx)):
            with self.subTest(field=field):
                odd, rms = {}, {}
                for kind in ('classical', 'RC'):
                    s = cassegrain(kind)
                    opd = s.opd(field)
                    odd[kind] = (opd - opd[::-1, ::-1]) / 2
                    tilt = fit([xx, yy], odd[kind])
                    rms[kind] = np.nanstd(odd[kind] - tilt[0] * xx - tilt[1] * yy)
                    # remove_tilt gives the same odd part
                    flat = s.opd(field, remove_tilt=True)
                    self.assertAlmostEqual(np.nanstd((flat - flat[::-1, ::-1]) / 2),
                                           rms[kind], delta=1e-6)
                coma = (3 * (xx**2 + yy**2) - 2) * along
                coefficient = fit([xx, yy, coma], odd['classical'])[2]
                # higher orders of the F/3 primary: ~1%
                self.assertAlmostEqual(coefficient / (w131 / 3), 1.0, delta=0.02)
                self.assertAlmostEqual(rms['classical'] / (w131 / np.sqrt(72)), 1.0, delta=0.02)
                self.assertGreater(rms['classical'] / rms['RC'], 50)


class TestFold(unittest.TestCase):

    def test_flat_fold_changes_nothing(self):
        '''45 deg fold at `to_focus` mm before the focus: same spot and OPD map'''
        field, f = (0.15, 0.1), 3000
        unfolded = parabola()
        spot, opd = np.stack(unfolded.spot(field)), unfolded.opd(field)
        self.assertGreater(np.nanstd(opd), 50)          # there is something to compare
        for to_focus in (1500, 50):
            with self.subTest(to_focus=to_focus):
                s = OpticalSystem('folded', pupil_diameter=600)
                s.mirror('M1', radius=-2 * f, conic=-1, thickness=-(f - to_focus))
                s.coord_break(tilt_x=45)
                s.mirror('fold')
                s.coord_break(tilt_x=45, thickness=to_focus)
                s.image('focus')
                np.testing.assert_allclose(np.stack(s.spot(field)), spot, rtol=0, atol=1e-9)
                np.testing.assert_allclose(s.opd(field), opd, rtol=0, atol=1e-4)
                np.testing.assert_allclose(chief(s, 'focus', field),
                                           chief(unfolded, 'focus', field), rtol=0, atol=1e-9)


class TestWindow(unittest.TestCase):

    def test_window_close_to_the_focus(self):
        '''Plane plate of thickness t in an F/5 beam: spherical aberration with peak
        t (n^2 - 1) sin(u)^4 / (8 n^3), the same at any distance from the focus.'''
        t, n = 5.0, 1.5
        w040 = t * (n**2 - 1) / (8 * n**3) * 0.1**4 * NM_PER_MM
        for to_focus in (1000, 2):
            with self.subTest(to_focus=to_focus):
                s = OpticalSystem('window', pupil_diameter=1000)
                s.mirror('M1', radius=-10000, conic=-1, thickness=-5000 + to_focus + t)
                s.lens('front', thickness=-t, glass=n)
                # the plate moves the focus by t (1 - 1/n)
                s.lens('back', thickness=-(to_focus + t * (1 - 1 / n)))
                s.image()
                # RMS of rho^4 on the disc: sqrt(1/5 - 1/9); higher orders: 0.4%
                self.assertAlmostEqual(np.nanstd(s.opd()) / (w040 * np.sqrt(1 / 5 - 1 / 9)),
                                       1.0, delta=0.01)


class TestDisplaced(unittest.TestCase):

    def assert_same_surfaces(self, a, b, skip=()):
        for sa, sb in zip(a.surfaces(), b.surfaces(), strict=True):
            if sa.name not in skip:
                with self.subTest(surface=sa.name):
                    np.testing.assert_allclose(sa.vertex, sb.vertex, rtol=0, atol=1e-14)
                    np.testing.assert_allclose(sa.rot, sb.rot, rtol=0, atol=1e-14)

    def tilted_system(self):
        s = OpticalSystem('tilted', pupil_diameter=100)
        s.plane('stop', thickness=500)
        s.coord_break(dy=20, tilt_x=30)
        s.mirror('M', radius=-4000, thickness=-700)
        s.plane('middle', thickness=-300)
        s.image()
        return s

    def test_original_does_not_change(self):
        s = parabola()
        before = s.opd()
        moved = s.displaced('M1', dy=1, tilt_x=0.1)
        self.assertIsNot(moved, s)
        np.testing.assert_array_equal(s.opd(), before)
        self.assertGreater(np.nanstd(moved.opd() - before), 1)

    def test_decentred_parabola_moves_the_image_with_it(self):
        '''On axis a decentred paraboloid is still stigmatic, focus at (dx, dy)'''
        for dx, dy in ((0.0, 0.7), (-0.4, 0.0)):
            with self.subTest(dx=dx, dy=dy):
                moved = parabola().displaced('M1', dx=dx, dy=dy)
                x, y = moved.footprint('focus', n=16)
                np.testing.assert_allclose(x, dx, rtol=0, atol=1e-9)
                np.testing.assert_allclose(y, dy, rtol=0, atol=1e-9)
                # spot() is from the chief ray, not from the axis
                np.testing.assert_allclose(np.stack(moved.spot(n=16)), 0, rtol=0, atol=1e-9)
                self.assertLess(np.nanmax(np.abs(moved.opd())), 1e-3)

    def test_dz_of_a_mirror_is_a_defocus(self):
        '''The focus moves by dz. On the fixed image a ray from height h is at
        -dz h / (f - h^2/4f), and the OPD is -dz h^2 / (2 f^2)'''
        f, dz = 3000, 0.5
        moved = parabola(f=f).displaced('M1', dz=dz)
        hx, hy = pupil_points(600, 32)
        scale = -dz / (f - (hx**2 + hy**2) / (4 * f))
        x, y = moved.spot()
        np.testing.assert_allclose(x, scale * hx, rtol=0, atol=1e-9)
        np.testing.assert_allclose(y, scale * hy, rtol=0, atol=1e-9)
        xx, yy, _ = rt.square_grid(600, 64)
        defocus = -dz * (xx**2 + yy**2) / (2 * f**2) * NM_PER_MM
        coef = fit([np.ones_like(xx), defocus], moved.opd())[1]
        # paraxial formula: (h / 2f)^2 = 0.25% is neglected
        self.assertAlmostEqual(coef, 1.0, delta=0.005)

    def test_tilted_flat_mirror_turns_the_beam_by_twice_the_angle(self):
        '''Positive tilt about x sends the reflected beam to +y, about y to -x'''
        s = OpticalSystem('flat', pupil_diameter=100)
        s.mirror('M', thickness=-1000)
        s.image()
        a = 0.3
        shift = 1000 * np.tan(np.deg2rad(2 * a))
        for tilt, expected in (('tilt_x', (0, shift)), ('tilt_y', (-shift, 0)),
                               ('tilt_z', (0, 0))):
            with self.subTest(tilt):
                np.testing.assert_allclose(chief(s.displaced('M', **{tilt: a}), 'image'),
                                           expected, rtol=0, atol=1e-9)

    def test_only_the_displaced_surface_moves(self):
        '''Shift along its own (nominal) axes, then tilt about x, y, z'''
        s = self.tilted_system()
        moved = s.displaced('M', dx=1, dy=-2, dz=3, tilt_x=4, tilt_y=-5, tilt_z=6)
        self.assert_same_surfaces(moved, s, skip=('M',))
        nominal, new = s.surfaces()[1], moved.surfaces()[1]
        rx, ry, rz = np.deg2rad([4, -5, 6])
        tilt = rt.rotation_matrix(rx=rx) @ rt.rotation_matrix(ry=ry) @ rt.rotation_matrix(rz=rz)
        np.testing.assert_allclose(new.vertex, nominal.vertex + nominal.rot @ [1 * MM, -2 * MM,
                                                                              3 * MM],
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(new.rot, nominal.rot @ tilt, rtol=0, atol=1e-14)

    def test_second_displacement_starts_from_the_first(self):
        '''After a tilt, dy and dz are along the tilted axes; the rest stays'''
        s = self.tilted_system()
        moved = s.displaced('M', dz=2, tilt_x=10).displaced('M', dy=3, tilt_y=7)
        self.assert_same_surfaces(moved, s, skip=('M',))
        nominal, new = s.surfaces()[1], moved.surfaces()[1]
        first = rt.rotation_matrix(rx=np.deg2rad(10))
        step = np.array([0, 0, 2 * MM]) + first @ [0, 3 * MM, 0]
        np.testing.assert_allclose(new.vertex, nominal.vertex + nominal.rot @ step,
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(new.rot,
                                   nominal.rot @ first
                                   @ rt.rotation_matrix(ry=np.deg2rad(7)),
                                   rtol=0, atol=1e-14)

    def test_displacing_back_gives_the_nominal_system(self):
        s = self.tilted_system()
        opd = s.opd()
        for axis in ('dx', 'dy', 'dz', 'tilt_x', 'tilt_y', 'tilt_z'):
            with self.subTest(axis):
                back = s.displaced('M', **{axis: 2.0}).displaced('M', **{axis: -2.0})
                self.assert_same_surfaces(back, s)
                np.testing.assert_allclose(back.opd(), opd, rtol=0, atol=1e-4)


class TestKeck(unittest.TestCase):
    '''Keck telescope + AO relay, listing of test_ray_tracer.py (Keck AO Note 107),
    written with OpticalSystem and directly with the tracer.'''
    D_M1 = 10949.0

    def system(self):
        s = OpticalSystem('Keck', pupil_diameter=self.D_M1)
        oap = dict(radius=-3547.319, conic=-1.0)
        s.mirror('M1', radius=-34974, conic=-1.003683, thickness=-15394.985)
        s.mirror('M2', radius=-4737.916, conic=-1.644326, thickness=15394.985)
        s.plane('M1 vertex', thickness=2500.0)
        s.plane('refocus', thickness=-0.01267924)
        s.coord_break(tilt_x=-25, thickness=1773.672)
        s.mirror('OAP1', thickness=-87.17391, **oap)
        s.coord_break(dy=-786.4269, tilt_x=0.0001623095, thickness=-2034.405)
        s.coord_break(tilt_x=10)
        s.mirror('DM')
        s.coord_break(tilt_x=10, thickness=1687.269)
        s.coord_break(dy=786.4269, thickness=87.1739)
        s.mirror('OAP2', thickness=-87.1739, **oap)
        s.coord_break(dy=-786.4269, tilt_x=25)
        s.plane('back', thickness=-1860.886)
        s.coord_break(tilt_x=0.002510334)
        s.image()
        return s

    def tracer_surfaces(self):
        def cb(decenter_y, tilt_x):
            return rt.CoordBreak(decenter_y=decenter_y * MM, tilt_x=np.deg2rad(tilt_x))

        m1 = rt.Surface('M1', 'mirror', curv=-1 / (34974 * MM), conic=-1.003683)
        m2 = rt.Surface('M2', 'mirror', curv=-1 / (4737.916 * MM), conic=-1.644326)
        oap = dict(curv=-1 / (3547.319 * MM), conic=-1.0)
        listing = [                                     # (element, thickness [mm])
            (m1, -15394.985), (m2, 15394.985), (rt.Surface('M1 vertex', 'dummy'), 2500.0),
            (rt.Surface('refocus', 'dummy'), -0.01267924), (cb(0, -25), 1773.672),
            (rt.Surface('OAP1', 'mirror', **oap), -87.17391),
            (cb(-786.4269, 0.0001623095), -2034.405),
            (cb(0, 10), 0), (rt.Surface('DM', 'mirror'), 0), (cb(0, 10), 1687.269),
            (cb(786.4269, 0), 87.1739), (rt.Surface('OAP2', 'mirror', **oap), -87.1739),
            (cb(-786.4269, 25), 0), (rt.Surface('back', 'dummy'), -1860.886),
            (cb(0, 0.002510334), 0), (rt.Surface('image', 'dummy'), 0)]
        return rt.build_sequential([(el, t * MM) for el, t in listing])

    def test_opd_is_the_one_of_the_tracer(self):
        surfaces = self.tracer_surfaces()
        optics = surfaces[:[s.name for s in surfaces].index('OAP2') + 1]
        field = (10 * ARCSEC_DEG, 20 * ARCSEC_DEG)
        direction = np.array([*np.tan(np.deg2rad(field)), 1.0])
        direction /= np.linalg.norm(direction)

        def rays(x, y):
            return rt.ngs_rays(x * MM, y * MM, direction, back=100.0)

        zero = np.zeros(1)
        out, _ = rt.trace(rays(*pupil_points(self.D_M1, 32)), optics)
        chief_out, _ = rt.trace(rays(zero, zero), optics)
        _, hits = rt.trace(rays(zero, zero), surfaces)
        expected = rt.opd_reference_sphere(out, chief_out, hits[-1].P[0]) * 1e9

        opd = self.system().opd(field, n=32)
        xx, yy, _ = rt.square_grid(self.D_M1, 32)
        inside = np.hypot(xx, yy) <= self.D_M1 / 2
        self.assertGreater(np.std(expected), 5)         # not a map of zeros (7 nm)
        # rounding of paths of ~40 m: the tracer alone changes by 1e-4 nm
        # when only the start of the rays changes
        np.testing.assert_allclose(opd[inside], expected, rtol=0, atol=1e-3)

    def test_dm_vertex_is_the_one_printed_by_zemax(self):
        dm = next(s for s in self.system().surfaces() if s.name == 'DM')
        np.testing.assert_allclose(dm.vertex / MM, [0, -859.771509, 2517.032270],
                                   rtol=0, atol=3e-4)


class TestUnits(unittest.TestCase):
    '''Coefficients in mm: sag of the built surface (metres) against the formula'''

    def check(self, system, formula):
        x = np.array([0.0, 30.0, -40.0, 25.0])
        y = np.array([0.0, 20.0, 35.0, -45.0])
        sag = system.surfaces()[0].sag(x * MM, y * MM) / MM
        np.testing.assert_allclose(sag, formula(x, y), rtol=1e-12, atol=1e-14)

    def test_conic_and_asphere(self):
        radius, conic, a = -500.0, -0.6, [2e-4, -3e-8, 5e-12]

        def formula(x, y):
            r2 = x**2 + y**2
            base = r2 / radius / (1 + np.sqrt(1 - (1 + conic) * r2 / radius**2))
            return base + a[0] * r2 + a[1] * r2**2 + a[2] * r2**3

        for kind in ('mirror', 'lens'):
            with self.subTest(kind):
                s = OpticalSystem('a', pupil_diameter=100)
                getattr(s, kind)('A', radius=radius, conic=conic, asphere=a)
                self.check(s, formula)

    def test_zernike_and_xy(self):
        s = OpticalSystem('z', pupil_diameter=100)
        s.mirror('Z', zernike={2: 0.01, 4: -0.02}, xy={(2, 1): 0.03}, norm_radius=80)

        def formula(x, y):
            u, v = x / 80, y / 80
            return (0.01 * 2 * u - 0.02 * np.sqrt(3) * (2 * (u**2 + v**2) - 1)
                    + 0.03 * u**2 * v)

        self.check(s, formula)


class TestErrors(unittest.TestCase):

    def assert_error(self, message, function, *args, **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            function(*args, **kwargs)

    def test_bad_descriptions(self):
        s = parabola()
        self.assert_error('pupil_diameter', OpticalSystem, 'x', pupil_diameter=0)
        self.assert_error('image must be the last', s.plane, 'after')
        self.assert_error('image must be the last', s.coord_break, tilt_x=1)
        s = OpticalSystem('x', pupil_diameter=10)
        s.plane('A')
        self.assert_error('already a surface', s.mirror, 'A')
        self.assert_error('radius cannot be 0', s.mirror, 'B', radius=0)
        self.assert_error('norm_radius', s.mirror, 'B', zernike={4: 1e-3})
        self.assert_error('norm_radius', s.lens, 'B', xy={(2, 0): 1e-3})
        self.assert_error('order', s.coord_break, order=2)
        self.assert_error('unknown glass', s.lens, 'B', glass='BK8')
        self.assertEqual(len(s.rows), 1)                # nothing was added

    def test_wrong_refractive_index(self):
        s = OpticalSystem('x', pupil_diameter=10)
        for glass in (True, False, np.inf, np.nan, 0, -1.5):
            with self.subTest(glass=glass):
                self.assert_error('refractive index', s.lens, 'L', glass=glass)
        self.assertEqual(s.rows, [])                    # nothing was added

    def test_glass_and_wavelength(self):
        for message, wavelength in (('needs the wavelength', None), ('outside', 5.0)):
            with self.subTest(wavelength=wavelength):
                s = OpticalSystem('x', pupil_diameter=10, wavelength=wavelength)
                s.lens('L', radius=100, thickness=5, glass='N-BK7')
                self.assert_error(message, s.surfaces)

    def test_missing_image_surface_or_optics(self):
        s = OpticalSystem('x', pupil_diameter=10)
        self.assert_error('no image', s.spot)
        s.mirror('M', radius=-100, thickness=-50)
        self.assert_error('no image', s.spot)
        self.assert_error('no image', s.opd)
        # image on the mirror: the reference sphere has no radius (zero but for the rounding)
        for diameter, radius in ((100, -1000), (10, -100), (1000, -1400)):
            on_mirror = OpticalSystem('x', pupil_diameter=diameter)
            on_mirror.mirror('M', radius=radius)
            on_mirror.image()
            self.assert_error('image is on the last curved surface', on_mirror.opd)
        self.assert_error("no surface named 'N'", s.footprint, 'N')
        self.assert_error("no surface named 'N'", s.displaced, 'N', dy=1)
        self.assert_error('view', s.plot_layout, view='xy')
        s = OpticalSystem('x', pupil_diameter=10)
        self.assert_error('no surfaces', s.plot_layout)
        s.image()
        self.assert_error('no mirror or lens', s.opd)

    def test_no_ray_reaches_a_surface(self):
        '''Wrong sign of the thickness after M1: M2 is behind the light'''
        s = OpticalSystem('x', pupil_diameter=100)
        s.mirror('M1', radius=-6000, conic=-1, thickness=2250)
        s.mirror('M2', radius=-2000, thickness=-3000)
        s.image()
        self.assert_error("no ray reaches 'M2'", s.spot)

    def test_lost_rays_warn_and_are_nan(self):
        '''Sphere of radius 400 with a beam of radius 500: rays at r > 400 miss'''
        s = OpticalSystem('x', pupil_diameter=1000)
        s.mirror('M1', radius=-400, thickness=-200)
        s.image()
        hx, hy = pupil_points(1000, 16)
        with self.assertWarnsRegex(UserWarning, "lost, the first ones at 'M1'"):
            x, y = s.footprint('M1', n=16)
        np.testing.assert_array_equal(np.isnan(x), np.hypot(hx, hy) > 400)
        np.testing.assert_array_equal(np.isnan(y), np.isnan(x))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            opd = s.opd(n=16)
        xx, yy, _ = rt.square_grid(1000, 16)
        self.assertTrue(np.isnan(opd[np.hypot(xx, yy) > 400]).all())
        self.assertTrue(np.isfinite(opd[np.hypot(xx, yy) < 200]).all())


class TestTableAndPlots(unittest.TestCase):

    def tearDown(self):
        plt.close('all')

    def table_lines(self, system):
        out = io.StringIO()
        with redirect_stdout(out):
            system.table()
        return out.getvalue().splitlines()

    def test_table(self):
        s = cassegrain('classical')
        s.rows.pop()
        s.coord_break(tilt_x=5)
        s.image('focus')
        nominal = self.table_lines(s)
        self.assertEqual(len(nominal), 2 + 4)           # title, header, one per surface
        self.assertIn('tilt_x 5', nominal[4])
        moved = self.table_lines(s.displaced('M2', dy=0.5))
        self.assertIn('DISPLACED: dy 0.5', moved[3])
        self.assertEqual([line for line in moved if 'DISPLACED' in line], [moved[3]])
        self.assertNotIn('DISPLACED', ''.join(self.table_lines(s)))

    def test_plots_use_the_given_axes(self):
        s = cassegrain('classical')
        field = (0.0, 0.1)
        for name in ('plot_layout', 'plot_spot', 'plot_opd'):
            with self.subTest(name):
                _, ax = plt.subplots()
                self.assertIs(getattr(s, name)(field, ax=ax), ax)
                self.assertIsInstance(getattr(s, name)(field), plt.Axes)

    def test_layout_with_lost_rays(self):
        '''Sphere of radius 400, beam of radius 500: the outer rays miss it. The drawing
        covers the image at z = -200, the mirror (sag < 400) and a short piece before them'''
        s = OpticalSystem('x', pupil_diameter=1000)
        s.mirror('M1', radius=-400, thickness=-200)
        s.image()
        with self.assertWarnsRegex(UserWarning, 'rays of 7 are lost'):
            ax = s.plot_layout(n_rays=7)
        self.assertLessEqual(ax.dataLim.xmin, -200)
        self.assertLess(ax.dataLim.width, 500)                  # [mm]

    def test_plotted_data(self):
        s = cassegrain('classical')
        field = (0.0, 0.1)
        x, y = s.spot(field)
        points = s.plot_spot(field).lines[0]                # in um
        np.testing.assert_allclose(points.get_xdata(), x * 1e3)
        np.testing.assert_allclose(points.get_ydata(), y * 1e3)
        image = s.plot_opd(field).images[0]
        np.testing.assert_array_equal(image.get_array().filled(np.nan), s.opd(field))
        self.assertEqual(list(image.get_extent()), [-500, 500, -500, 500])
        for view in ('yz', 'xz'):
            with self.subTest(view):
                ax = s.plot_layout(field, view=view, n_rays=5)
                self.assertEqual([t.get_text() for t in ax.texts], ['M1', 'M2', 'focus'])
                self.assertEqual(ax.get_ylabel(), f'{view[0]} [mm]')


class TestIdealLens(unittest.TestCase):

    def lens(self, f, distance, **kwargs):
        s = OpticalSystem('ideal', pupil_diameter=40, **kwargs)
        s.ideal_lens('L', f, thickness=distance)
        s.image()
        return s

    def test_image_height_is_f_tan_theta(self):
        '''All the rays of a star cross the focal plane in one point: no OPD'''
        f = 100.0
        s = self.lens(f, f)
        for field in ((0.0, 0.0), (0.0, 5.0), (-3.0, 2.0)):
            with self.subTest(field=field):
                x, y = s.footprint('image', field, n=16)
                expected = f * np.tan(np.deg2rad(field))
                np.testing.assert_allclose(x, expected[0], rtol=0, atol=1e-9)
                np.testing.assert_allclose(y, expected[1], rtol=0, atol=1e-9)
                self.assertLess(np.nanmax(np.abs(s.opd(field))), 1e-3)

    def test_collimates_a_source_in_its_focus(self):
        '''After the lens the rays are parallel to the chief ray'''
        f, distance = 200.0, 500.0
        s = self.lens(f, distance, object_distance=f)
        hx, hy = pupil_points(40, 16)
        for field in ((0.0, 0.0), (1.0, -2.0)):
            with self.subTest(field=field):
                tan = np.tan(np.deg2rad(field))
                x, y = s.footprint('image', field, n=16)
                np.testing.assert_allclose(x, hx + distance * tan[0], rtol=0, atol=1e-9)
                np.testing.assert_allclose(y, hy + distance * tan[1], rtol=0, atol=1e-9)

    def test_negative_lens_diverges(self):
        '''Parallel rays leave as if they came from the focus: height h (1 + d/|f|)'''
        s = self.lens(-100.0, 50.0)
        hx, hy = pupil_points(40, 8)
        x, y = s.footprint('image', n=8)
        np.testing.assert_allclose(x, 1.5 * hx, rtol=0, atol=1e-9)
        np.testing.assert_allclose(y, 1.5 * hy, rtol=0, atol=1e-9)


class TestIdealLensWarning(unittest.TestCase):
    '''Ideal lenses form a perfect image, so all the OPD on axis is false. The warning gives
    its peak to valley'''

    def run_opd(self, system, field=(0.0, 0.0)):
        '''Peak to valley of opd() [nm], the map, the warnings [(text, value in nm)]'''
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            opd = system.opd(field)
        messages = [str(w.message) for w in caught]
        self.assertLessEqual(len(set(messages)), 1, messages)
        found = [(text, float(text.split('about ')[1].split(' nm')[0])) for text in messages]
        return np.nanmax(opd) - np.nanmin(opd), opd, found

    def test_finite_conjugates_on_and_off_axis(self):
        '''Lens f = 500, object and image at a = 1000: the spot is a point B, so all the OPD
        is false. It is |P-A| + lens(P) + |P-B|, minus the same through the centre, A being
        the source. The lens adds |F| - |F-P| - d.P, with F = f (dx, dy, dz) / dz and d
        along P - A. On axis this is r^4 / (4 a^3) = 5.2 nm, below the 10 nm of the warning'''
        f, a = 500.0, 1000.0
        s = OpticalSystem('x', pupil_diameter=24, object_distance=a)
        s.ideal_lens('L', f, thickness=a)
        s.image()
        x, y = pupil_points(24, 64)
        p = np.stack([np.append(x, 0.0), np.append(y, 0.0), np.zeros(x.size + 1)], axis=1)
        xx, yy, _ = rt.square_grid(24, 64)
        inside = np.hypot(xx, yy) <= 12
        for angle, rough, warns in ((0.0, 5.2, False), (1.0, 59.2, True), (5.0, 291.6, True)):
            with self.subTest(angle=angle):
                source = -a * np.array([0.0, np.tan(np.deg2rad(angle)), 1.0])
                image = -source                                 # magnification -1
                d = (p - source) / np.linalg.norm(p - source, axis=1)[:, None]
                focus = f * d / d[:, 2:]
                path = (np.linalg.norm(p - source, axis=1) + np.linalg.norm(focus, axis=1)
                        - np.linalg.norm(focus - p, axis=1) - np.sum(d * p, axis=1)
                        + np.linalg.norm(image - p, axis=1))
                expected = (path[:-1] - path[-1]) * NM_PER_MM   # last point: the centre
                pv, opd, found = self.run_opd(s, (0.0, angle))
                np.testing.assert_allclose(opd[inside], expected, rtol=0, atol=1e-3)
                self.assertAlmostEqual(np.ptp(expected), rough, delta=0.1)
                self.assertEqual(len(found) > 0, warns, found)
                if warns:
                    self.assertIn('peak to valley, tilt included', found[0][0])
                    self.assertAlmostEqual(found[0][1], pv, delta=1.0)

    def test_telescope_collimator_camera(self):
        '''D = 8 m, F = 120 m, collimator and camera f = 1500. Only the collimator has a
        source at a finite distance. On axis the beam on it has r = 50 mm: r^4 / (4 f^3)'''
        s = OpticalSystem('relay', pupil_diameter=8000)
        s.ideal_lens('telescope', 120000, thickness=121500)
        s.ideal_lens('collimator', 1500, thickness=1500)
        s.ideal_lens('camera', 1500, thickness=1500)
        s.image()
        for arcsec in (0.0, 60.0):
            with self.subTest(arcsec=arcsec):
                pv, _, found = self.run_opd(s, (0.0, arcsec * ARCSEC_DEG))
                self.assertIn("'collimator'", found[0][0])
                self.assertAlmostEqual(found[0][1] / pv, 1.0, delta=0.01)
                if arcsec == 0:
                    # the outer rays of the grid are just inside the edge
                    self.assertAlmostEqual(pv / (50**4 / (4 * 1500**3) * NM_PER_MM), 1.0,
                                           delta=0.02)
                else:
                    self.assertAlmostEqual(pv, 891, delta=2)

    def test_no_warning_far_off_axis_or_with_small_false_opd(self):
        s = OpticalSystem('one', pupil_diameter=40)
        s.ideal_lens('L', 100, thickness=100)
        s.image()
        for field in ((1.0, -1.0), (-20.0, 20.0)):
            with self.subTest(field=field):
                pv, _, found = self.run_opd(s, field)
                self.assertEqual(found, [])
                self.assertLess(pv, 1e-3)
        with self.subTest('three lenses, small beam'):
            s = OpticalSystem('three', pupil_diameter=10)
            s.ideal_lens('L1', 500, thickness=600)
            s.ideal_lens('L2', 100, thickness=100)
            s.ideal_lens('L3', 100, thickness=100)
            s.image()
            pv, _, found = self.run_opd(s)
            self.assertEqual(found, [])
            self.assertLess(pv, 1.0)

    def opd_and_warnings(self, second=None, thickness=500, field=(0, 0), **kwargs):
        s = OpticalSystem('lenses', pupil_diameter=50, **kwargs)
        s.ideal_lens('L1', 500, thickness=thickness)
        if second is not None:
            s.ideal_lens('L2', 400, thickness=300)
            s.ideal_lens('L3', second, thickness=second)
        s.image()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            opd = s.opd(field, n=200)               # many points, to be close to the edge
        return np.nanmax(np.abs(opd)), [str(w.message) for w in caught]

    def test_value(self):
        for name, kwargs in (('collimator', dict(thickness=900, second=400)),
                             ('source at 1 m', dict(thickness=1000, object_distance=1000))):
            with self.subTest(name):
                false_opd, messages = self.opd_and_warnings(**kwargs)
                self.assertEqual(len(messages), 1, messages)
                value = float(messages[0].split('about ')[1].split(' nm')[0])
                self.assertGreater(value, 50)
                self.assertAlmostEqual(value / false_opd, 1, delta=0.03)

    def test_no_warning_if_collimated(self):
        for field in ((0, 0), (0.5, -1)):
            false_opd, messages = self.opd_and_warnings(field=field)
            self.assertEqual(messages, [])
            self.assertLess(false_opd, 1e-3)


class TestReferenceRadius(unittest.TestCase):
    '''Radius of the sphere of the OPD: from the last curved surface to the image, a path L in
    a medium of index n counting as L n_image / n'''

    def radius_and_opd(self, system, last_curved, field, expected_radius):
        '''reference_radius() [mm], opd() and the OPD of the tracer with the expected radius'''
        surfaces = system.surfaces()
        direction = np.array([*np.tan(np.deg2rad(field)), 1.0])
        direction /= np.linalg.norm(direction)
        diameter = system.pupil_diameter

        def rays(x, y):
            return rt.ngs_rays(x * MM, y * MM, direction, back=1.0)

        zero = np.zeros(1)
        out, _ = rt.trace(rays(*pupil_points(diameter, 32)), surfaces[:-1])
        chief_out, _ = rt.trace(rays(zero, zero), surfaces[:-1])
        _, hits = rt.trace(rays(zero, zero), surfaces)
        expected = rt.opd_reference_sphere(out, chief_out, hits[-1].P[0],
                                           None if expected_radius is None
                                           else expected_radius * MM) * 1e9
        xx, yy, _ = rt.square_grid(diameter, 32)
        opd = system.opd(field, n=32)[np.hypot(xx, yy) <= diameter / 2]
        np.testing.assert_allclose(opd, expected, rtol=0, atol=1e-4)
        return optical_system.reference_radius(surfaces, hits, last_curved) / MM

    def test_image_inside_the_glass(self):
        '''One sphere, R = 50, n = 1.5: paraxial focus at n R / (n - 1) = 150. The default
        sphere of the tracer goes through the vertex, where the chief ray meets the surface'''
        s = OpticalSystem('rod', pupil_diameter=30)
        s.lens('front', radius=50, thickness=150, glass=1.5)
        s.image()
        for field in ((0.0, 0.0), (0.0, 3.0)):
            with self.subTest(field=field):
                radius = self.radius_and_opd(s, 0, field, None)
                if field == (0.0, 0.0):
                    self.assertAlmostEqual(radius, 150, delta=1e-9)

    def test_flat_face_before_the_image(self):
        '''Plano-convex, R = 50, n = 1.8, 80 of glass and 32.5 / 1.8 of air: in air the
        radius is 80 / 1.8 + 32.5 / 1.8 = 62.5'''
        s = OpticalSystem('plano-convex', pupil_diameter=20)
        s.lens('front', radius=50, thickness=80, glass=1.8)
        s.lens('back', thickness=32.5 / 1.8)
        s.image()
        self.assertAlmostEqual(self.radius_and_opd(s, 0, (0.0, 0.0), 62.5), 62.5, delta=1e-9)

    def test_folded_path_in_air(self):
        '''Only mirrors: the radius is the length of the path, 200 + 300'''
        s = OpticalSystem('folded', pupil_diameter=100)
        s.mirror('M1', radius=-1000, conic=-1, thickness=-200)
        s.coord_break(tilt_x=45)
        s.mirror('fold')
        s.coord_break(tilt_x=45, thickness=300)
        s.image()
        self.assertAlmostEqual(self.radius_and_opd(s, 0, (0.0, 0.0), 500), 500, delta=1e-9)


class TestFiniteDistance(unittest.TestCase):

    def test_field_is_the_angle_of_the_central_ray(self):
        '''Source at s: after a path d the ray from h is at h (1 + d/s) + d tan(theta)'''
        d = 500.0
        field = (2.0, -3.0)
        tan = np.tan(np.deg2rad(field))
        hx, hy = pupil_points(40, 8)
        for distance in (20.0, 1000.0, np.inf):
            with self.subTest(distance=distance):
                s = OpticalSystem('x', pupil_diameter=40, object_distance=distance)
                s.plane('pupil', thickness=d)
                s.image()
                x, y = s.footprint('image', field, n=8)
                np.testing.assert_allclose(x, hx * (1 + d / distance) + d * tan[0],
                                           rtol=0, atol=1e-9)
                np.testing.assert_allclose(y, hy * (1 + d / distance) + d * tan[1],
                                           rtol=0, atol=1e-9)
                np.testing.assert_allclose(chief(s, 'image', field), d * tan, rtol=0, atol=1e-9)

    def test_conjugate_points_of_a_mirror(self):
        '''1/s + 1/s' = 1/f: f = 1000, s = 3000 gives s' = 1500, magnification -1/2'''
        s = OpticalSystem('mirror', pupil_diameter=1, object_distance=3000)
        s.mirror('M', radius=-2000, thickness=-1500)
        s.image()
        x, y = s.footprint('image', n=8)
        # paraxial: the spherical aberration of a 1 mm pupil is below 1e-7 mm
        self.assertLess(np.nanmax(np.hypot(x, y)), 1e-7)
        np.testing.assert_allclose(chief(s, 'image', (0.0, 0.1)),
                                   [0, 1500 * np.tan(np.deg2rad(0.1))], rtol=0, atol=1e-9)

    def test_ellipsoid_is_perfect_between_its_foci(self):
        '''Foci at s and s' from the vertex: R = 2 s s' / (s + s'), k = -e^2 with
        e = (s - s') / (s + s')'''
        near, far = 1000, 3000
        for source, image in ((far, near), (near, far)):
            with self.subTest(source=source):
                s = OpticalSystem('ellipsoid', pupil_diameter=400, object_distance=source)
                s.mirror('M', radius=-1500, conic=-0.25, thickness=-image)
                s.image()
                x, y = s.footprint('image', n=16)
                np.testing.assert_allclose(x, 0, rtol=0, atol=1e-9)
                np.testing.assert_allclose(y, 0, rtol=0, atol=1e-9)
                self.assertLess(np.nanmax(np.abs(s.opd())), 1e-3)


class TestCurvedImage(unittest.TestCase):

    def test_hit_points_are_on_the_surface(self):
        '''x^2 + y^2 + (1 + k) z^2 = 2 R z, after a lens of f = 100 mm'''
        for radius, conic in ((-80.0, 0.0), (60.0, -1.0), (-80.0, 0.5)):
            with self.subTest(radius=radius, conic=conic):
                s = OpticalSystem('curved', pupil_diameter=20)
                s.ideal_lens('L', 100, thickness=100)
                s.image('field', radius=radius, conic=conic)
                surfaces = s.surfaces()
                direction = np.array([0.0, np.tan(np.deg2rad(8)), 1.0])     # toward +z
                rays = rt.ngs_rays(*(p * MM for p in pupil_points(20, 8)),
                                   direction / np.linalg.norm(direction))
                _, hits = rt.trace(rays, surfaces)
                x, y, z = hits[-1].p.T / MM
                np.testing.assert_allclose(x**2 + y**2 + (1 + conic) * z**2, 2 * radius * z,
                                           rtol=0, atol=1e-9)
                self.assertGreater(np.abs(z).min(), 0.5)        # not the flat plane
                # footprint() gives the x, y of the same points
                fx, fy = s.footprint('field', (0.0, 8.0), n=8)
                np.testing.assert_allclose([fx, fy], [x, y], rtol=0, atol=1e-9)

    def test_sphere_centred_on_the_lens(self):
        '''The chief ray at theta crosses the sphere of radius f centred on the lens
        at f (sin(theta), cos(theta)); vertex of the sphere on the axis at f'''
        f, theta = 100.0, 8.0
        s = OpticalSystem('curved', pupil_diameter=20)
        s.ideal_lens('L', f, thickness=f)
        s.image('field', radius=-f)
        np.testing.assert_allclose(chief(s, 'field', (0.0, theta)),
                                   [0, f * np.sin(np.deg2rad(theta))], rtol=0, atol=1e-9)


class TestNewErrorsAndTable(unittest.TestCase):

    def test_wrong_values(self):
        for distance in (0.0, -10.0, np.nan):
            with self.subTest(object_distance=distance):
                with self.assertRaisesRegex(ValueError, 'object_distance'):
                    OpticalSystem('x', pupil_diameter=10, object_distance=distance)
        s = OpticalSystem('x', pupil_diameter=10)
        for focal in (0.0, np.inf, -np.inf, np.nan):
            with self.subTest(focal=focal):
                with self.assertRaisesRegex(ValueError, 'focal'):
                    s.ideal_lens('L', focal)
        with self.assertRaisesRegex(ValueError, 'radius cannot be 0'):
            s.image(radius=0)
        self.assertEqual(s.rows, [])                    # nothing was added

    def test_table_shows_source_and_curved_image(self):
        s = OpticalSystem('x', pupil_diameter=10, object_distance=2500)
        s.ideal_lens('L', 100, thickness=100)
        s.image('field', radius=-80)
        out = io.StringIO()
        with redirect_stdout(out):
            s.table()
        title, _, lens, image = out.getvalue().splitlines()
        self.assertIn('source at 2500 mm', title)
        self.assertIn('focal 100', lens)
        self.assertIn('-80', image)


class TestSourceRaysOnTheSphere(unittest.TestCase):

    def test_radius_of_minus_ten_pupil_radii(self):
        '''The rays start 10 pupil diameters away, here 2 R: on the sphere of the mirror.
        Spherical aberration at the paraxial focus: r^4 / (4 R^3).'''
        opd = {}
        for r_curv in (5000, 5001):
            s = OpticalSystem('sphere', pupil_diameter=1000)
            s.mirror('M1', radius=-r_curv, thickness=-r_curv / 2)
            s.image()
            opd[r_curv] = s.opd()
        xx, yy, _ = rt.square_grid(1000, 64)
        r = np.hypot(xx, yy)
        np.testing.assert_array_equal(np.isfinite(opd[5000]), r <= 500)
        expected = r[r <= 500].max()**4 / (4 * 5000**3) * NM_PER_MM
        self.assertAlmostEqual(np.nanmax(opd[5000]) - np.nanmin(opd[5000]), expected,
                               delta=0.02 * expected)
        # R^-3: 0.06% of 1.2e5 nm
        self.assertLess(np.nanmax(np.abs(opd[5000] - opd[5001])), 100)


if __name__ == '__main__':
    unittest.main()
