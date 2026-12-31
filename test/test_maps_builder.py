'''
make_traced_maps (specula/lib/ray_tracing/maps_builder.py) against optics formulas:
ideal afocal relay, relay with off-axis parabolas, displaced and tilted DMs, OPD of
Cassegrain and parabola, errors; plus OpticalSystem.nominal().

In OpticalSystem: millimetres and degrees, the field has the opposite sign of the SPECULA
star direction. In the maps: metres on the sky side, OPD in nm.

The maps are computed on CPU in double precision: no cpu_and_gpu here.
'''
import specula
specula.init(-1, precision=0)

import copy
import io
import re
import unittest
import warnings
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from specula import cpuArray
from specula.data_objects.layer import Layer
from specula.data_objects.simul_params import SimulParams
from specula.data_objects.source import Source
from specula.lib.ray_tracing import maps_builder
from specula.lib.ray_tracing.maps_builder import make_traced_maps
from specula.lib.ray_tracing.optical_system import OpticalSystem
from specula.processing_objects.atmo_propagation import AtmoPropagation
from specula.processing_objects.traced_atmo_propagation import TracedAtmoPropagation

MM = 1e-3
ASEC2RAD = np.pi / 180 / 3600
N = 32                                  # pixels of the pupil
PITCH = 8.0 / N                         # [m], telescope of 8 m
DMS = {'DM0': 0.0, 'DM5': 5000.0}
# name: (r [arcsec], phi [deg], distance [m]); x and y of the directions are different
SOURCES = {'axis': (0.0, 0.0, np.inf), 'off': (60.0, 25.0, np.inf), 'lgs': (45.0, 200.0, 90e3)}
ON_AXIS = {'axis': SOURCES['axis']}


def pixels(n=N, pitch=PITCH):
    '''Positions x, y [m] of the pixel centres'''
    c = (np.arange(n) - (n - 1) / 2) * pitch
    return np.meshgrid(c, c)


def theta_xy(source):
    r, phi, _ = source
    return r * ASEC2RAD * np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi))])


def ideal_coords(source, altitude):
    '''(x, y) = theta * h + c * x_pixel, c = 1 - h / distance. Shape (2, N, N)'''
    theta = theta_xy(source)
    cone = 1 - altitude / source[2]
    x, y = pixels()
    return np.stack([theta[0] * altitude + cone * x, theta[1] * altitude + cone * y])


def lit_pixels(n=N, pitch=PITCH, radius=4.0):
    x, y = pixels(n, pitch)
    return np.hypot(x, y) <= radius


LIT = lit_pixels()


def rotation(angle_deg):
    a = np.radians(angle_deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def ideal_relay(fold_before=False, fold_after=False, dm0_break=None, dm0_tilt=None,
                object_distance=np.inf):
    '''Telescope F = 80 m, D = 8 m and collimator f = 0.8 m, ideal lenses: magnification 100.
    Pupil image at f + f^2/F = 808 mm from the collimator; 5 km are at
    5e6 * (f/F)^2 = 500 mm before it.

    fold_before/after: 45 deg flat mirror before DM5 / after DM0.
    dm0_break: tilts of a coordinate break before DM0, undone after it.
    dm0_tilt: ('tilt_x' or 'tilt_y', angle) makes DM0 a mirror hit at that angle.
    '''
    s = OpticalSystem('ideal relay', pupil_diameter=8000, object_distance=object_distance)
    s.ideal_lens('telescope', 80000, thickness=80800)
    sign = 1            # of the thicknesses, it changes at each mirror

    def fold(name, tilt, before, after):
        nonlocal sign
        s.coord_break(thickness=sign * before)     # along the beam, before the tilt
        s.coord_break(**tilt)
        s.mirror(name)
        sign = -sign
        s.coord_break(thickness=sign * after, **tilt)

    if fold_before:
        s.ideal_lens('collimator', 800, thickness=100)
        fold('fold1', dict(tilt_x=45), 0, 208)
    else:
        s.ideal_lens('collimator', 800, thickness=308)
    s.plane('DM5', thickness=sign * 500)

    if dm0_tilt is not None:
        axis, angle = dm0_tilt
        fold('DM0', {axis: angle}, 0, 200)
    else:
        tilts = dm0_break or {}
        s.coord_break(**tilts)
        s.plane('DM0')
        s.coord_break(**{axis: -angle for axis, angle in tilts.items()})
        if fold_after:
            fold('fold2', dict(tilt_y=45), 50, 150)
        else:
            s.coord_break(thickness=sign * 200)
    s.ideal_lens('camera', 500, thickness=sign * 500)
    s.image()
    return s


def build(system, sources=None, dms=None, n=N, pitch=PITCH, verbose=False, **kwargs):
    return make_traced_maps(system, SOURCES if sources is None else sources,
                            DMS if dms is None else dms, n, pitch, verbose=verbose, **kwargs)


def build_relay(system=None, **kwargs):
    '''The OPD of the ideal lenses is not exact in the tracer: the two warnings are expected'''
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*(out of focus|not collimated)')
        return build(ideal_relay() if system is None else system, **kwargs)


class TestIdealRelay(unittest.TestCase):

    def assert_ideal(self, maps, sources=SOURCES, where=LIT):
        '''Within 1 um. The pixels without light are not traced: they keep the ideal position'''
        for i, (name, source) in enumerate(sources.items()):
            for k, altitude in enumerate((0.0, *DMS.values())):
                with self.subTest(source=name, surface=maps.surface_names[k]):
                    # surface 0 is the pupil: x_pixel for every source
                    expected = np.stack(pixels()) if k == 0 else ideal_coords(source, altitude)
                    np.testing.assert_allclose(maps.coords[i, k][:, where], expected[:, where],
                                               rtol=0, atol=1e-6)

    def test_coords_intensity_and_weight(self):
        maps = build_relay()
        self.assertEqual(maps.source_names, list(SOURCES))
        self.assertEqual(maps.surface_names, ['pupil', 'DM0', 'DM5'])
        np.testing.assert_array_equal(maps.surface_heights, [0, 0, 5000])
        np.testing.assert_array_equal(maps.source_heights, [np.inf, np.inf, 90e3])
        np.testing.assert_array_equal(maps.source_polar_coordinates,
                                      [s[:2] for s in SOURCES.values()])
        self.assert_ideal(maps, where=np.ones_like(LIT))
        for intensity in maps.intensity:
            np.testing.assert_allclose(intensity, LIT, rtol=0, atol=1e-6)
        # The DMs are planes. A star at theta crosses them at the angle 100 theta, and the ray of
        # a source at the distance H through x_pupil at 100 (theta - x_pupil / H):
        # weight = cos(angle)
        x_y = np.stack(pixels())                                        # (2, N, N)
        for i, (name, source) in enumerate(SOURCES.items()):
            with self.subTest(name):
                slope = 100 * (theta_xy(source)[:, None, None] - x_y / source[2])
                expected = 1 / np.sqrt(1 + np.sum(slope**2, axis=0))    # (N, N)
                for k in (1, 2):
                    np.testing.assert_allclose(maps.weight[i, k][LIT], expected[LIT],
                                               rtol=0, atol=1e-9)
        np.testing.assert_array_equal(maps.weight[:, 0], 1)

    def test_break_turned_and_extra_mirrors_do_not_change_the_maps(self):
        for name, kwargs in dict(fold_before=dict(fold_before=True),
                                 fold_after=dict(fold_after=True),
                                 both=dict(fold_before=True, fold_after=True)).items():
            with self.subTest(name):
                system = ideal_relay(**kwargs)
                # the folds are there: the image faces another direction
                self.assertFalse(np.allclose(system.surfaces()[-1].rot, np.eye(3)))
                self.assert_ideal(build_relay(system))

    def test_axes_of_the_dm_turned_or_mirrored_are_removed(self):
        '''Axes of DM0 turned about z, or about y by 180 deg (x reversed: mirrored)'''
        for name, kwargs, mirrored in (('turned', dict(dm0_break={'tilt_z': 30.0}), False),
                                       ('mirrored', dict(dm0_break={'tilt_y': 180.0}), True)):
            with self.subTest(name):
                system = ideal_relay(**kwargs)
                difference = np.subtract(system.footprint('DM0', (0.01, 0.02), n=4),
                                         ideal_relay().footprint('DM0', (0.01, 0.02), n=4))
                self.assertGreater(np.nanmax(np.abs(difference)), 1)          # [mm]
                out = io.StringIO()
                with redirect_stdout(out):
                    maps = build_relay(system, verbose=True)
                line = re.search(r'^DM0: .*$', out.getvalue(), re.MULTILINE)[0]
                self.assertEqual(line.endswith('mirrored'), mirrored)
                self.assert_ideal(maps)

    def test_warning_on_the_opd_of_the_collimator(self):
        '''False OPD r^4 / (4 f^3) from the centre to the edge: r = 40 mm, f = 800 mm,
        1250 nm. The outer rays of the grid are just inside the edge'''
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            build(ideal_relay(), sources=ON_AXIS)
        messages = [str(w.message) for w in caught if 'not collimated' in str(w.message)]
        self.assertEqual(len(messages), 1, messages)
        self.assertIn("'collimator'", messages[0])
        value = float(re.search(r'(\d+) nm peak to valley, tilt included', messages[0])[1])
        self.assertAlmostEqual(value / (40**4 / (4 * 800**3) * 1e6), 1, delta=0.02)

    def test_no_dm(self):
        maps = build_relay(dms={})
        self.assertEqual(maps.surface_names, ['pupil'])
        np.testing.assert_allclose(maps.coords[0, 0], np.stack(pixels()), rtol=0, atol=1e-6)

    def test_magnification_given_by_hand(self):
        '''DM position times magnification: 110 instead of 100 scales the DM coords by 1.1'''
        default = build_relay()
        maps = build_relay(magnification={'DM5': 110.0})
        np.testing.assert_allclose(maps.coords[:, 2][..., LIT], 1.1 * default.coords[:, 2][..., LIT],
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(maps.coords[:, :2], default.coords[:, :2], rtol=0, atol=1e-9)

    def test_accepted_limits(self):
        '''Height within 500 m + 10%, magnification within a factor 0.8 - 1.25'''
        build_relay(dms={'DM0': 550.0, 'DM5': 6000.0}, sources=ON_AXIS)
        for magnification in (81.0, 124.0):
            build_relay(magnification={'DM0': magnification}, sources=ON_AXIS)

    def test_printed_summary_and_silence(self):
        for verbose in (False, True):
            out = io.StringIO()
            with redirect_stdout(out):
                build_relay(verbose=verbose)
            if not verbose:
                self.assertEqual(out.getvalue(), '')
        text = out.getvalue()
        for dm in DMS:
            line = re.search(rf'^{dm}: .*magnification ([\d.]+), axes turned by (\S+) deg(.*)$',
                             text, re.MULTILINE)
            self.assertAlmostEqual(float(line[1]), 100, delta=1e-3)
            self.assertAlmostEqual(abs(float(line[2])), 180, delta=1e-3)  # inverted image
            self.assertEqual(line[3], '')                                # not mirrored
        for name in SOURCES:
            self.assertIn(f'{name}: OPD', text)


class TestPropagation(unittest.TestCase):

    def test_ideal_maps_give_atmo_propagation(self):
        maps = build_relay()
        maps.weight[:] = 1              # AtmoPropagation has no incidence angle on the DMs
        maps.opd_nm[:] = 0              # ideal lenses: the nominal OPD is not reliable
        maps.opd_tilt_arcsec[:] = 0

        def phase(x, y):                # no symmetry in x, y or x <-> y
            return 100 * np.sin(0.9 * x + 0.3) + 60 * np.cos(0.5 * y - 0.7) + 7 * x * y + 3 * x**2 * y

        def layers():
            result = []
            for height, factor in ((0.0, 0.3), (5000.0, 1.0), (9000.0, -0.7)):
                layer = Layer(100, 100, PITCH, height, precision=0, target_device_idx=-1)
                layer.phaseInNm[:] = factor * phase(*pixels(100))
                layer.A[:] = 1
                layer.generation_time = 1
                result.append(layer)
            return result[:2], result[2:]

        def run(cls, *args):
            sources = {name: Source(polar_coordinates=[r, phi], magnitude=8, wavelengthInNm=750,
                                    height=distance, target_device_idx=-1, precision=0)
                       for name, (r, phi, distance) in SOURCES.items()}
            prop = cls(SimulParams(N, PITCH), sources, *args, target_device_idx=-1, precision=0)
            common, atmo = layers()
            prop.inputs['common_layer_list'].set(common)
            prop.inputs['atmo_layer_list'].set(atmo)
            prop.setup()
            prop.check_ready(1)
            prop.trigger()
            prop.post_trigger()
            return {name: cpuArray(prop.outputs[f'out_{name}_ef'].phaseInNm).copy()
                    for name in sources}

        plain = run(AtmoPropagation)
        traced = run(TracedAtmoPropagation, maps, ['DM0', 'DM5'])
        for name in SOURCES:
            with self.subTest(source=name):
                # 1 um of position error on a gradient < 1e3 nm/m: 1e-3 nm
                np.testing.assert_allclose(traced[name], plain[name], rtol=0, atol=2e-3)
        # a wrong sign of the star direction would be seen
        self.assertGreater(np.abs(plain['off'] - plain['axis']).max(), 50)


class TestDisplacedDm(unittest.TestCase):

    def test_decentred_dm(self):
        '''DM moved by +d: the local position of the light decreases by d, and the image on
        the DM is inverted, so on the sky side it moves by +100 d'''
        nominal = build_relay()
        for move, shift in ((dict(dx=1.0), (0.1, 0.0)), (dict(dy=-2.0), (0.0, -0.2))):
            with self.subTest(**move):
                maps = build_relay(ideal_relay().displaced('DM0', **move))
                difference = (maps.coords[:, 1] - nominal.coords[:, 1])[..., LIT]   # (3, 2, n_lit)
                np.testing.assert_allclose(difference,
                                           np.broadcast_to(np.array(shift)[:, None], difference.shape),
                                           rtol=0, atol=1e-6)
                np.testing.assert_allclose(maps.coords[:, [0, 2]], nominal.coords[:, [0, 2]],
                                           rtol=0, atol=1e-9)

    def test_turned_dm_is_not_removed(self):
        '''DM turned by +a: in its axes the light turns by -a. The inversion of the image
        (180 deg) commutes with it: the sky-side map turns by -a'''
        nominal = build_relay()
        maps = build_relay(ideal_relay().displaced('DM0', tilt_z=5.0))
        turn = rotation(-5.0)[:, :, None, None, None]                  # (2, 2, 1, 1, 1)
        xy = np.moveaxis(nominal.coords[:, 1], 1, 0)                   # (2, n_sources, n, n)
        expected = np.moveaxis(np.sum(turn * xy[None], axis=1), 0, 1)  # (n_sources, 2, n, n)
        np.testing.assert_allclose(maps.coords[:, 1][..., LIT], expected[..., LIT], rtol=0, atol=1e-6)
        np.testing.assert_allclose(maps.coords[:, [0, 2]], nominal.coords[:, [0, 2]],
                                   rtol=0, atol=1e-9)

    def test_nominal_copy(self):
        system = ideal_relay()
        moved = system.displaced('DM0', dx=1, tilt_z=3).displaced('camera', dy=0.2)
        back = moved.nominal()
        self.assertEqual(len(moved._row('DM0').moves), 1)          # not touched
        self.assertIsNot(back, moved)
        for a, b in zip(back.surfaces(), system.surfaces(), strict=True):
            np.testing.assert_array_equal(a.vertex, b.vertex)
            np.testing.assert_array_equal(a.rot, b.rot)
        reference = build_relay(system)
        np.testing.assert_array_equal(build_relay(back).coords, reference.coords)
        self.assertGreater(np.abs(build_relay(moved).coords - reference.coords).max(), 0.05)


class TestTiltedDm(unittest.TestCase):

    def test_weight_and_stretch(self):
        '''Flat DM hit at the angle a: weight cos(a), and the beam is stretched by 1/cos(a) along
        the tilted direction only, the magnification stays 100. The same for a mirror and for
        a plane (a drawing without the reflection)'''
        x, y = pixels()
        for kind, angle, axis in (('mirror', 10.0, 'tilt_x'), ('mirror', 10.0, 'tilt_y'),
                                  ('plane', 25.0, 'tilt_x'), ('plane', 25.0, 'tilt_y')):
            c = np.cos(np.radians(angle))
            expected = (x, y / c) if axis == 'tilt_x' else (x / c, y)
            with self.subTest(kind=kind, axis=axis):
                if kind == 'mirror':
                    system = ideal_relay(dm0_tilt=(axis, angle))
                else:
                    system = ideal_relay(dm0_break={axis: angle})
                out = io.StringIO()
                with redirect_stdout(out):
                    maps = build_relay(system, sources=ON_AXIS, verbose=True)
                magnification = re.search(r'^DM0: .*magnification ([\d.]+)', out.getvalue(),
                                          re.MULTILINE)
                self.assertAlmostEqual(float(magnification[1]), 100, delta=1e-3)
                np.testing.assert_allclose(maps.coords[0, 1][:, LIT], np.stack(expected)[:, LIT],
                                           rtol=0, atol=1e-6)
                np.testing.assert_allclose(maps.weight[0, 1][LIT], c, rtol=0, atol=1e-9)
                np.testing.assert_allclose(maps.weight[0, [0, 2]], 1, rtol=0, atol=1e-9)


def scaled(system, k):
    '''Copy of an OpticalSystem (mirrors, planes, breaks) with all the lengths times k'''
    result = copy.deepcopy(system)
    result.pupil_diameter *= k
    for row in result.rows:
        row.thickness *= k
        row.radius *= k
        for key in ('dx', 'dy'):
            if key in row.parameters:
                row.parameters[key] *= k
    return result


class TestDmRelay(unittest.TestCase):
    '''Listing of docs/tutorials/ray_tracing_dm_relay.ipynb: Cassegrain D = 8 m, F = 96 m and
    two off-axis parabolas f = 1 m, beam at 200 mm from their axis'''
    D, F = 8000, 96000
    f, off = 1000, 200
    fe = f + off**2 / (4 * f)
    x_pupil_image = 24000 + 1 / (1 / 8000 + 1 / 18000)         # before the focus
    THETA = 60 * ASEC2RAD
    SOURCES = {'axis': (0, 0, np.inf), 'minus': (60, 270, np.inf), 'plus': (60, 90, np.inf)}

    def system(self):
        D, f, off, fe = self.D, self.f, self.off, self.fe
        M = self.F / fe
        z_dm0 = off**2 / (4 * f) + fe + fe**2 / self.x_pupil_image
        z_dm5 = z_dm0 - 5e6 / M**2
        angle = 2 * np.degrees(np.arctan(off / (2 * f)))
        s = OpticalSystem('Telescope and relay', pupil_diameter=D)
        s.mirror('M1', radius=-48000, conic=-1, thickness=-18000)
        s.mirror('M2', radius=-16000, conic=-(5 / 3)**2, thickness=24000)
        s.plane('focus 1')
        s.coord_break(tilt_x=-angle, thickness=f)
        s.mirror('OAP1', radius=-2 * f, conic=-1)
        s.coord_break(dy=-off, thickness=-z_dm5)
        s.plane('DM5', thickness=-(z_dm0 - z_dm5))
        s.plane('DM0', thickness=-(3000 - z_dm0))
        s.coord_break(dy=off)
        s.mirror('OAP2', radius=2 * f, conic=-1, thickness=f)
        s.coord_break(tilt_x=-angle)
        s.image('focus 2')
        return s

    def maps(self, system=None, n=N):
        with warnings.catch_warnings():
            warnings.simplefilter('error')              # the image is in focus
            return build(self.system() if system is None else system, sources=self.SOURCES, n=n)

    def lit_fit(self, maps, i, values, degree):
        '''Polynomial of the pupil position fitted to values (N, N) on the lit pixels'''
        lit = maps.intensity[i] > 0
        x, y = maps.coords[i, 0]

        def basis(x, y):
            return np.stack([x**a * y**(d - a) for d in range(degree + 1) for a in range(d + 1)],
                            axis=1)

        coef = np.linalg.lstsq(basis(x[lit], y[lit]), values[lit], rcond=None)[0]
        return lambda x, y: basis(x, y) @ coef

    def test_altitudes(self):
        maps = self.maps()
        # centre of the pupil: mean of the 4 central pixels, star at +y minus star at -y
        centre = maps.coords[:, :, 1, N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1].mean(axis=(2, 3))
        altitude = (centre[2] - centre[1]) / (2 * self.THETA)
        self.assertAlmostEqual(altitude[1], 0, delta=30)
        self.assertAlmostEqual(altitude[2], 5000, delta=50)

    def test_largest_distortion(self):
        '''D/2 * off/(2f) / (4 N), N = 12: 8.33 mm at the edge of the pupil'''
        maps = self.maps()
        phi = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        edge = self.D / 2 * MM * np.stack([np.cos(phi), np.sin(phi)])
        difference = maps.coords[0, 1] - maps.coords[0, 0]
        error = [self.lit_fit(maps, 0, difference[axis], 3)(*edge) for axis in range(2)]
        expected = self.D / 2 * self.off / (2 * self.f) / (4 * 12) * MM
        self.assertAlmostEqual(np.hypot(*error).max() / expected, 1, delta=0.01)

    def test_size_depends_on_the_star(self):
        '''Change of the incidence on OAP1: relative size 1 -/+ off * theta * F / f^2 (0.56%).
        Star with +y field in Zemax = SPECULA star at phi = 270. The half difference of the two
        stars is the first order; their mean has the second order, ~ (theta F / f)^2'''
        maps = self.maps()
        change = self.off * self.THETA * self.F / self.f**2
        size = {}
        for i, name in enumerate(self.SOURCES):
            fit = self.lit_fit(maps, i, maps.coords[i, 1, 1], 1)
            size[name] = (fit(np.zeros(1), np.ones(1)) - fit(np.zeros(1), np.zeros(1)))[0]
        self.assertAlmostEqual(size['axis'], 1, delta=5e-4)
        self.assertLess(size['minus'], 1 - 0.8 * change)
        self.assertGreater(size['plus'], 1 + 0.8 * change)
        self.assertAlmostEqual((size['plus'] - size['minus']) / (2 * change), 1, delta=0.05)
        self.assertLess(abs((size['plus'] + size['minus']) / 2 - 1), (self.THETA * self.F / self.f)**2)

    def test_intensity_is_the_pupil_area_of_a_pixel(self):
        '''|d(pupil) / d(sensor)|, here from central differences of the pupil positions'''
        maps = self.maps()
        inner = lit_pixels(radius=4.0 - 2 * PITCH)
        for i, name in enumerate(self.SOURCES):
            with self.subTest(name):
                (dx_dy, dx_dx), (dy_dy, dy_dx) = (np.gradient(u, PITCH) for u in maps.coords[i, 0])
                area = np.abs(dx_dx * dy_dy - dx_dy * dy_dx)[inner]
                np.testing.assert_allclose(maps.intensity[i][inner], area, rtol=0, atol=1e-4)
                if name != 'axis':          # not trivial
                    self.assertGreater(np.abs(area - 1).max(), 1e-3)

    def test_decentred_oap1_moves_the_pupil_on_the_dm(self):
        '''OAP1 moves the image of the pupil by dy (1 - m), m = -fe/x its magnification there:
        1 mm * (1 + fe/x) * F/fe = 98.3 mm on the sky side'''
        n = N + 2               # the moved pupil goes out of a grid of N pixels
        nominal = self.maps(n=n)
        moved = self.maps(self.system().displaced('OAP1', dy=1), n=n)

        def relative(maps):
            d = maps.coords[0, 1] - maps.coords[0, 0]
            return d[:, n // 2 - 1:n // 2 + 1, n // 2 - 1:n // 2 + 1].mean(axis=(1, 2))

        shift = relative(moved) - relative(nominal)
        expected = self.F / self.fe * (1 + self.fe / self.x_pupil_image) * MM
        self.assertAlmostEqual(abs(shift[1]) / expected, 1, delta=0.01)
        self.assertLess(abs(shift[0]), 1e-3)

    def test_moved_m2_as_without_the_relay(self):
        '''M2 moved by dx = 1 mm, star on the axis: the 1:1 relay has no aberration there, so
        OPD (piston and tilt apart) = OPD of the Cassegrain alone, image 24 m after M2.
        The exit pupil of the relay is after the focus. Off axis the relay has its own field
        aberrations'''
        n, pitch = 40, 0.21
        bare = OpticalSystem('Cassegrain', pupil_diameter=self.D)
        bare.rows = self.system().rows[:2]                          # M1 and M2
        bare.image()
        maps, maps_bare = (build(s.displaced('M2', dx=1.0), sources=ON_AXIS, dms={}, n=n,
                                 pitch=pitch) for s in (self.system(), bare))
        lit = (maps.intensity[0] > 0) & (maps_bare.intensity[0] > 0)
        x, y = pixels(n, pitch)
        planes = np.stack([np.ones_like(x), x, y], axis=-1)[lit]    # (n_lit, 3)

        def rms_without_tilt(opd):
            values = opd[lit]
            return np.std(values - planes @ np.linalg.lstsq(planes, values, rcond=None)[0])

        self.assertGreater(rms_without_tilt(maps_bare.opd_nm[0]), 100)     # not trivial
        self.assertLess(rms_without_tilt(maps.opd_nm[0] - maps_bare.opd_nm[0]), 3)

    def test_bench_with_a_pupil_of_1_mm(self):
        '''All the lengths times k = 1/8000 (pupil of 1 mm): the angles do not change, the
        positions, the heights and the OPD are multiplied by k'''
        k = 1 / 8000
        dms = {name: k * height for name, height in DMS.items()}
        big = self.maps()
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            small = build(scaled(self.system(), k), sources=self.SOURCES, dms=dms, pitch=k * PITCH)
        np.testing.assert_allclose(small.coords / k, big.coords, rtol=0, atol=1e-6)
        np.testing.assert_allclose(small.intensity, big.intensity, rtol=0, atol=1e-6)
        np.testing.assert_allclose(small.weight, big.weight, rtol=0, atol=1e-9)
        np.testing.assert_allclose(small.opd_nm / k, big.opd_nm, rtol=0, atol=1e-2)
        np.testing.assert_allclose(small.opd_tilt_arcsec, big.opd_tilt_arcsec, rtol=0, atol=1e-6)


# classical Cassegrain of test_optical_system.py: F = 12 m, D = 1 m, magnification of M2 = 4
CASS_F, CASS_D, CASS_N = 12000, 1000, 12
CASS_PITCH = CASS_D * MM / N


def cassegrain(back=3000, image_radius=np.inf):
    s = OpticalSystem('classical', pupil_diameter=CASS_D)
    s.mirror('M1', radius=-6000, conic=-1, thickness=-2250)
    s.mirror('M2', radius=-2000, conic=-(5 / 3)**2, thickness=back)
    s.image('focus', radius=image_radius)
    return s


def defocus_rms_nm(dz_mm):
    '''Image out of focus by dz in an F/N beam: peak to valley dz / (8 N^2)'''
    return dz_mm / (8 * CASS_N**2) / (2 * np.sqrt(3)) * 1e6


def cass_maps(system, sources=None):
    return build(system, sources=ON_AXIS if sources is None else sources, dms={},
                 pitch=CASS_PITCH)


class TestNominalOpd(unittest.TestCase):
    # 0.1 deg from the axis; SPECULA phi = 250 deg
    STAR = {'star': (360.0, 250.0, np.inf)}
    FIELD = tuple(-0.1 * np.array([np.cos(np.radians(250)), np.sin(np.radians(250))]))

    def assert_same_opd(self, system):
        '''Against OpticalSystem.opd(): same pupil grid, up to the field distortion'''
        maps = cass_maps(system, self.STAR)
        expected = system.opd(self.FIELD, remove_tilt=True, n=N)
        lit = maps.intensity[0] > 0
        lit &= np.isfinite(expected)
        difference = maps.opd_nm[0][lit] - expected[lit]
        self.assertLess(np.std(difference), 0.02 * np.std(expected[lit]))
        self.assertAlmostEqual(np.std(maps.opd_nm[0][lit]) / np.std(expected[lit]), 1, delta=0.015)
        return maps

    def test_off_axis(self):
        maps = self.assert_same_opd(cassegrain())
        self.assertGreater(np.std(maps.opd_nm), 30)
        lit = lit_pixels(pitch=CASS_PITCH, radius=CASS_D * MM / 2)
        # small distortion of the pupil in the field
        np.testing.assert_allclose(maps.intensity[0], lit, rtol=0, atol=5e-3)
        np.testing.assert_array_equal(maps.opd_nm[0][~lit], 0)

    def test_on_axis_is_zero(self):
        maps = cass_maps(cassegrain())
        self.assertLess(np.abs(maps.opd_nm).max(), 1e-3)
        np.testing.assert_allclose(maps.opd_tilt_arcsec, 0, rtol=0, atol=1e-6)

    def test_curved_image_removes_the_field_curvature(self):
        '''Third-order radius of the best image (tutorial on the Cassegrain)'''
        m, beta = 4, (3000 - 2250) / 3000
        radius = 1 / (2 / -6000 / (m**2 * (1 + beta)) * ((m**2 - 2) * (m - beta) + m * (m + 1)))
        flat = self.assert_same_opd(cassegrain())
        curved = self.assert_same_opd(cassegrain(image_radius=radius))
        x, y = pixels(pitch=CASS_PITCH)
        lit = flat.intensity[0] > 0
        rho2 = (x**2 + y**2) / (CASS_D * MM / 2)**2
        basis = np.stack([np.ones_like(x), x, y, rho2], axis=-1)[lit]
        # coefficient of rho^2 of the difference: peak to valley of the sag of the image
        difference = (flat.opd_nm[0] - curved.opd_nm[0])[lit]
        defocus = np.linalg.lstsq(basis, difference, rcond=None)[0][3]
        sag = (CASS_F * np.radians(0.1))**2 / (2 * radius)                    # [mm]
        self.assertAlmostEqual(abs(defocus) / (abs(sag) / (8 * CASS_N**2) * 1e6), 1, delta=0.02)

    def test_lgs_is_refocused(self):
        '''The focus of a source at H is F^2 / H after that of a star'''
        maps = cass_maps(cassegrain(), {'lgs': (0, 0, 90e3)})
        unrefocused = defocus_rms_nm(CASS_F**2 / 90e6)
        self.assertGreater(unrefocused, 300)
        self.assertLess(np.std(maps.opd_nm[0][maps.intensity[0] > 0]), 0.1 * unrefocused)

    def test_tilt_of_a_moved_image(self):
        '''A decentred paraboloid is stigmatic with the image moved by d = (dx, dy).
        Image toward +x = source toward -x = positive tilt, d / f.
        The ideal lens of the sensor puts a ray on the pixel p = f tan(u), u its angle at the
        focus, and the OPD from the nominal image is d sin(u): after the tilt is removed,
        |d| (p / f)^3 / 2 is left, i.e. |d| a^3 / (2 f^3) (rho^3 - 2 rho / 3) cos(phi),
        with RMS of the last factor 1 / (3 sqrt(8))'''
        s = OpticalSystem('parabola', pupil_diameter=CASS_D)
        s.mirror('M1', radius=-24000, conic=-1, thickness=-12000)
        s.image('focus')
        maps = cass_maps(s.displaced('M1', dx=0.3, dy=-0.5))
        np.testing.assert_allclose(maps.opd_tilt_arcsec[0],
                                   np.array([0.3, -0.5]) / 12000 / ASEC2RAD, rtol=2e-3)
        left = np.hypot(0.3, 0.5) * (CASS_D / 2)**3 / (2 * 12000**3) / (3 * np.sqrt(8)) * 1e6  # [nm]
        self.assertAlmostEqual(np.std(maps.opd_nm[0][maps.intensity[0] > 0]) / left, 1, delta=0.03)

    def test_focus_warning(self):
        for dz, warns in ((0.0, False), (0.2, False), (0.8, True), (-0.8, True)):
            with self.subTest(dz=dz):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    cass_maps(cassegrain(back=3000 + dz))
                messages = [str(w.message) for w in caught]
                self.assertEqual(len(messages), int(warns), messages)
                if warns:
                    value = float(re.search(r'(\d+) nm RMS', messages[0])[1])
                    self.assertAlmostEqual(value / defocus_rms_nm(0.8), 1, delta=0.03)

    def test_displaced_image_is_an_error(self):
        '''The sensor follows the NOMINAL image: the displacement would have no effect'''
        with self.assertRaisesRegex(ValueError, 'image is displaced'):
            cass_maps(cassegrain().displaced('focus', dz=5))

    def test_displaced_optic_is_not_a_design_error(self):
        '''M2 moved by dz moves the focus by (m^2 + 1) dz. The focus check is on the nominal
        system: no warning, but the defocus is in the OPD'''
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            maps = cass_maps(cassegrain().displaced('M2', dz=0.05))
        lit = maps.intensity[0] > 0
        self.assertAlmostEqual(np.std(maps.opd_nm[0][lit]) / defocus_rms_nm(17 * 0.05), 1,
                               delta=0.03)


def poly_fit(x, y, values, degree=4):
    '''{(a, b): coefficient of x^a y^b} fitted to values (n_points,)'''
    powers = [(a, d - a) for d in range(degree + 1) for a in range(d + 1)]
    basis = np.stack([x**a * y**b for a, b in powers], axis=1)
    return dict(zip(powers, np.linalg.lstsq(basis, values, rcond=None)[0]))


class TestReferenceSphere(unittest.TestCase):
    '''Radius of the reference sphere = distance from the exit pupil to the ideal image'''

    def test_field_lens_near_the_focus(self):
        '''A lens of focal length R / (n - 1) = 2 km, 110 mm before the focus of a telescope of
        focal length 120 m, has almost no power: with M2 decentred the OPD must be that of the
        telescope without it. Its effect is a defocus below 110^2 / 2e6 mm = 6 um, i.e.
        dz / (16 sqrt(3) N^2) = 1 nm RMS with N = 15: tolerance 3 nm RMS'''
        def telescope(field_lens):
            s = OpticalSystem('telescope', pupil_diameter=8000)
            s.mirror('M1', radius=-48000, conic=-1, thickness=-20000)
            s.mirror('M2', radius=-10000, conic=-2.25, thickness=19890 if field_lens else 20000)
            if field_lens:
                s.lens('FL1', radius=1e6, thickness=10, glass=1.5)
                s.lens('FL2', thickness=110 - 10 / 1.5)
            s.image()
            return s.displaced('M2', dx=1.0)

        def opd(field_lens):
            sources = {'star': (60.0, 0.0, np.inf), 'lgs': (60.0, 0.0, 90e3)}
            maps = build(telescope(field_lens), sources=sources, dms={}, n=40, pitch=0.204)
            return maps.opd_nm, maps.intensity > 0

        def rms_differences():
            opd_lens, lit_lens = opd(True)
            lit = lit_bare & lit_lens
            return [np.std((opd_lens[i] - opd_bare[i])[lit[i]]) for i in range(2)]

        opd_bare, lit_bare = opd(False)
        for i in range(2):          # not trivial: coma of the decentred M2
            self.assertGreater(np.std(opd_bare[i][lit_bare[i]]), 90)
        self.assertLess(max(rms_differences()), 3)
        # the radius of the distance from the last lens (0.11 m) is far off
        with mock.patch.object(maps_builder._Sensor, 'reference_radius', return_value=-0.11):
            self.assertGreater(min(rms_differences()), 300)

    def test_decentred_parabola_with_thick_window(self):
        '''Paraboloid moved by dx, a plate (thickness t, index n) before the focus, R = f the
        reduced distance from the exit pupil (the mirror) to the image. The light goes to a
        point at dx from the ideal image: OPD = dx X / R + dx^2 X^2 / (2 R^3) + ...,
        coefficient of x^2 - y^2: dx^2 / (4 R^3). The plate adds t (n^2 - 1) u^4 / (8 n^3),
        u^2 = ((x - dx)^2 + y^2) / f^2: coefficient of x^2 - y^2: t (n^2 - 1) dx^2 / (4 n^3 f^4)'''
        s = OpticalSystem('parabola and window', pupil_diameter=150)
        s.mirror('M1', radius=-4000, conic=-1, thickness=-400)
        s.lens('front', thickness=-1200, glass=2.0)
        s.lens('back', thickness=-1000)
        s.image()
        pitch = 150 * MM / N
        maps = build(s.displaced('M1', dx=30), sources=ON_AXIS, dms={}, pitch=pitch)
        x, y = pixels(pitch=pitch)
        lit = maps.intensity[0] > 0
        coef = poly_fit(x[lit], y[lit], maps.opd_nm[0][lit])
        dx, f, t, n = 0.03, 2.0, 1.2, 2.0
        expected = (dx**2 / (4 * f**3) + t * (n**2 - 1) * dx**2 / (4 * n**3 * f**4)) * 1e9   # nm/m^2
        self.assertAlmostEqual((coef[2, 0] - coef[0, 2]) / 2 / expected, 1, delta=2e-3)

    def test_telecentric_system(self):
        '''Pupil in the front focus of a paraboloid: exit pupil at infinity, and a pixel x is
        a direction at the image, tan(u) = x / f. With the mirror moved by dx the light goes to
        a point at dx from the ideal image: OPD = dx sin(u_x), tilt apart'''
        f, dx, n, pitch = 2.0, 0.01, 40, 0.15 / N
        s = OpticalSystem('telecentric', pupil_diameter=150)
        s.plane('pupil plane', thickness=f / MM)
        s.mirror('M1', radius=-2 * f / MM, conic=-1, thickness=-f / MM)
        s.image()
        maps = build(s.displaced('M1', dx=dx / MM), sources=ON_AXIS, dms={}, n=n, pitch=pitch)
        x, y = pixels(n, pitch)
        lit = maps.intensity[0] > 0
        expected = dx * x / np.sqrt(f**2 + x**2 + y**2) * 1e9
        difference = (maps.opd_nm[0] + maps.tilt_opd_nm('axis') - expected)[lit]
        self.assertLess(np.std(difference), 0.1)
        self.assertGreater(np.std(maps.opd_nm[0][lit]), 20)             # coma

    def test_exit_pupil_after_the_focus(self):
        '''Pupil at o = 3 m before a paraboloid f = 2 m: exit pupil at R = f^2 / (o - f) = 4 m
        after the focus. With the mirror moved by dx all the rays go to F' = (dx, 0), the ideal
        image is C = (0, 0), and a pixel x is the point P = (-x R / f, -y R / f, R) of the exit
        pupil, where the wave diverges: OPD = |P - F'| - |P - C|. Its astigmatism
        (coefficient of x^2 - y^2) / 2 is -dx^2 / (4 R f^2) at first order'''
        o, f, dx, n, pitch = 3.0, 2.0, 0.01, 40, 0.15 / N
        s = OpticalSystem('exit pupil after the focus', pupil_diameter=150)
        s.plane('pupil plane', thickness=o / MM)
        s.mirror('M1', radius=-2 * f / MM, conic=-1, thickness=-f / MM)
        s.image()
        maps = build(s.displaced('M1', dx=dx / MM), sources=ON_AXIS, dms={}, n=n, pitch=pitch)
        x, y = pixels(n, pitch)
        lit = maps.intensity[0] > 0
        radius = f**2 / (o - f)
        p_x, p_y = -x * radius / f, -y * radius / f
        expected = (np.sqrt((p_x - dx)**2 + p_y**2 + radius**2)
                    - np.sqrt(p_x**2 + p_y**2 + radius**2)) * 1e9

        def astigmatism(opd):                   # [nm/m^2]
            coef = poly_fit(x[lit], y[lit], opd[lit])
            return (coef[2, 0] - coef[0, 2]) / 2

        self.assertAlmostEqual(astigmatism(maps.opd_nm[0]) / astigmatism(expected), 1, delta=1e-5)


class TestRaysAndDerivatives(unittest.TestCase):

    def test_source_at_a_few_pupil_diameters(self):
        '''Paraboloid D = 1 m, f = 2 m, source at 4 m = radius of curvature: the image is on the
        source (the sensor moves there from the focus of a star), and the OPD is the spherical
        aberration h^4 / (4 R^3) (first order), 73 um RMS. Here it is computed with the
        reflection of the rays of a meridian, up to the sphere of radius R centred on the
        source. The pixel is where the reflected ray crosses the exit pupil, z = 0'''
        radius = 4.0
        s = OpticalSystem('parabola', pupil_diameter=1000)
        s.mirror('M1', radius=-radius / MM, conic=-1, thickness=-radius / 2 / MM)
        s.image()
        pitch = 1.0 / N
        maps = build(s, sources={'near': (0, 0, radius)}, dms={}, pitch=pitch)

        h = np.linspace(0, 0.55, 2000)
        point = np.stack([h, -h**2 / (2 * radius)])                     # (2, n_rays), (x, z)
        from_source = point - np.array([[0.0], [-radius]])
        path = np.hypot(*from_source)
        ray = from_source / path
        normal = np.stack([h / radius, np.ones_like(h)])
        normal /= np.hypot(*normal)
        ray -= 2 * np.sum(ray * normal, axis=0) * normal
        b = np.sum(from_source * ray, axis=0)                           # source = centre
        to_sphere = -b - np.sqrt(b**2 - path**2 + radius**2)
        opd = (path + to_sphere - radius) * 1e9
        sensor = point[0] - point[1] * ray[0] / ray[1]

        x, y = pixels(pitch=pitch)
        lit = maps.intensity[0] > 0
        expected = np.interp(np.hypot(x, y)[lit], sensor, opd)
        np.testing.assert_allclose(maps.opd_nm[0][lit], expected, rtol=0, atol=10)
        # first order: h^4 / (4 R^3), RMS of rho^4 on the disc: sqrt(1/5 - 1/9)
        first_order = 0.5**4 / (4 * radius**3) * np.sqrt(1 / 5 - 1 / 9) * 1e9
        self.assertAlmostEqual(np.std(maps.opd_nm[0][lit]) / first_order, 1, delta=0.03)

    def test_surface_in_a_focus_is_not_a_dm(self):
        '''In the focus the positions do not depend on the pupil: J = 0'''
        s = cassegrain()
        s.rows.pop()                                        # the image
        s.plane('focal plane')
        s.image('focus')
        with self.assertRaisesRegex(ValueError, 'in a focus'):
            build(s, sources=ON_AXIS, dms={'focal plane': 0.0}, pitch=CASS_PITCH)


class TestErrors(unittest.TestCase):

    def assert_error(self, message, system=None, **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            build_relay(system, **kwargs)

    def test_dms(self):
        self.assert_error('no surface named', dms={'DM9': 0.0})
        self.assert_error('mirror or a plane', dms={'camera': 0.0})
        self.assert_error('given height', dms={'DM0': 600.0})
        self.assert_error('given height', dms={'DM0': -600.0})
        self.assert_error('given height', dms={'DM5': 0.0})
        self.assert_error('given height', dms={'DM5': 6200.0})
        system = OpticalSystem('x', pupil_diameter=100)
        system.plane('pupil', thickness=10)
        system.ideal_lens('L', 100, thickness=100)
        system.image()
        self.assert_error('kept for the entrance pupil', system, dms={'pupil': 0.0})

    def test_magnification(self):
        for value in (79.0, 130.0, -100.0):
            self.assert_error('given magnification', magnification={'DM0': value})
        self.assert_error('not in `dms`', magnification={'DM9': 100.0})
        self.assert_error('not in `dms`', magnification={'DM5': 100.0}, dms={'DM0': 0.0})

    def test_sources(self):
        self.assert_error('at least one source', sources={})
        for distance in (0.0, -90e3, np.nan):
            self.assert_error('must be positive', sources={'a': (0, 0, distance)})
        for distance in (4000.0, 5000.0):
            self.assert_error('below a DM', sources={'a': (0, 0, distance)})

    def test_system(self):
        system = ideal_relay()
        system.rows.pop()                           # the image
        self.assert_error('no image', system)
        self.assert_error('object_distance', ideal_relay(object_distance=1e9))

    def test_pixels(self):
        with self.assertRaisesRegex(ValueError, 'pixel_pupil must be at least 2'):
            build_relay(n=1)
        for pitch in (0.0, -PITCH, np.nan, np.inf):
            with self.subTest(pitch=pitch):
                self.assert_error('pixel_pitch must be positive', pitch=pitch)
        # 2 pixels of 10 m: their centres are at 7 m from the axis, the pupil has radius 4 m
        self.assert_error('no light on the pixels', n=2, pitch=10.0)

    def test_warning_on_the_pupil_out_of_the_grid(self):
        '''Camera of the ideal relay moved by dz along the beam: the sensor is not conjugated to
        the pupil any more. Object (pupil image) at o = 200 mm before the camera, f = 500 mm,
        its image at i = o f / (f - o) before it. A ray of height x / 100 and slope 100 theta on
        the object crosses the nominal image plane at x (1 + (i + dz) / f) / 100 +
        100 theta c, with c = o - i + (o + dz) (i + dz) / f (zero for dz = 0).
        On the sky side (divided by the nominal magnification (1 + i / f) / 100):
        pupil radius 4 (1 + dz / (f + i)), shift theta c 1e4 / (1 + i / f)'''
        f, o, dz = 500.0, 200.0, 100.0
        i = o * f / (f - o)
        c = o - i + (o + dz) * (i + dz) / f                             # [mm]
        radius = 4 * (1 + dz / (f + i))                                 # [m]
        sources = {'axis': (0, 0, np.inf), 'far': (60.0, 0, np.inf), 'near': (10.0, 90, np.inf)}
        shift = 60 * ASEC2RAD * c * 1e4 / (1 + i / f) * MM              # [m], of 'far'
        n = 36                                  # half of the grid: 4.5 m, radius 4.48 m
        outside = (radius + shift) / PITCH - n / 2
        system = ideal_relay().displaced('camera', dz=dz)

        def messages(n):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                build(system, sources=sources, dms={}, n=n)
            return [str(w.message) for w in caught if 'out of the grid' in str(w.message)]

        found = messages(n)
        self.assertEqual(len(found), 1, found)
        self.assertEqual(re.findall(r'(\w+) \(([\d.]+) pixels\)', found[0]),
                         [('far', f'{outside:.1f}')])
        self.assertEqual(messages(40), [])

    def test_lost_rays(self):
        '''The beam on M has a radius of 50 mm, the sphere 30 mm: the outer rays miss it'''
        system = OpticalSystem('x', pupil_diameter=100)
        system.mirror('M', radius=-30, thickness=-100)
        system.image()
        self.assert_error('do not reach', system, dms={}, pitch=0.1 / N)


if __name__ == '__main__':
    unittest.main()
