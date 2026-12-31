'''
read_zmx (specula/lib/ray_tracing/zmx_import.py). Each test writes a small .zmx file in a
temporary folder. The expected values come from optics, from the meaning of the keywords of
the format, or from the same system written by hand with OpticalSystem.

Millimetres and degrees. numpy only (CPU, double precision): no cpu_and_gpu here.
'''
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from specula.lib.ray_tracing import OpticalSystem, read_zmx
from specula.lib.ray_tracing import tracer as rt
from test import test_optical_system as hand

MM = 1e-3


def surf(*lines, kind='STANDARD', stop=False, comment=None, radius=None, conic=None,
         disz=0.0, glass=None, parm=(), xdat=()):
    '''Lines of one surface, without "SURF n". `parm` and `xdat` start from index 1.'''
    out = ['STOP'] if stop else []
    out += [f'COMM {comment}'] if comment else []
    out += [f'TYPE {kind}', 'FIMP ']
    curvature = 0.0 if radius is None else 1 / radius
    out += [f'CURV {curvature!r} 0 0 0 0 ""', 'HIDE 0 0 0 0 0 0 0 0 0 0', 'MIRR 2 0']
    out += [f'PARM {i} {value!r}' for i, value in enumerate(parm, start=1)]
    out += [f'XDAT {i} {value!r} 0 0 1.000000000000E+00 0.000000000000E+00 0 ""'
            for i, value in enumerate(xdat, start=1)]
    out += [f'DISZ {"INFINITY" if np.isinf(disz) else repr(float(disz))}']
    out += [f'GLAS {glass} 0 0 1.5 4.0E+1 0 0 0 0 0 0'] if glass else []
    out += [f'CONI {conic!r}'] if conic is not None else []
    out += ['DIAM 1.0E+2 0 0 0 1 ""', 'POPS 0 0 0 0 0 0 0 0 1 1 1 1 0 0 0 0']
    return out + list(lines)


def obj(distance=np.inf):
    return surf(disz=distance)


def brk(dx=0.0, dy=0.0, tilt_x=0.0, tilt_y=0.0, tilt_z=0.0, order=0, disz=0.0, lines=()):
    return surf(*lines, kind='COORDBRK', parm=(dx, dy, tilt_x, tilt_y, tilt_z, order),
                disz=disz)


def zmx(surfaces, header=('ENPD 20.0',), tail=(), mode='SEQ', unit='MM'):
    '''Text of a .zmx file; `surfaces` includes the object and the image.'''
    lines = ['VERS 140730 183 26155', f'MODE {mode}', 'NAME ', f'UNIT {unit} X W X CM MR CPMM',
             'GCAT SCHOTT', *header]
    for number, block in enumerate(surfaces):
        lines.append(f'SURF {number}')
        lines += ['  ' + line for line in block]
    lines += ['BLNK ', 'TOL TOFF   0   0 0.0E+00 0.0E+00   0 0 0 0 0', *tail]
    return '\n'.join(lines) + '\n'


def one_mirror(**kwargs):
    '''Object, mirror on the stop, image'''
    values = dict(radius=-2000.0, disz=-1000.0, glass='MIRROR', stop=True)
    values.update(kwargs)
    return [obj(), surf(**values), surf()]


class ZmxCase(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'system.zmx'

    def read_bytes(self, data, **kwargs):
        self.path.write_bytes(data)
        return read_zmx(str(self.path), **kwargs)

    def read_any(self, text, **kwargs):
        return self.read_bytes(text.encode('utf-8'), **kwargs)

    def read(self, text, **kwargs):
        '''Any warning is an error: the warnings are asked for where they are expected'''
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            return self.read_any(text, **kwargs)

    def assert_error(self, message, text, **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            self.read_any(text, **kwargs)

    def assert_same_surfaces(self, system, expected):
        '''Position and shape of every surface [m]'''
        for a, b in zip(system.surfaces(), expected.surfaces(), strict=True):
            with self.subTest(surface=b.name):
                self.assertEqual(a.kind, b.kind)
                np.testing.assert_allclose(a.vertex, b.vertex, rtol=0, atol=1e-12)
                np.testing.assert_allclose(a.rot, b.rot, rtol=0, atol=1e-12)
                np.testing.assert_allclose([a.curv, a.conic, a.n_after],
                                           [b.curv, b.conic, b.n_after], rtol=1e-12)


def keck_text():
    '''The listing of hand.TestKeck as a Zemax file'''
    oap = dict(radius=-3547.319, conic=-1.0, glass='MIRROR')
    return zmx([
        obj(),
        surf(comment='M1', radius=-34974.0, conic=-1.003683, disz=-15394.985,
             glass='MIRROR', stop=True),
        surf(comment='M2', radius=-4737.916, conic=-1.644326, disz=15394.985, glass='MIRROR'),
        surf(comment='M1 vertex', disz=2500.0),
        surf(comment='refocus', disz=-0.01267924),
        brk(tilt_x=-25.0, disz=1773.672),
        surf(comment='OAP1', disz=-87.17391, **oap),
        brk(dy=-786.4269, tilt_x=0.0001623095, disz=-2034.405),
        brk(tilt_x=10.0),
        surf(comment='DM', glass='MIRROR'),
        brk(tilt_x=10.0, disz=1687.269),
        brk(dy=786.4269, disz=87.1739),
        surf(comment='OAP2', disz=-87.1739, **oap),
        brk(dy=-786.4269, tilt_x=25.0),
        surf(comment='back', disz=-1860.886),
        brk(tilt_x=0.002510334),
        surf(comment='image')], header=('ENPD 10949.0',))


class TestKeck(ZmxCase):

    def test_same_surfaces_as_by_hand(self):
        system = self.read(keck_text())
        expected = hand.TestKeck().system()
        self.assertEqual(system.pupil_diameter, 10949.0)
        self.assertEqual(system.object_distance, np.inf)
        self.assertEqual([s.name for s in system.surfaces()],
                         [s.name for s in expected.surfaces()])
        self.assert_same_surfaces(system, expected)


class TestEncoding(ZmxCase):

    def test_encodings_and_line_ends(self):
        surfaces = one_mirror()
        surfaces[1] = surf(comment='miroir concave é', radius=-2000.0, disz=-1000.0,
                           glass='MIRROR', stop=True)
        text = zmx(surfaces)
        cases = {'utf-16 LE': b'\xff\xfe' + text.encode('utf-16-le'),
                 'utf-16 BE': b'\xfe\xff' + text.encode('utf-16-be'),
                 'utf-8': text.encode('utf-8'),
                 'utf-8 with BOM': text.encode('utf-8-sig'),
                 'latin-1': text.encode('latin-1'),
                 'CRLF': text.replace('\n', '\r\n').encode('utf-8'),
                 'CRLF utf-16': text.replace('\n', '\r\n').encode('utf-16')}
        for label, data in cases.items():
            with self.subTest(label):
                system = self.read_bytes(data)
                mirror, image = system.surfaces()
                self.assertEqual(mirror.name, 'miroir concave é')
                self.assertEqual(mirror.curv, -0.5)            # [1/m]
                np.testing.assert_allclose(image.vertex, [0, 0, -1.0], rtol=0, atol=1e-15)


class TestCoordinates(ZmxCase):

    def test_off_axis_paraboloid_with_tilted_image(self):
        '''Paraboloid of focal length f: a ray parallel to the axis at height 2f is turned
        by 90 deg into the focus, so the image plane contains the z direction.'''
        f = 300.0
        image = surf('SCBD 1 0 0 0.000000000000E+00 0.000000000000E+00 9.000000000000E+01 '
                     '0.000000000000E+00 0.000000000000E+00', comment='focus')
        system = self.read(zmx([
            obj(), surf(stop=True, disz=500.0), brk(dy=-2 * f),
            surf(comment='OAP', radius=-2 * f, conic=-1.0, disz=-f, glass='MIRROR'),
            image], header=('ENPD 50.0',)))
        x, y = system.footprint('focus', n=16)
        np.testing.assert_allclose(x, 0, rtol=0, atol=1e-9)
        np.testing.assert_allclose(y, 0, rtol=0, atol=1e-9)
        self.assertLess(np.nanmax(np.abs(system.opd())), 1e-3)
        surfaces = system.surfaces()
        chief, _ = rt.trace(rt.ngs_rays(np.zeros(1), np.zeros(1), np.array([0.0, 0.0, 1.0])),
                            surfaces)
        np.testing.assert_allclose(chief.D[0], [0, -1, 0], rtol=0, atol=1e-12)
        self.assertAlmostEqual(abs(chief.D[0] @ surfaces[-1].rot[:, 2]), 1.0, delta=1e-12)

    def test_tilt_decenter_of_one_surface_is_a_displacement(self):
        '''SCBD 1: before, decentre then tilt (order 0). SCBD 2: after, the opposite
        values in the opposite order (order 1). The thickness comes after both.'''
        mirror = surf('SCBD 1 0 0 1.0 -2.0 4.0 -5.0 6.0',
                      'SCBD 2 1 0 -1.0 2.0 -4.0 5.0 -6.0',
                      comment='M', radius=-4000.0, disz=-700.0, glass='MIRROR')
        system = self.read(zmx([obj(), surf(comment='stop', stop=True, disz=500.0), mirror,
                                surf(comment='middle', disz=-300.0),
                                surf(comment='image')]))
        nominal = OpticalSystem('hand', pupil_diameter=20)
        nominal.plane('stop', thickness=500)
        nominal.mirror('M', radius=-4000, thickness=-700)
        nominal.plane('middle', thickness=-300)
        nominal.image()
        self.assert_same_surfaces(
            system, nominal.displaced('M', dx=1, dy=-2, tilt_x=4, tilt_y=-5, tilt_z=6))

    def test_tilt_decenter_before_only_moves_what_follows(self):
        for order in (0, 1):
            with self.subTest(order=order):
                mirror = surf(f'SCBD 1 {order} 0 1.0 -2.0 4.0 -5.0 6.0',
                              comment='M', radius=-4000.0, disz=-700.0, glass='MIRROR')
                system = self.read(zmx([obj(), surf(comment='stop', stop=True, disz=500.0),
                                        mirror, surf(comment='image')]))
                expected = OpticalSystem('hand', pupil_diameter=20)
                expected.plane('stop', thickness=500)
                expected.coord_break(1, -2, 4, -5, 6, order=order)
                expected.mirror('M', radius=-4000, thickness=-700)
                expected.image()
                self.assert_same_surfaces(system, expected)

    def test_order_flag_of_a_coordinate_break(self):
        '''PARM 6: 0 decentre then tilt, not zero tilt then decentre'''
        for flag in (0, 1):
            with self.subTest(flag=flag):
                system = self.read(zmx([
                    obj(), surf(comment='stop', stop=True, disz=100.0),
                    brk(1.0, -2.0, 20.0, -15.0, 30.0, order=flag, disz=50.0),
                    surf(comment='image')]))
                expected = OpticalSystem('hand', pupil_diameter=20)
                expected.plane('stop', thickness=100)
                expected.coord_break(1, -2, 20, -15, 30, order=flag, thickness=50)
                expected.image()
                self.assert_same_surfaces(system, expected)

    def test_coordinate_return_line_is_accepted(self):
        system = self.read(zmx([obj(), surf(stop=True, disz=100.0),
                                brk(dy=3.0, lines=('SCBD 3 3 3',)), surf()]))
        np.testing.assert_allclose(system.surfaces()[-1].vertex / MM, [0, 3, 100],
                                   rtol=0, atol=1e-12)


class TestShapes(ZmxCase):
    '''Sag of the surface read from the file against the formula [mm]'''
    X = np.array([0.0, 30.0, -40.0, 25.0, -15.0])
    Y = np.array([0.0, 20.0, 35.0, -45.0, -50.0])
    RADIUS, CONIC = -500.0, -0.6

    def base(self):
        r2 = self.X**2 + self.Y**2
        return r2 / self.RADIUS / (1 + np.sqrt(1 - (1 + self.CONIC) * r2 / self.RADIUS**2))

    def check(self, departure, glass='MIRROR', lines=(), **kwargs):
        surfaces = one_mirror(radius=self.RADIUS, conic=self.CONIC, glass=glass,
                              comment='A', **kwargs)
        surfaces[1] += list(lines)
        system = self.read(zmx(surfaces, header=('ENPD 20.0', 'WAVM 1 0.55 1')))
        sag = system.surfaces()[0].sag(self.X * MM, self.Y * MM) / MM
        np.testing.assert_allclose(sag, self.base() + departure, rtol=1e-12, atol=1e-13)

    def test_even_asphere(self):
        '''PARM i is the coefficient of r^(2i)'''
        a = (2e-4, -3e-8, 5e-12, 0.0, 0.0, 0.0, 0.0, 1e-30)
        r2 = self.X**2 + self.Y**2
        departure = a[0] * r2 + a[1] * r2**2 + a[2] * r2**3 + a[7] * r2**8
        for glass in ('MIRROR', 'N-BK7'):               # a mirror and a face of a lens
            with self.subTest(glass):
                self.check(departure, glass=glass, kind='EVENASPH', parm=a)

    def test_zernike_standard_sag(self):
        '''XDAT: number of terms, normalisation radius, Z1, Z2, ... (Noll, unit RMS).
        The 8 declared terms stop before Z9. PARM 1..8 is the even asphere. The surface is
        larger than the radius 80: PARM 0 = 1 asks to extrapolate the terms.'''
        c = [0.01, 0.02, -0.03, 0.04, -0.05, 0.06, -0.07, 0.08]
        radius = 80.0
        u, v = self.X / radius, self.Y / radius
        r2 = u**2 + v**2
        polynomials = [np.ones_like(u), 2 * u, 2 * v,
                       np.sqrt(3) * (2 * r2 - 1),
                       np.sqrt(6) * 2 * u * v, np.sqrt(6) * (u**2 - v**2),
                       np.sqrt(8) * (3 * r2 - 2) * v, np.sqrt(8) * (3 * r2 - 2) * u]
        departure = sum(ci * zi for ci, zi in zip(c, polynomials))
        departure = departure + 2e-6 * (self.X**2 + self.Y**2)
        self.check(departure, kind='SZERNSAG', parm=(2e-6,), lines=('PARM 0 1.0',),
                   xdat=(8, radius, *c, 0.5))          # 0.5: Z9, not declared

    def test_extended_polynomial(self):
        '''XDAT: number of terms, normalisation radius, then the coefficients of
        x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3'''
        c = [0.01, -0.02, 0.03, 0.05, -0.07, 0.11, 0.13, -0.17, 0.19]
        radius = 80.0
        u, v = self.X / radius, self.Y / radius
        terms = [u, v, u**2, u * v, v**2, u**3, u**2 * v, u * v**2, v**3]
        departure = sum(ci * ti for ci, ti in zip(c, terms))
        self.check(departure, kind='XPOLYNOM',
                   xdat=(9, radius, *c, 0.5))          # 0.5: x^4, not declared


    def test_zernike_beyond_the_normalisation_radius(self):
        '''The semi-diameter is 100. Beyond the radius Zemax needs PARM 0 = 1 to use the
        terms: without it a warning, the sag is the same in all cases'''
        for radius, parm0, warns in ((80.0, None, True), (80.0, 0.0, True), (80.0, 1.0, False),
                                     (120.0, None, False)):
            with self.subTest(radius=radius, parm0=parm0):
                surfaces = one_mirror(kind='SZERNSAG', xdat=(1, radius, 0.01))
                if parm0 is not None:
                    surfaces[1].append(f'PARM 0 {parm0}')
                if warns:
                    with self.assertWarnsRegex(UserWarning, 'surface 1: it is larger than the '
                                                            'normalisation radius'):
                        system = self.read_any(zmx(surfaces))
                else:
                    system = self.read(zmx(surfaces))
                # Z1 = 1: a constant sag of 0.01 mm at the vertex
                self.assertAlmostEqual(system.surfaces()[0].sag(0.0, 0.0) / MM, 0.01, delta=1e-12)


def singlet(front, back_disz, glass):
    return [obj(), surf(comment='front', radius=front, disz=3.0, glass=glass, stop=True),
            surf(comment='back', disz=back_disz), surf(comment='image')]


class TestGlass(ZmxCase):
    '''Schott N-BK7: n = 1.51680 at 0.5876 um, 1.51432 at 0.6563 um'''
    N_D = 1.51680
    WAVE = ('ENPD 1.0', 'WAVM 1 4.861E-1 1', 'WAVM 2 6.563E-1 1', 'WAVM 3 5.876E-1 1',
            'PWAV 3')

    def test_singlet_exit_to_air(self):
        f, t = 1000.0, 3.0
        system = self.read(zmx(singlet(f * (self.N_D - 1), f - t / self.N_D, 'N-BK7'),
                               header=self.WAVE))
        front, back, _ = system.surfaces()
        self.assertEqual(system.wavelength, 0.5876)
        self.assertAlmostEqual(front.n_after, self.N_D, delta=2e-5)
        self.assertEqual(back.n_after, 1.0)
        x, y = system.footprint('image', n=8)
        # pupil radius 0.5 mm, image in the paraxial focus: index known to 1e-5
        self.assertLess(np.nanmax(np.hypot(x, y)), 2e-5)

    def test_primary_wavelength(self):
        header = ('ENPD 1.0', 'WAVM 1 4.861E-1 1', 'WAVM 2 6.563E-1 1', 'PWAV 2')
        system = self.read(zmx(singlet(500.0, 900.0, 'N-BK7'), header=header))
        self.assertEqual(system.wavelength, 0.6563)
        self.assertAlmostEqual(system.surfaces()[0].n_after, 1.51432, delta=2e-5)

    def test_mangin_mirror(self):
        '''Flat face, then a mirror of radius R at depth t: the rays go to R/2 behind
        the mirror, inside the glass, that is (R/2 - t) / n in air from the face'''
        radius, t = 2000.0, 10.0
        surfaces = [obj(), surf(comment='in', disz=t, glass='N-BK7', stop=True),
                    surf(comment='M', radius=-radius, disz=-t, glass='MIRROR'),
                    surf(comment='out', disz=-(radius / 2 - t) / self.N_D),
                    surf(comment='image')]
        system = self.read(zmx(surfaces, header=self.WAVE))
        front, _, out, _ = system.surfaces()
        self.assertAlmostEqual(front.n_after, self.N_D, delta=2e-5)
        self.assertEqual(out.kind, 'refract')
        self.assertEqual(out.n_after, 1.0)
        x, y = system.footprint('image', n=8)
        self.assertLess(np.nanmax(np.hypot(x, y)), 2e-5)

    def test_index_given_by_the_user(self):
        system = self.read(zmx(singlet(500.0, 600.0, 'SF11')), glasses={'SF11': 1.7847})
        self.assertEqual(system.surfaces()[0].n_after, 1.7847)

    def test_glass_errors(self):
        self.assert_error("unknown glass SF11", zmx(singlet(500.0, 600.0, 'SF11')))
        self.assert_error('already known', zmx(singlet(500.0, 600.0, 'N-BK7')),
                          glasses={'N-BK7': 1.5})
        self.assert_error('image must be a standard surface without glass',
                          zmx([obj(), surf(stop=True, disz=5.0), surf(glass='N-BK7')]))

    def test_model_glasses_are_not_mixed_up(self):
        '''Zemax gives the same name to all of them: index and Abbe number tell them apart'''
        faces = [surf(disz=5.0, stop=True), surf(disz=5.0)]
        for face, model in zip(faces, ('1.489 57.4', '1.583 30.3')):
            face.append(f'GLAS ___BLANK 1 0 {model} 0 0 0 0 0 0')
        text = zmx([obj(), *faces, surf(disz=50.0), surf()])
        self.assert_error('MODEL_1.489_57.4', text)
        self.assert_error('MODEL_1.583_30.3', text, glasses={'MODEL_1.489_57.4': 1.49})
        system = self.read(text, glasses={'MODEL_1.489_57.4': 1.49, 'MODEL_1.583_30.3': 1.59})
        self.assertEqual([s.n_after for s in system.surfaces()[:3]], [1.49, 1.59, 1.0])

    def test_paraxial_lens(self):
        '''PARM 1 is the focal length: a star at 2 deg on f tan(2 deg)'''
        lens = surf(kind='PARAXIAL', comment='L', stop=True, parm=(150.0, 1.0), disz=150.0)
        system = self.read(zmx([obj(), lens, surf(comment='image')]))
        x, y = system.footprint('image', field=(0.0, 2.0), n=8)
        np.testing.assert_allclose(x, 0, rtol=0, atol=1e-9)
        np.testing.assert_allclose(y, 150 * np.tan(np.deg2rad(2)), rtol=0, atol=1e-9)

    def test_paraxial_lens_parameters(self):
        '''PARM 2 is the OPD mode of Zemax: it does not change the rays. No PARM 3'''
        def text(*parm):
            return zmx([obj(), surf(kind='PARAXIAL', stop=True, parm=parm, disz=150.0), surf()])

        lens = self.read(text(150.0, 1.0)).surfaces()[0]
        self.assertEqual((lens.kind, lens.focal), ('ideal_lens', 150 * MM))
        self.assert_error(r'parameters \[3\] of the type PARAXIAL', text(150.0, 1.0, 1.0))

    def test_paraxial_lens_inside_a_glass(self):
        surfaces = [obj(), surf(stop=True, disz=3.0, glass='N-BK7'),
                    surf(kind='PARAXIAL', parm=(150.0,), disz=10.0), surf()]
        self.assert_error('paraxial lens inside a glass', zmx(surfaces, header=self.WAVE))


class TestStop(ZmxCase):

    def planes_then_stop(self, distance):
        return zmx([obj(distance), surf(comment='a', disz=100.0),
                    surf(comment='b', disz=50.0),
                    surf(comment='M', radius=-2000.0, disz=-1000.0, glass='MIRROR', stop=True),
                    surf(comment='image')])

    def test_planes_before_the_stop(self):
        '''They are left out; their thickness is between the source and the pupil'''
        for distance, expected in ((np.inf, np.inf), (1000.0, 1150.0)):
            with self.subTest(distance=distance):
                with self.assertWarnsRegex(UserWarning, 'surfaces before the stop'):
                    system = self.read_any(self.planes_then_stop(distance))
                self.assertEqual(system.object_distance, expected)
                self.assertEqual([s.name for s in system.surfaces()], ['M', 'image'])
                np.testing.assert_array_equal(system.surfaces()[0].vertex, 0)

    def test_finite_object_without_planes(self):
        system = self.read(zmx([obj(3000.0), surf(stop=True, disz=100.0), surf()]))
        self.assertEqual(system.object_distance, 3000.0)

    def test_tilt_just_before_the_stop_is_kept(self):
        surfaces = [obj(), brk(tilt_x=10.0),
                    surf(comment='M', disz=-1000.0, glass='MIRROR', stop=True),
                    surf(comment='image')]
        expected = OpticalSystem('hand', pupil_diameter=20)
        expected.coord_break(tilt_x=10)
        expected.mirror('M', thickness=-1000)
        expected.image()
        system = self.read(zmx(surfaces))
        self.assert_same_surfaces(system, expected)
        np.testing.assert_array_equal(system.surfaces()[0].vertex, 0)

        surfaces.insert(1, surf(comment='dropped', disz=5.0))
        with self.assertWarnsRegex(UserWarning, 'surfaces before the stop'):
            system = self.read_any(zmx(surfaces))
        self.assert_same_surfaces(system, expected)

    def test_stop_moved_by_its_tilt_decenter(self):
        '''A tilt does not move the centre of the pupil, a decentre does'''
        def surfaces(values):
            return [obj(), surf(f'SCBD 1 0 0 {values}', comment='M', disz=-1000.0,
                                glass='MIRROR', stop=True), surf(comment='image')]

        for values in ('1.0 0.0 0.0 0.0 0.0', '0.0 -2.0 0.0 0.0 0.0', '0.0 1.0 10.0 0.0 0.0'):
            with self.subTest(values):
                self.assert_error(r'stop \(surface 1\) is decentred', zmx(surfaces(values)))
        expected = OpticalSystem('hand', pupil_diameter=20)
        expected.coord_break(tilt_x=10)
        expected.mirror('M', thickness=-1000)
        expected.image()
        self.assert_same_surfaces(self.read(zmx(surfaces('0.0 0.0 10.0 0.0 0.0'))), expected)

    def test_stop_errors(self):
        mirror = dict(radius=-2000.0, disz=-1000.0, glass='MIRROR')
        cases = {
            'after a mirror': ([obj(), surf(**mirror), surf(stop=True, disz=500.0), surf()],
                               'the stop is surface 2, but surface 1'),
            'after a lens': ([obj(), surf(radius=100.0, disz=3.0, glass='N-BK7'),
                              surf(stop=True), surf()], 'the stop is surface 2'),
            'after a decentre': ([obj(), brk(dy=1.0), surf(stop=True, disz=5.0), surf()],
                                 'the stop is surface 2'),
            'after a paraxial lens': ([obj(), surf(kind='PARAXIAL', parm=(9.0,), disz=5.0),
                                       surf(stop=True), surf()], 'the stop is surface 2'),
            'none': ([obj(), surf(**mirror), surf()], 'one stop surface is needed, found 0'),
            'two': ([obj(), surf(stop=True), surf(stop=True), surf()], 'found 2'),
            'object': ([surf(stop=True, disz=5.0), surf(), surf()], 'cannot be the object'),
            'break': ([obj(), surf('STOP', kind='COORDBRK'), surf()],
                      'cannot be a coordinate break')}
        for label, (surfaces, message) in cases.items():
            with self.subTest(label):
                self.assert_error(message, zmx(surfaces))


class TestPupil(ZmxCase):

    def surfaces(self):
        stop = surf(stop=True, disz=10.0)
        stop = [line for line in stop if not line.startswith('DIAM')] + ['DIAM 25.0 1 0 0 1 ""']
        return [obj(), stop, surf()]

    def test_diameter(self):
        '''ENPD is the diameter; with FLOA it is twice the semi-diameter of the stop'''
        for header, expected in ((('ENPD 45.72',), 45.72), (('FLOA',), 50.0)):
            with self.subTest(header=header):
                system = self.read(zmx(self.surfaces(), header=header))
                self.assertEqual(system.pupil_diameter, expected)
        system = self.read(zmx(self.surfaces(), header=('FNUM 3.5 0',)), pupil_diameter=12.0)
        self.assertEqual(system.pupil_diameter, 12.0)

    def test_errors(self):
        self.assert_error('does not give the diameter',
                          zmx(self.surfaces(), header=('FNUM 3.5 0',)))
        for header in (('ENPD 45.72',), ('FLOA',)):
            with self.subTest(header=header):
                self.assert_error('already gives a pupil diameter',
                                  zmx(self.surfaces(), header=header), pupil_diameter=12.0)


    def test_floating_aperture_with_tilted_stop(self):
        '''FLOA: the semi-diameter of a tilted stop is not that of the beam, which would be
        an ellipse. A turn about z keeps it'''
        stop = self.surfaces()[1]

        def tilted(how, **tilt):
            if how == 'break':
                return [obj(), brk(**tilt), stop, surf()]
            values = ' '.join(str(tilt.get(key, 0.0)) for key in ('tilt_x', 'tilt_y', 'tilt_z'))
            return [obj(), stop + [f'SCBD 1 0 0 0.0 0.0 {values}'], surf()]

        for how in ('break', 'SCBD'):
            for axis in ('tilt_x', 'tilt_y'):
                with self.subTest(how=how, axis=axis):
                    self.assert_error('the stop is tilted',
                                      zmx(tilted(how, **{axis: 10.0}), header=('FLOA',)))
            with self.subTest(how=how, axis='tilt_z'):
                system = self.read(zmx(tilted(how, tilt_z=30.0), header=('FLOA',)))
                self.assertEqual(system.pupil_diameter, 50.0)

    def test_floating_aperture_without_diameter(self):
        stop = [line for line in self.surfaces()[1] if not line.startswith('DIAM')]
        text = zmx([obj(), stop, surf()], header=('FLOA',))
        self.assert_error('does not give the diameter', text)
        self.assertEqual(self.read(text, pupil_diameter=12.0).pupil_diameter, 12.0)


class TestNames(ZmxCase):

    def test_names(self):
        system = self.read(zmx([obj(), surf(comment='pupil of the DM', stop=True),
                                surf(comment='fold'), surf(), surf(comment='fold'),
                                surf(), surf(comment='detector')]))
        self.assertEqual([s.name for s in system.surfaces()],
                         ['pupil of the DM', 'fold S2', 'S3', 'fold S4', 'S5', 'detector'])


class TestAutomaticNames(ZmxCase):

    def test_comment_equal_to_an_automatic_name(self):
        text = zmx([obj(), surf(comment='S2', stop=True), surf(disz=10.0), surf()])
        self.assertEqual([row.name for row in self.read(text).rows], ['S2 S1', 'S2', 'S3'])


class TestErrorsAndWarnings(ZmxCase):

    def test_not_a_zmx(self):
        for data in (b'', b'PK\x03\x04\x00\x9c\xff', b'MODE SEQ\nUNIT MM\n'):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ValueError, 'not a .zmx file'):
                    self.read_bytes(data)

    def test_errors(self):
        step_3 = 'SCBD 3 0 0 0.0 0.0 0.0 0.0 0.0'
        cases = {
            'mode': (zmx(one_mirror(), mode='NSC'), 'only sequential'),
            'unit': (zmx(one_mirror(), unit='IN'), 'must be mm'),
            'too short': (zmx([obj(), surf(stop=True)]), 'at least object'),
            'type': (zmx(one_mirror(kind='TOROIDAL')), 'TOROIDAL are not supported'),
            'type in air': (zmx([obj(), surf(stop=True), surf(kind='DGRATING'), surf()]),
                            'DGRATING are not supported'),
            'infinite thickness': (zmx(one_mirror(disz=np.inf)), 'infinite thickness'),
            'parameter 9': (zmx(one_mirror(kind='EVENASPH', parm=[0.0] * 8 + [1.0])),
                            r'parameters \[9\]'),
            'SCBD code': (zmx([obj(), surf(step_3, stop=True), surf()]), 'SCBD'),
            'SCBD length': (zmx([obj(), surf('SCBD 1 0 0 1.0', stop=True), surf()]), 'SCBD'),
            'SCBD on a break': (zmx([obj(), surf(stop=True),
                                     brk(lines=('SCBD 1 0 0 1.0 0.0 0.0 0.0 0.0',)), surf()]),
                                'SCBD')}
        for label, (text, message) in cases.items():
            with self.subTest(label):
                self.assert_error(message, text)

    def test_curved_surface_of_unknown_type_in_air(self):
        for glass in (None, 'N-BK7'):
            with self.subTest(glass=glass):
                text = zmx([obj(), surf(stop=True, disz=10.0),
                            surf(kind='DGRATING', radius=100.0, glass=glass, disz=5.0), surf()],
                           header=('ENPD 20.0', 'WAVM 1 0.55 1'))
                self.assert_error('DGRATING are not supported', text)

    def test_afocal_mode(self):
        self.assert_error(r'afocal systems \(AFOC\)',
                          zmx(one_mirror(), header=('ENPD 20.0', 'AFOC 1')))
        self.assert_same_surfaces(self.read(zmx(one_mirror(), header=('ENPD 20.0', 'AFOC 0'))),
                                  self.read(zmx(one_mirror())))

    def test_primary_wavelength_not_in_the_file(self):
        self.assert_error('primary wavelength is number 4',
                          zmx(one_mirror(), header=('ENPD 20.0', 'WAVM 1 0.55 1', 'PWAV 4')))

    def test_coordinate_break_parameters(self):
        '''A coordinate break has the parameters 1 to 6'''
        def text(value):
            extra = surf(kind='COORDBRK', parm=(0.0,) * 6 + (value,))
            return zmx([obj(), surf(stop=True), extra, surf()])

        self.assert_error(r'parameters \[7\] of the type COORDBRK', text(1.0))
        self.read(text(0.0))

    def test_warnings_leave_the_system_unchanged(self):
        nominal = self.read(zmx(one_mirror()))
        cases = {
            'configurations': (zmx(one_mirror(), tail=('MNUM 3 2',)), '3 configurations'),
            'apertures': (zmx([obj(), surf('CLAP 0 25.4 0', 'OBDC 0.0 1.906E+02', stop=True,
                                           radius=-2000.0, disz=-1000.0, glass='MIRROR'),
                               surf('SQAP 4.24E+2 1.92E+2 0')]),
                          r'apertures and obstructions of the surfaces \[1, 2\]'),
            'unknown keyword': (zmx([obj(), surf('ZZZZ 1 2', stop=True, radius=-2000.0,
                                                 disz=-1000.0, glass='MIRROR'), surf()]),
                                r"surface 1: keywords \['ZZZZ'\]")}
        for label, (text, message) in cases.items():
            with self.subTest(label):
                with self.assertWarnsRegex(UserWarning, message):
                    system = self.read_any(text)
                self.assert_same_surfaces(system, nominal)

    def test_curved_surface_with_no_optical_effect(self):
        for kwargs in (dict(radius=100.0), dict(kind='EVENASPH', parm=(1e-3,))):
            with self.subTest(**kwargs):
                text = zmx([obj(), surf(stop=True, disz=10.0), surf(comment='C', **kwargs),
                            surf()])
                with self.assertWarnsRegex(UserWarning, r'\(C\) has no optical effect'):
                    system = self.read_any(text)
                curved = system.surfaces()[1]
                self.assertEqual((curved.kind, curved.curv, curved.has_departure),
                                 ('dummy', 0.0, False))

    def test_parameters_never_ignored_in_silence(self):
        '''A coefficient that the type should not have is an error; zero is accepted'''
        for kind in ('STANDARD', 'XPOLYNOM'):
            with self.subTest(kind):
                self.assert_error(r'parameters \[2\]', zmx(one_mirror(kind=kind, parm=(0.0, 1e-9))))
                self.read(zmx(one_mirror(kind=kind, parm=(0.0, 0.0))))

    def test_wavelength_repeated_after_the_surfaces(self):
        text = zmx(one_mirror(), header=('ENPD 20.0', 'WAVM 1 0.55 1', 'PWAV 1'),
                   tail=('WAVM 1 1.6 1',))
        self.assertEqual(self.read(text).wavelength, 0.55)

    def test_header_keyword_repeated_after_the_surfaces(self):
        '''These words come back in the merit function of the real files'''
        header = ('ENPD 20.0', 'MNUM 1 1')
        system = self.read(zmx(one_mirror(), header=header,
                               tail=('MODE NSC', 'UNIT IN', 'ENPD 99', 'MNUM 3 2')))
        self.assertEqual(system.pupil_diameter, 20.0)
        self.assert_same_surfaces(system, self.read(zmx(one_mirror(), header=header)))

    def test_curved_image(self):
        surfaces = one_mirror()
        surfaces[-1] = surf(comment='image', radius=-800.0, conic=-0.5)
        image = self.read(zmx(surfaces)).surfaces()[-1]
        self.assertEqual((image.curv, image.conic), (1 / (-800 * MM), -0.5))


if __name__ == '__main__':
    unittest.main()
