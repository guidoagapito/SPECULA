import specula
specula.init(0)  # Default target device

import os
import tempfile
import unittest
import unittest.mock

from specula import cp, np, cpuArray
from specula.data_objects.layer import Layer
from specula.data_objects.simul_params import SimulParams
from specula.data_objects.source import Source
from specula.data_objects.traced_maps import TracedMaps
from specula.loop_control import LoopControl
from specula.processing_objects.atmo_propagation import AtmoPropagation
from specula.processing_objects.traced_atmo_propagation import TracedAtmoPropagation
from specula.simul import Simul
from iteras.accelerator import Accelerator
from iteras.data_objects.accelerator import Accelerator as AcceleratorOptions

from test.specula_testlib import cpu_and_gpu

N_PIXELS = 40
PITCH = 0.1
ASEC2RAD = np.pi / (180 * 3600)
PRECISION = 1
# Single precision: phases up to 1e3 nm and layer coordinates up to 1e2 pixels
PHASE_TOL_NM = 2e-3
AMPLITUDE_TOL = 2e-5

# (radius [arcsec], angle [deg], height [m])
STAR_ON_AXIS = (0.0, 0.0, np.inf)
STAR_OFF_AXIS = (30.0, 35.0, np.inf)
LGS = (20.0, 250.0, 90e3)


def grid(n_rows, n_cols):
    '''Positions (x, y) [m] of the pixel centres of a centred array'''
    x = (np.arange(n_cols) - (n_cols - 1) / 2) * PITCH
    y = (np.arange(n_rows) - (n_rows - 1) / 2) * PITCH
    return np.meshgrid(x, y)


def make_sources(target_device_idx, **geometry):
    sources = {}
    for name, (r, phi, height) in geometry.items():
        sources[name] = Source(polar_coordinates=[r, phi], magnitude=8, wavelengthInNm=750,
                               height=height, target_device_idx=target_device_idx,
                               precision=PRECISION)
    return sources


def ideal_position(geometry, altitude, x_pupil, y_pupil, airmass=1.0):
    '''Sky-side position (x, y) on a surface: theta * h + c * x_pupil'''
    r, phi, height = geometry
    cone = 1.0 if np.isinf(height) else (height * airmass - altitude) / (height * airmass)
    x = r * ASEC2RAD * altitude * np.cos(np.radians(phi)) + cone * x_pupil
    y = r * ASEC2RAD * altitude * np.sin(np.radians(phi)) + cone * y_pupil
    return x, y


def make_maps(geometry, surfaces, airmass=1.0, distortion=None,
              opd_nm=None, opd_tilt_arcsec=None, intensity=None, weight=None):
    '''
    Maps of an ideal system. *geometry* is {source: (r, phi, height)}, *surfaces*
    is {name: altitude}, with the pupil first. *distortion* is {surface: function
    (x, y) -> (x, y)}, applied to the ideal positions of that surface.
    '''
    distortion = distortion or {}
    n_src, n_surf = len(geometry), len(surfaces)
    coords = np.zeros((n_src, n_surf, 2, N_PIXELS, N_PIXELS))
    x_pupil, y_pupil = grid(N_PIXELS, N_PIXELS)
    for i, source_geometry in enumerate(geometry.values()):
        for k, (surface, altitude) in enumerate(surfaces.items()):
            x, y = ideal_position(source_geometry, altitude, x_pupil, y_pupil, airmass)
            if surface in distortion:
                x, y = distortion[surface](x, y)
            coords[i, k] = x, y

    shape = (n_src, N_PIXELS, N_PIXELS)
    return TracedMaps(pixel_pitch=PITCH,
                      source_names=list(geometry),
                      source_polar_coordinates=[g[:2] for g in geometry.values()],
                      source_heights=[g[2] * airmass for g in geometry.values()],
                      surface_names=list(surfaces),
                      surface_heights=list(surfaces.values()),
                      coords=coords,
                      opd_nm=np.zeros(shape) if opd_nm is None else opd_nm,
                      opd_tilt_arcsec=np.zeros((n_src, 2)) if opd_tilt_arcsec is None else opd_tilt_arcsec,
                      intensity=np.ones(shape) if intensity is None else intensity,
                      weight=weight)


def make_layer(target_device_idx, phase, amplitude=1.0, height=0.0, **kwargs):
    n_rows, n_cols = phase.shape
    layer = Layer(n_cols, n_rows, PITCH, height, precision=PRECISION,
                  target_device_idx=target_device_idx, **kwargs)
    set_layer(layer, phase, amplitude)
    return layer


def set_layer(layer, phase, amplitude=1.0, t=1):
    '''Change a layer in place'''
    layer.phaseInNm[:] = layer.to_xp(phase)
    layer.A[:] = layer.to_xp(np.broadcast_to(amplitude, phase.shape).copy())
    layer.generation_time = t


def smooth_phase(size, seed):
    '''A few long-wavelength sinusoids [nm] on a size x size layer'''
    rng = np.random.default_rng(seed)
    x, y = grid(size, size)
    phase = np.zeros((size, size))
    for _ in range(4):
        fx, fy = rng.uniform(-0.3, 0.3, size=2)     # [cycles/m]
        phase += rng.uniform(50, 150) * np.cos(2 * np.pi * (fx * x + fy * y) + rng.uniform(0, 6))
    return phase


# Phase ramp: offset [nm], slope in x and in y [nm/m]
RAMP_A = (100.0, 80.0, -50.0)
RAMP_B = (-30.0, 20.0, 60.0)


def ramp(coefficients, x, y):
    offset, slope_x, slope_y = coefficients
    return offset + slope_x * x + slope_y * y


def ramp_layer(target_device_idx, coefficients, shape=(100, 100), **kwargs):
    return make_layer(target_device_idx, ramp(coefficients, *grid(*shape)), **kwargs)


def simul_params(zenith=0.0):
    return SimulParams(N_PIXELS, PITCH, zenithAngleInDeg=zenith)


def make_traced(target_device_idx, sources, maps, common_layer_maps,
                cls=TracedAtmoPropagation, zenith=0.0, **kwargs):
    return cls(simul_params(zenith), sources, maps, common_layer_maps,
               target_device_idx=target_device_idx, precision=PRECISION, **kwargs)


def setup_prop(prop, common, atmo=()):
    prop.inputs['common_layer_list'].set(list(common))
    prop.inputs['atmo_layer_list'].set(list(atmo))
    prop.setup()


def step(prop, t=1):
    prop.check_ready(t)
    prop.trigger()
    prop.post_trigger()


def output(prop, name):
    '''Amplitude and phase of a source, as numpy arrays'''
    ef = prop.outputs['out_' + name + '_ef']
    return cpuArray(ef.A).copy(), cpuArray(ef.phaseInNm).copy()


def assert_field(prop, name, amplitude, phase):
    out_amplitude, out_phase = output(prop, name)
    np.testing.assert_allclose(out_amplitude, np.broadcast_to(amplitude, out_amplitude.shape),
                               rtol=0, atol=AMPLITUDE_TOL, err_msg=f'{name} amplitude')
    np.testing.assert_allclose(out_phase, np.broadcast_to(phase, out_phase.shape),
                               rtol=0, atol=PHASE_TOL_NM, err_msg=f'{name} phase')


class TestIdealMaps(unittest.TestCase):
    '''With the maps of an ideal system the result is that of AtmoPropagation'''

    COMMON_HEIGHTS = {'M1': 0.0, 'DM': 6000.0}
    UNMAPPED_HEIGHT = 3000.0

    def layers(self, target_device_idx):
        x, y = grid(N_PIXELS, N_PIXELS)
        r = np.hypot(x, y)
        stop = ((r <= 2.0) & (r >= 0.5)).astype(float)
        common = [make_layer(target_device_idx, np.zeros_like(stop), stop),
                  make_layer(target_device_idx, smooth_phase(100, 1),
                             height=self.COMMON_HEIGHTS['DM']),
                  make_layer(target_device_idx, smooth_phase(100, 2),
                             height=self.UNMAPPED_HEIGHT)]
        atmo = [make_layer(target_device_idx, smooth_phase(100, 3), height=500.0),
                make_layer(target_device_idx, smooth_phase(100, 4), height=9000.0)]
        return common, atmo

    def compare(self, target_device_idx, geometry, zenith=0.0, **kwargs):
        sources = make_sources(target_device_idx, **geometry)
        airmass = 1 / np.cos(np.radians(zenith))
        # Common layers are not scaled with the airmass, the LGS distance is
        maps = make_maps(geometry, self.COMMON_HEIGHTS, airmass=airmass)

        plain = AtmoPropagation(simul_params(zenith), sources, precision=PRECISION,
                                target_device_idx=target_device_idx, **kwargs)
        traced = make_traced(target_device_idx, sources, maps, ['M1', 'DM', None],
                             zenith=zenith, **kwargs)
        for prop in (plain, traced):
            setup_prop(prop, *self.layers(target_device_idx))
            step(prop)

        for name in geometry:
            assert_field(traced, name, *output(plain, name))
        return plain

    @cpu_and_gpu
    def test_stars_and_lgs(self, target_device_idx, xp):
        plain = self.compare(target_device_idx,
                             dict(axis=STAR_ON_AXIS, off=STAR_OFF_AXIS, lgs=LGS))
        # The comparison is not trivial: the sources see different fields
        self.assertGreater(np.abs(output(plain, 'axis')[1] - output(plain, 'off')[1]).max(), 10)
        self.assertGreater(np.abs(output(plain, 'axis')[1] - output(plain, 'lgs')[1]).max(), 10)

    @cpu_and_gpu
    def test_zenith_angle(self, target_device_idx, xp):
        self.compare(target_device_idx,
                     dict(axis=STAR_ON_AXIS, off=STAR_OFF_AXIS, lgs=LGS), zenith=40.0)

    @cpu_and_gpu
    def test_chromatic_effect(self, target_device_idx, xp):
        kwargs = dict(enable_chromatic_effect=True, telescope_altitude_m=3000.0,
                      chromatic_reference_wavelengthInNm=2200.0)
        geometry = dict(axis=STAR_ON_AXIS, off=STAR_OFF_AXIS)
        plain = self.compare(target_device_idx, geometry, zenith=40.0, **kwargs)
        shifts = [s for d in plain.chromatic_shifts_m.values() for s in d.values()]
        self.assertGreater(np.max(np.abs(shifts)), 0.1 * PITCH)


def distortion(x, y):
    '''Shift, rotation, anamorphic scale and a cubic term'''
    angle = np.radians(4.0)
    xs, ys = 1.04 * x, 0.97 * y
    xr = np.cos(angle) * xs - np.sin(angle) * ys
    yr = np.sin(angle) * xs + np.cos(angle) * ys
    return xr + 0.23 + 0.01 * x ** 3, yr - 0.17 + 0.008 * y ** 3


class TestDistortion(unittest.TestCase):
    '''Bilinear interpolation is exact on a linear ramp'''

    @cpu_and_gpu
    def test_distorted_surface(self, target_device_idx, xp):
        geometry = dict(axis=STAR_ON_AXIS, off=STAR_OFF_AXIS)
        surfaces = {'M1': 0.0, 'DM': 6000.0}
        maps = make_maps(geometry, surfaces, distortion={'DM': distortion})
        prop = make_traced(target_device_idx, make_sources(target_device_idx, **geometry),
                           maps, ['DM'])
        # Not square, to catch exchanged rows and columns
        setup_prop(prop, [ramp_layer(target_device_idx, RAMP_A, shape=(80, 120), height=6000.0)])
        step(prop)

        x_pupil, y_pupil = grid(N_PIXELS, N_PIXELS)
        for name, source_geometry in geometry.items():
            x, y = distortion(*ideal_position(source_geometry, 6000.0, x_pupil, y_pupil))
            assert_field(prop, name, 1.0, ramp(RAMP_A, x, y))

    @cpu_and_gpu
    def test_distorted_pupil_reaches_unmapped_layers(self, target_device_idx, xp):
        geometry = dict(off=STAR_OFF_AXIS, lgs=LGS)
        maps = make_maps(geometry, {'M1': 0.0}, distortion={'M1': distortion})
        prop = make_traced(target_device_idx, make_sources(target_device_idx, **geometry),
                           maps, [None])
        setup_prop(prop,
                   [ramp_layer(target_device_idx, RAMP_A, height=4000.0)],
                   [ramp_layer(target_device_idx, RAMP_B, shape=(80, 120), height=7000.0)])
        step(prop)

        x_pupil, y_pupil = distortion(*grid(N_PIXELS, N_PIXELS))
        for name, source_geometry in geometry.items():
            expected = (ramp(RAMP_A, *ideal_position(source_geometry, 4000.0, x_pupil, y_pupil))
                        + ramp(RAMP_B, *ideal_position(source_geometry, 7000.0, x_pupil, y_pupil)))
            assert_field(prop, name, 1.0, expected)


class TestStaticTerms(unittest.TestCase):
    '''
    phase = sum of weight * layer phase + nominal OPD
    amplitude = product of the layer amplitudes * sqrt(intensity)
    '''
    GEOMETRY = dict(one=STAR_ON_AXIS, two=STAR_OFF_AXIS)
    SURFACES = {'M1': 0.0, 'DM': 6000.0}
    DM_AMPLITUDE, ATMO_AMPLITUDE = 0.8, 0.9

    def static_terms(self):
        '''Different values for each source and each surface'''
        x, y = grid(N_PIXELS, N_PIXELS)
        opd = np.stack([10.0 + 5.0 * x, -20.0 + 7.0 * y])
        intensity = np.stack([0.25 + 0.05 * (x + 2.0), 1.5 + 0.1 * (y + 2.0)])
        weight = np.stack([[0.5 + 0.02 * x, 0.9 + 0.03 * y],     # source one: M1, DM
                           [0.6 - 0.02 * y, 0.7 - 0.03 * x]])    # source two: M1, DM
        return opd, intensity, weight

    def layers(self, target_device_idx):
        dm = ramp_layer(target_device_idx, RAMP_A, amplitude=self.DM_AMPLITUDE, height=6000.0)
        unmapped = ramp_layer(target_device_idx, (15.0, -10.0, 5.0), height=2000.0)
        atmo = ramp_layer(target_device_idx, RAMP_B,
                          amplitude=self.ATMO_AMPLITUDE, height=9000.0)
        return [dm, unmapped], [atmo]

    def check(self, target_device_idx, use_opd, use_intensity, use_weight):
        opd, intensity, weight = self.static_terms()
        maps = make_maps(self.GEOMETRY, self.SURFACES,
                         opd_nm=opd if use_opd else None,
                         intensity=intensity if use_intensity else None,
                         weight=weight if use_weight else None)
        prop = make_traced(target_device_idx, make_sources(target_device_idx, **self.GEOMETRY),
                           maps, ['DM', None])
        setup_prop(prop, *self.layers(target_device_idx))
        step(prop)

        x_pupil, y_pupil = grid(N_PIXELS, N_PIXELS)
        for i, (name, geometry) in enumerate(self.GEOMETRY.items()):
            def seen(coefficients, altitude):
                return ramp(coefficients, *ideal_position(geometry, altitude, x_pupil, y_pupil))

            dm_weight = weight[i, 1] if use_weight else 1.0
            phase = (dm_weight * seen(RAMP_A, 6000.0)
                     + seen((15.0, -10.0, 5.0), 2000.0)
                     + seen(RAMP_B, 9000.0))
            amplitude = self.DM_AMPLITUDE * self.ATMO_AMPLITUDE
            if use_opd:
                phase = phase + opd[i]
            if use_intensity:
                amplitude = amplitude * np.sqrt(intensity[i])
            assert_field(prop, name, amplitude, phase)

    @cpu_and_gpu
    def test_nominal_opd(self, target_device_idx, xp):
        self.check(target_device_idx, True, False, False)

    @cpu_and_gpu
    def test_nominal_tilt(self, target_device_idx, xp):
        '''Applied only if requested'''
        tilt = np.array([[0.02, 0.0], [-0.01, 0.03]])       # [arcsec]
        x, y = grid(N_PIXELS, N_PIXELS)
        for apply_nominal_tilt in (False, True):
            prop = make_traced(target_device_idx, make_sources(target_device_idx, **self.GEOMETRY),
                               make_maps(self.GEOMETRY, self.SURFACES, opd_tilt_arcsec=tilt), [None],
                               apply_nominal_tilt=apply_nominal_tilt)
            setup_prop(prop, [make_layer(target_device_idx, np.zeros((100, 100)))])
            step(prop)
            for name, slope in zip(self.GEOMETRY, tilt * ASEC2RAD * 1e9):
                assert_field(prop, name, 1.0, apply_nominal_tilt * (slope[0] * x + slope[1] * y))

    @cpu_and_gpu
    def test_intensity(self, target_device_idx, xp):
        self.check(target_device_idx, False, True, False)

    @cpu_and_gpu
    def test_weight(self, target_device_idx, xp):
        self.check(target_device_idx, False, False, True)

    @cpu_and_gpu
    def test_all_together(self, target_device_idx, xp):
        self.check(target_device_idx, True, True, True)

    @cpu_and_gpu
    def test_double_precision(self, target_device_idx, xp):
        '''The tolerances are out of reach in single precision'''
        with unittest.mock.patch.multiple(__name__, PRECISION=0, PHASE_TOL_NM=1e-9, AMPLITUDE_TOL=1e-12):
            self.check(target_device_idx, True, True, True)


class TestSeveralSteps(unittest.TestCase):
    GEOMETRY = dict(one=STAR_ON_AXIS, two=STAR_OFF_AXIS)
    N_STEPS = 6

    def run_steps(self, target_device_idx, accelerate=False):
        '''
        Change the DM-like layer in place at each step, and check each output.
        Returns the propagation object.
        '''
        x, y = grid(N_PIXELS, N_PIXELS)
        opd = np.stack([10.0 + 5.0 * x, -20.0 + 7.0 * y])
        intensity = np.stack([np.full_like(x, 0.64), np.full_like(x, 0.36)])
        weight = np.full((2, 2, N_PIXELS, N_PIXELS), 0.75)
        maps = make_maps(self.GEOMETRY, {'M1': 0.0, 'DM': 6000.0},
                         opd_nm=opd, intensity=intensity, weight=weight)
        prop = make_traced(target_device_idx, make_sources(target_device_idx, **self.GEOMETRY),
                           maps, ['DM'])
        layer = ramp_layer(target_device_idx, RAMP_A, height=6000.0)
        setup_prop(prop, [layer])

        loop = LoopControl()
        loop.add(prop, 0)
        if accelerate:
            Accelerator(AcceleratorOptions(on_error='raise')).apply([prop])
        loop.start(run_time=self.N_STEPS * 1e-3, dt=1e-3)

        for i in range(self.N_STEPS):
            coefficients = (50.0 * i, 30.0 - 10.0 * i, 5.0 * i ** 2)
            layer_amplitude = 1.0 - 0.1 * i
            # Time of the step that is about to run
            set_layer(layer, ramp(coefficients, *grid(*layer.size)), layer_amplitude,
                      t=prop.seconds_to_t(i * 1e-3))
            loop.iter()
            for k, (name, geometry) in enumerate(self.GEOMETRY.items()):
                position = ideal_position(geometry, 6000.0, x, y)
                assert_field(prop, name, layer_amplitude * np.sqrt(intensity[k]),
                             0.75 * ramp(coefficients, *position) + opd[k])
        loop.finish()
        return prop

    @cpu_and_gpu
    def test_output_follows_the_layers(self, target_device_idx, xp):
        self.run_steps(target_device_idx)

    @unittest.skipIf(cp is None, 'Cupy not found')
    def test_with_accelerator(self):
        prop = self.run_steps(0, accelerate=True)
        self.assertIsNotNone(prop._accel.graph)


class TestLayerSizes(unittest.TestCase):

    @cpu_and_gpu
    def test_sizes_without_a_common_block(self, target_device_idx, xp):
        '''Sizes that are not a multiple of the block used to fill the pixels outside the mask'''
        for shape in [(101, 101), (40, 41), (41, 40)]:
            with self.subTest(shape=shape):
                mask = np.hypot(*grid(*shape)) < 1.5
                prop = make_traced(target_device_idx,
                                   make_sources(target_device_idx, one=STAR_ON_AXIS),
                                   make_maps(dict(one=STAR_ON_AXIS), {'M1': 0.0}), [None])
                setup_prop(prop, [make_layer(target_device_idx, 100.0 * mask, mask.astype(float))])
                step(prop)
                amplitude, phase = output(prop, 'one')
                self.assertTrue(np.isfinite(phase).all())
                np.testing.assert_allclose(phase[amplitude > 0], 100.0, rtol=0, atol=PHASE_TOL_NM)


def half_pixel_off(x, y):
    '''Distortion that puts the rays between the pixels of a layer, in x and in y'''
    return x + PITCH / 2, y + PITCH / 2


class TestMaskEdge(unittest.TestCase):

    def propagate(self, target_device_idx, slope=0.0, extend=True):
        '''Phase of 100 nm plus a tilt [nm/m] inside the mask, 0 outside; rays between the pixels'''
        x, y = grid(60, 60)
        mask = np.hypot(x, y) <= 1.5
        maps = make_maps(dict(one=STAR_ON_AXIS), {'M1': 0.0, 'DM': 0.0},
                         distortion={'DM': half_pixel_off})
        prop = make_traced(target_device_idx,
                           make_sources(target_device_idx, one=STAR_ON_AXIS), maps, ['DM'])
        setup_prop(prop, [make_layer(target_device_idx, (100.0 + slope * x) * mask, mask.astype(float))])
        if not extend:
            prop._edge_pixels = []      # no pixel outside the mask is filled
        step(prop)
        return output(prop, 'one')

    @cpu_and_gpu
    def test_phase_outside_the_mask_is_not_seen(self, target_device_idx, xp):
        amplitude, phase = self.propagate(target_device_idx)
        edge = (amplitude > 0) & (amplitude < 1)
        self.assertGreater(edge.sum(), 20)
        np.testing.assert_allclose(phase[amplitude > 0], 100.0, rtol=0, atol=PHASE_TOL_NM)

        # Without extending the phase, the same edge pixels are contaminated by the zeros
        amplitude, phase = self.propagate(target_device_idx, extend=False)
        self.assertLess(phase[edge].min(), 80.0)

    @cpu_and_gpu
    def test_tilt_at_the_edge(self, target_device_idx, xp):
        '''The phase at the edge is that of the nearest valid pixel: wrong by less than one pixel of slope'''
        slope = 1000.0
        amplitude, phase = self.propagate(target_device_idx, slope)
        x, _ = grid(N_PIXELS, N_PIXELS)
        error = phase - (100.0 + slope * (x + PITCH / 2))
        self.assertLess(np.abs(error[amplitude > 0.999]).max(), PHASE_TOL_NM)
        edge = (amplitude > 0) & (amplitude < 0.999)
        self.assertLess(np.abs(error[edge]).max(), slope * PITCH)
        self.assertLess(np.sqrt(np.mean(error[edge] ** 2)), 0.5 * slope * PITCH)

    @cpu_and_gpu
    def test_mask_that_changes(self, target_device_idx, xp):
        '''The mask of a pupil stop can change during the simulation, because its phase is zero'''
        r = np.hypot(*grid(60, 60))
        dm_mask = r <= 2.0      # fixed, larger than all the stops
        maps = make_maps(dict(one=STAR_ON_AXIS), {'M1': 0.0, 'DM': 0.0},
                         distortion={'M1': half_pixel_off, 'DM': half_pixel_off})
        prop = make_traced(target_device_idx, make_sources(target_device_idx, one=STAR_ON_AXIS),
                           maps, ['M1', 'DM'])
        radii = [1.5, 1.2, 1.7]
        stop = make_layer(target_device_idx, np.zeros_like(r), (r <= radii[0]).astype(float))
        dm = make_layer(target_device_idx, 100.0 * dm_mask, dm_mask.astype(float))
        setup_prop(prop, [stop, dm])

        for t, radius in enumerate(radii, start=1):
            mask = (r <= radius).astype(float)
            set_layer(stop, np.zeros_like(r), mask, t=t)
            step(prop, t)
            amplitude, phase = output(prop, 'one')
            # Each ray is in the middle of 4 pixels; the pupil starts at pixel 10 of the layer
            mean4 = (mask[:-1, :-1] + mask[1:, :-1] + mask[:-1, 1:] + mask[1:, 1:]) / 4
            np.testing.assert_allclose(amplitude, mean4[10:10 + N_PIXELS, 10:10 + N_PIXELS],
                                       rtol=0, atol=AMPLITUDE_TOL)
            np.testing.assert_allclose(phase[amplitude > 0], 100.0, rtol=0, atol=PHASE_TOL_NM)

    @unittest.skipIf(cp is None, 'Cupy not found')
    def test_with_accelerator(self):
        '''The filling of the pixels outside the mask is part of the CUDA graph'''
        n_steps = 6
        mask = np.hypot(*grid(60, 60)) <= 1.5
        maps = make_maps(dict(one=STAR_ON_AXIS), {'M1': 0.0, 'DM': 0.0},
                         distortion={'DM': half_pixel_off})
        prop = make_traced(0, make_sources(0, one=STAR_ON_AXIS), maps, ['DM'])
        dm = make_layer(0, np.zeros((60, 60)), mask.astype(float))
        setup_prop(prop, [dm])

        loop = LoopControl()
        loop.add(prop, 0)
        Accelerator(AcceleratorOptions(on_error='raise')).apply([prop])
        loop.start(run_time=n_steps * 1e-3, dt=1e-3)
        for i in range(n_steps):
            value = 100.0 * (i + 1)
            # Zero outside the mask again: the pixels must be filled at each step
            set_layer(dm, value * mask, mask.astype(float), t=prop.seconds_to_t(i * 1e-3))
            loop.iter()
            amplitude, phase = output(prop, 'one')
            self.assertGreater(((amplitude > 0) & (amplitude < 1)).sum(), 20)
            np.testing.assert_allclose(phase[amplitude > 0], value, rtol=0, atol=PHASE_TOL_NM,
                                       err_msg=f'step {i}')
        loop.finish()
        self.assertIsNotNone(prop._accel.graph)


class TestVignettingWarning(unittest.TestCase):

    def warnings(self, dm_radius, displacement, stop_name='M1', high_radius=None):
        '''
        Pupil stop of 1.5 m radius with a central hole, and a DM with a mask of radius *dm_radius*.
        With *high_radius*, also a layer without a map at 5000 m with a mask of that radius.
        '''
        r = np.hypot(*grid(N_PIXELS, N_PIXELS))
        r_dm = np.hypot(*grid(60, 60))
        stop = ((r < 1.5) & (r > 0.4)).astype(float)
        dm = ((r_dm < dm_radius) & (r_dm > 0.4 - 2 * displacement)).astype(float)
        maps = make_maps(dict(one=STAR_ON_AXIS), {'M1': 0.0, 'DM': 0.0},
                         distortion={'DM': lambda x, y: (x + displacement, y)})
        names = [stop_name, 'DM']
        layers = [make_layer(-1, 0 * stop, stop), make_layer(-1, 0 * dm, dm)]
        if high_radius is not None:
            high = (r_dm < high_radius).astype(float)
            names.append(None)
            layers.append(make_layer(-1, 0 * high, high, height=5000.0))
        prop = make_traced(-1, make_sources(-1, one=STAR_ON_AXIS), maps, names)
        with unittest.mock.patch.object(prop.logger, 'warning') as warning:
            setup_prop(prop, layers)
        return [call.args[0] for call in warning.call_args_list]

    def test_warning(self):
        # The hole of the stop is not a reason to warn
        self.assertEqual(self.warnings(1.5, 0.0), [])
        # Mask as large as the pupil: the distortion moves rays outside it
        messages = self.warnings(1.5, 0.15)
        self.assertEqual(len(messages), 1)
        self.assertIn('mask of the layer DM', messages[0])
        # Mask with a margin
        self.assertEqual(self.warnings(1.8, 0.15), [])

    def test_pupil_stop_without_a_map(self):
        '''A layer without a map at 0 m is on the entrance pupil, as the surface M1'''
        self.assertEqual(self.warnings(1.5, 0.0, stop_name=None), [])
        messages = self.warnings(1.5, 0.15, stop_name=None)
        self.assertEqual(len(messages), 1)
        self.assertIn('mask of the layer DM', messages[0])

    def test_high_layer_without_a_map_is_not_a_pupil_stop(self):
        '''Its small mask must not hide the vignetting of the DM'''
        messages = self.warnings(1.5, 0.15, stop_name=None, high_radius=0.2)
        self.assertEqual(len(messages), 1)
        self.assertIn('mask of the layer DM', messages[0])


class TestErrors(unittest.TestCase):

    GEOMETRY = dict(off=STAR_OFF_AXIS)

    def build(self, target_device_idx, geometry=None, sources=None, common_layer_maps=('DM',),
              layer_kwargs=None, atmo_kwargs=None, size=100, pixel_pupil=N_PIXELS,
              pitch=PITCH, intensity=None, **maps_kwargs):
        maps = make_maps(geometry or self.GEOMETRY, {'M1': 0.0, 'DM': 6000.0},
                         intensity=intensity, **maps_kwargs)
        sources = make_sources(target_device_idx, **(sources or self.GEOMETRY))
        prop = TracedAtmoPropagation(SimulParams(pixel_pupil, pitch), sources, maps,
                                     list(common_layer_maps),
                                     target_device_idx=target_device_idx, precision=PRECISION)
        common = ramp_layer(target_device_idx, RAMP_A, shape=(size, size),
                            **{'height': 6000.0, **(layer_kwargs or {})})
        atmo = ramp_layer(target_device_idx, RAMP_B, **{'height': 500.0, **(atmo_kwargs or {})})
        setup_prop(prop, [common], [atmo])
        return prop

    @cpu_and_gpu
    def test_errors(self, target_device_idx, xp):
        r, phi, height = STAR_OFF_AXIS
        cases = {
            'source not in the maps': (dict(sources=dict(other=STAR_OFF_AXIS)),
                                       'not in the traced maps'),
            'wrong radius': (dict(sources=dict(off=(r + 0.01, phi, height))), 'traced for'),
            'wrong angle': (dict(sources=dict(off=(r, phi + 0.1, height))), 'traced for'),
            'wrong height': (dict(sources=dict(off=(r, phi, 90e3))), 'height'),
            'wrong pupil size': (dict(pixel_pupil=N_PIXELS + 2), 'pixels'),
            'wrong pixel pitch': (dict(pitch=PITCH * 1.01), 'pixels'),
            'unknown surface': (dict(common_layer_maps=['M4']), 'not in the traced maps'),
            'wrong layer height': (dict(layer_kwargs=dict(height=12000.0)), 'conjugated at'),
            'too few maps': (dict(common_layer_maps=[]), 'common_layer_maps'),
            'too many maps': (dict(common_layer_maps=['DM', None]), 'common_layer_maps'),
            'rotated layer': (dict(layer_kwargs=dict(rotInDeg=1.0)), 'own shift'),
            'shifted layer': (dict(layer_kwargs=dict(shiftXYinPixel=(0.0, 1.0))), 'own shift'),
            'magnified layer': (dict(layer_kwargs=dict(magnification=1.1)), 'own shift'),
            'demagnified layer': (dict(layer_kwargs=dict(magnification=0.9)), 'own shift'),
            'rotated atmo layer': (dict(atmo_kwargs=dict(rotInDeg=1.0)), 'own shift'),
            'layer too small': (dict(size=40), 'fall outside'),
            'layer above the source': (dict(geometry=dict(off=LGS), sources=dict(off=LGS),
                                            atmo_kwargs=dict(height=95e3)), 'not below'),
        }
        for label, (kwargs, message) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, message):
                    self.build(target_device_idx, **kwargs)

    @cpu_and_gpu
    def test_height_of_a_satellite_in_single_precision(self, target_device_idx, xp):
        '''The distance, height x airmass, must be right to 1 m also at 2e7 m'''
        r, phi, _ = STAR_OFF_AXIS
        height, zenith = 1e7, 60.0
        airmass = 1 / np.cos(np.radians(zenith))
        sources = make_sources(target_device_idx, sat=(r, phi, height))

        def build(traced_distance):
            maps = make_maps(dict(sat=(r, phi, traced_distance / airmass)), {'M1': 0.0},
                             airmass=airmass)
            make_traced(target_device_idx, sources, maps, [None], zenith=zenith)

        build(height * airmass)
        with self.assertRaisesRegex(ValueError, 'maps were traced for'):
            build(height * airmass + 5.0)

    @cpu_and_gpu
    def test_layer_with_another_pixel_pitch(self, target_device_idx, xp):
        prop = make_traced(target_device_idx, make_sources(target_device_idx, **self.GEOMETRY),
                           make_maps(self.GEOMETRY, {'M1': 0.0}), [None])
        layer = Layer(100, 100, 2 * PITCH, 0.0, target_device_idx=target_device_idx)
        with self.assertRaisesRegex(ValueError, 'has pixels of'):
            setup_prop(prop, [layer])

    @cpu_and_gpu
    def test_edge_of_the_layer(self, target_device_idx, xp):
        '''A ray up to half a pixel beyond the last pixel centre is accepted'''
        for shift, valid in ((0.45 * PITCH, True), (0.55 * PITCH, False)):
            maps = make_maps(dict(one=STAR_ON_AXIS), {'M1': 0.0},
                             distortion={'M1': lambda x, y: (x + shift, y)})
            prop = make_traced(target_device_idx, make_sources(target_device_idx, one=STAR_ON_AXIS),
                               maps, ['M1'])
            layer = make_layer(target_device_idx, np.zeros((N_PIXELS, N_PIXELS)))
            with self.subTest(shift=shift):
                if valid:
                    setup_prop(prop, [layer])
                else:
                    with self.assertRaisesRegex(ValueError, 'fall outside'):
                        setup_prop(prop, [layer])

    @cpu_and_gpu
    def test_valid_case_and_rays_without_light_outside(self, target_device_idx, xp):
        self.build(target_device_idx)       # the base of the error table is valid

        def far_corner(x, y):
            x = x.copy()
            x[0, 0] = 100.0
            return x, y

        with self.assertRaisesRegex(ValueError, '1 rays fall outside'):
            self.build(target_device_idx, distortion={'DM': far_corner})

        intensity = np.ones((1, N_PIXELS, N_PIXELS))
        intensity[0, 0, 0] = 0.0
        prop = self.build(target_device_idx, distortion={'DM': far_corner}, intensity=intensity)
        step(prop)
        amplitude, phase = output(prop, 'off')
        self.assertEqual(amplitude[0, 0], 0.0)
        self.assertTrue(np.isfinite(phase).all())


class TestSimul(unittest.TestCase):

    def test_build_from_parameters(self):
        geometry = dict(star=STAR_OFF_AXIS)
        maps = make_maps(geometry, {'M1': 0.0})
        with tempfile.TemporaryDirectory() as root_dir:
            os.mkdir(os.path.join(root_dir, 'traced_maps'))
            maps.save(os.path.join(root_dir, 'traced_maps', 'ideal.fits'))
            params = {
                'main': {'class': 'SimulParams', 'root_dir': root_dir,
                         'pixel_pupil': N_PIXELS, 'pixel_pitch': PITCH},
                'star': {'class': 'Source', 'polar_coordinates': list(STAR_OFF_AXIS[:2]),
                         'magnitude': 8, 'wavelengthInNm': 750},
                'prop': {'class': 'TracedAtmoPropagation', 'simul_params_ref': 'main',
                         'source_dict_ref': ['star'], 'traced_maps_object': 'ideal',
                         'common_layer_maps': ['M1', None]},
            }
            simul = Simul('dummy.yml')
            simul.build_objects(params)

        prop = simul.objs['prop']
        self.assertIsInstance(prop, TracedAtmoPropagation)
        self.assertEqual(prop.common_layer_maps, ['M1', None])
        np.testing.assert_array_equal(prop.traced_maps.coords, maps.coords)
