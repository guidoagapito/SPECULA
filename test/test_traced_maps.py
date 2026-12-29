import specula
specula.init(0)  # Default target device

import os
import tempfile
import unittest

from specula import np
from specula.data_objects.traced_maps import TracedMaps

from test.specula_testlib import cpu_and_gpu

N_PIXELS = 10


def maps_arguments():
    '''Arguments of a valid TracedMaps: two sources (star, LGS), two surfaces, random values'''
    rng = np.random.default_rng(1)
    return dict(pixel_pitch=0.1,
                source_names=['ngs', 'lgs'],
                source_polar_coordinates=[[0.0, 0.0], [30.0, 120.0]],
                source_heights=[np.inf, 90e3],
                surface_names=['M1', 'DM'],
                surface_heights=[0.0, 6000.0],
                coords=rng.normal(size=(2, 2, 2, N_PIXELS, N_PIXELS)),
                opd_nm=rng.normal(size=(2, N_PIXELS, N_PIXELS)),
                intensity=rng.uniform(size=(2, N_PIXELS, N_PIXELS)),
                weight=rng.uniform(size=(2, 2, N_PIXELS, N_PIXELS)))


class TestTracedMaps(unittest.TestCase):

    @cpu_and_gpu
    def test_save_restore(self, target_device_idx, xp):
        fields = ['source_polar_coordinates', 'source_heights', 'surface_heights', 'coords',
                  'opd_nm', 'intensity', 'weight']
        for with_weight in (True, False):
            args = maps_arguments()
            if not with_weight:
                args['weight'] = None
            maps = TracedMaps(**args, target_device_idx=target_device_idx)

            with tempfile.TemporaryDirectory() as tmp:
                filename = os.path.join(tmp, 'maps.fits')
                maps.save(filename)
                restored = TracedMaps.restore(filename, target_device_idx=target_device_idx)

            self.assertEqual(restored.pixel_pitch, maps.pixel_pitch)
            self.assertEqual(restored.source_names, ['ngs', 'lgs'])
            self.assertEqual(restored.surface_names, ['M1', 'DM'])
            for name in fields:
                original, copy = getattr(maps, name), getattr(restored, name)
                if original is None:
                    self.assertIsNone(copy, name)
                    continue
                self.assertEqual(copy.dtype, np.float64, name)
                np.testing.assert_array_equal(copy, original, err_msg=name)

    def test_positions(self):
        args = maps_arguments()
        maps = TracedMaps(**args)
        x, y = maps.surface_position('lgs', 'DM')
        np.testing.assert_array_equal(x, args['coords'][1, 1, 0])
        np.testing.assert_array_equal(y, args['coords'][1, 1, 1])
        x, y = maps.pupil_position('lgs')
        np.testing.assert_array_equal(x, args['coords'][1, 0, 0])
        np.testing.assert_array_equal(y, args['coords'][1, 0, 1])

    def test_errors(self):
        args = maps_arguments()

        def with_value(name, value):
            array = np.array(args[name], dtype=float)
            array.flat[-1] = value
            return {name: array}

        cases = {
            'no sources': dict(source_names=[]),
            'duplicate sources': dict(source_names=['ngs', 'ngs']),
            'duplicate surfaces': dict(surface_names=['M1', 'M1']),
            'directions shape': dict(source_polar_coordinates=[[0.0, 0.0]]),
            'heights shape': dict(source_heights=[np.inf]),
            'coords surfaces': dict(coords=args['coords'][:, :1]),
            'coords not square': dict(coords=args['coords'][..., :-1, :]),
            'opd shape': dict(opd_nm=args['opd_nm'][0]),
            'intensity shape': dict(intensity=args['intensity'][:, :-1]),
            'weight shape': dict(weight=args['weight'][:, 0]),
            'NaN coords': with_value('coords', np.nan),
            'inf opd': with_value('opd_nm', np.inf),
            'NaN intensity': with_value('intensity', np.nan),
            'NaN weight': with_value('weight', np.nan),
            'NaN direction': with_value('source_polar_coordinates', np.nan),
            'NaN source distance': with_value('source_heights', np.nan),
            'surface heights shape': dict(surface_heights=[0.0]),
            'NaN surface height': with_value('surface_heights', np.nan),
            'pupil not at the ground': dict(surface_heights=[10.0, 6000.0]),
            'negative intensity': with_value('intensity', -0.1),
        }
        for label, override in cases.items():
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    TracedMaps(**{**args, **override})

        maps = TracedMaps(**args)
        with self.assertRaises(ValueError):
            maps.surface_position('other', 'DM')
        with self.assertRaises(ValueError):
            maps.surface_position('ngs', 'other')
