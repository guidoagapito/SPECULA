import numpy as np
from astropy.io import fits

from specula import cpuArray
from specula.base_data_obj import BaseDataObj
from iteras.lib import storage

ASEC2RAD = np.pi / 180 / 3600


class TracedMaps(BaseDataObj):
    """
    Geometry of an optical system, computed by a ray tracer before the simulation.

    For each source and each pixel of its sensor pupil, a ray is traced through the
    optical system. The maps tell where the ray crosses each surface (M1, DMs, ...), and
    which optical path difference and intensity the nominal design gives to it.
    They are used by :class:`~specula.processing_objects.traced_atmo_propagation.TracedAtmoPropagation`.

    Coordinates are sky-side positions in metres: the position on the surface divided by
    the nominal magnification of the surface, with its nominal rotation removed. For a
    perfect system, a surface conjugated at the altitude h is crossed at x = theta * h + x_pupil
    (source at infinity). They are measured from the centre of the surface.

    The first surface is always the entrance pupil (M1, altitude 0).

    All the arrays are numpy arrays in double precision, on any target device: they are
    only used during the setup of the simulation.
    """
    def __init__(self,
                 pixel_pitch: float,
                 source_names: list,
                 source_polar_coordinates,
                 source_heights,
                 surface_names: list,
                 surface_heights,
                 coords,
                 opd_nm,
                 opd_tilt_arcsec,
                 intensity,
                 weight=None,
                 target_device_idx: int=None,
                 precision: int=None):
        """
        Parameters
        ----------
        pixel_pitch : float [m]
            Pixel pitch of the pupil.
        source_names : list of str
            Names of the sources, the same as in the simulation.
        source_polar_coordinates : array-like [arcsec, deg]
            Direction of each source, shape (n_sources, 2).
        source_heights : array-like [m]
            Distance of each source used by the ray tracer (np.inf for a star), shape
            (n_sources,). For an LGS it is the height at zenith multiplied by the airmass,
            as in AtmoPropagation.
        surface_names : list of str
            Names of the surfaces. The first one is the entrance pupil.
        surface_heights : array-like [m]
            Altitude each surface is conjugated to, shape (n_surfaces,). It must be the
            height of the corresponding layer of the simulation; 0 for the entrance pupil.
        coords : array-like [m]
            Where each ray crosses each surface, shape (n_sources, n_surfaces, 2, n, n),
            with n the number of pixels of the pupil. The third axis is (x, y); the last
            two axes are (row, column), i.e. (y, x).
        opd_nm : array-like [nm]
            Optical path difference of the nominal design, shape (n_sources, n, n). Positive
            for a longer path. The tilt must be removed (see remove_tilt) and given in
            *opd_tilt_arcsec*.
        opd_tilt_arcsec : array-like [arcsec]
            Tilt of the optical path difference of each source along x and y, shape
            (n_sources, 2): its slope on the pixels of the pupil. It is due to the field distortion:
            the real image is not where an ideal system would form it. A positive tilt (longer path
            at positive x) moves the image as if the source were displaced towards negative x.
        intensity : array-like
            Relative intensity on the sensor pupil, shape (n_sources, n, n).
            Pixels that receive no light are 0; their coordinates must still be finite.
        weight : array-like, optional
            Factor to apply to the phase of each surface, shape (n_sources, n_surfaces, n, n):
            the cosine of the incidence angle for a DM. Default is None (1 everywhere).
        target_device_idx : int [1], optional
            Not used: the arrays are always on the CPU.
        precision : int [1], optional
            Not used: the arrays are always in double precision.
        """
        super().__init__(target_device_idx=target_device_idx, precision=precision)

        self.pixel_pitch = float(pixel_pitch)
        self.source_names = list(source_names)
        self.surface_names = list(surface_names)
        self.source_polar_coordinates = self._host_array(source_polar_coordinates)
        self.source_heights = self._host_array(source_heights)
        self.surface_heights = self._host_array(surface_heights)
        self.coords = self._host_array(coords)
        self.opd_nm = self._host_array(opd_nm)
        self.opd_tilt_arcsec = self._host_array(opd_tilt_arcsec)
        self.intensity = self._host_array(intensity)
        self.weight = None if weight is None else self._host_array(weight)
        self._check()

    @staticmethod
    def _host_array(v):
        return np.array(cpuArray(v), dtype=np.float64)

    def _check(self):
        for names, kind in ((self.source_names, 'source'), (self.surface_names, 'surface')):
            if len(names) == 0 or len(set(names)) != len(names):
                raise ValueError(f'The {kind} names must be at least one and all different: {names}')

        if not 0 < self.pixel_pitch < np.inf:
            raise ValueError(f'pixel_pitch must be positive, got {self.pixel_pitch}')

        n_sources, n_surfaces, n = len(self.source_names), len(self.surface_names), self.pixel_pupil
        expected_shapes = {
            'source_polar_coordinates': (n_sources, 2),
            'source_heights': (n_sources,),
            'surface_heights': (n_surfaces,),
            'coords': (n_sources, n_surfaces, 2, n, n),
            'opd_nm': (n_sources, n, n),
            'opd_tilt_arcsec': (n_sources, 2),
            'intensity': (n_sources, n, n),
            'weight': (n_sources, n_surfaces, n, n),
        }
        for name, shape in expected_shapes.items():
            array = getattr(self, name)
            if array is None:
                continue
            if array.shape != shape:
                raise ValueError(f'{name} must have shape {shape}, got {array.shape}')
            if name != 'source_heights' and not np.isfinite(array).all():
                raise ValueError(f'{name} contains values that are not finite')
        if not (self.source_heights > 0).all():             # also NaN
            raise ValueError(f'source_heights must be positive, got {self.source_heights}')
        if self.surface_heights[0] != 0:
            raise ValueError(f'The first surface is the entrance pupil: its height must be 0,'
                             f' got {self.surface_heights[0]}')
        if (self.intensity < 0).any():
            raise ValueError('intensity contains negative values')

    @property
    def pixel_pupil(self):
        """Number of pixels of the pupil"""
        return self.coords.shape[-1]

    def source_index(self, source_name):
        if source_name not in self.source_names:
            raise ValueError(f'Source {source_name} is not in the traced maps: {self.source_names}')
        return self.source_names.index(source_name)

    def surface_index(self, surface_name):
        if surface_name not in self.surface_names:
            raise ValueError(f'Surface {surface_name} is not in the traced maps: {self.surface_names}')
        return self.surface_names.index(surface_name)

    def surface_position(self, source_name, surface_name):
        """Sky-side positions (x, y) [m] where the rays of a source cross a surface"""
        x, y = self.coords[self.source_index(source_name), self.surface_index(surface_name)]
        return x, y

    def pupil_position(self, source_name):
        """Positions (x, y) [m] on the entrance pupil of the rays of a source"""
        return self.surface_position(source_name, self.surface_names[0])

    @staticmethod
    def _pixel_positions(n, pixel_pitch):
        """Positions (x, y) [m] of the pixel centres of the pupil, from the pupil centre"""
        centres = (np.arange(n) - (n - 1) / 2) * pixel_pitch
        return np.meshgrid(centres, centres)

    @staticmethod
    def remove_tilt(opd_nm, lit, pixel_pitch):
        """
        Split the optical path difference of a source in tilt and all the rest.

        Parameters
        ----------
        opd_nm : ndarray [nm]
            Optical path difference, shape (n, n).
        lit : ndarray of bool
            Pixels used for the least-squares fit of the plane, shape (n, n).
        pixel_pitch : float [m]
            Pixel pitch of the pupil.

        Returns
        -------
        opd_nm : ndarray [nm]
            Optical path difference without tilt (the piston is not changed).
        tilt_arcsec : ndarray [arcsec]
            Tilt along x and y, shape (2,).
        """
        x, y = TracedMaps._pixel_positions(opd_nm.shape[0], pixel_pitch)
        planes = np.stack([np.ones(lit.sum()), x[lit], y[lit]], axis=1)
        _, slope_x, slope_y = np.linalg.lstsq(planes, opd_nm[lit], rcond=None)[0]      # [nm/m]
        return opd_nm - slope_x * x - slope_y * y, np.array([slope_x, slope_y]) * 1e-9 / ASEC2RAD

    def tilt_opd_nm(self, source_name):
        """Optical path difference [nm] of the tilt of a source, shape (n, n)"""
        x, y = self._pixel_positions(self.pixel_pupil, self.pixel_pitch)
        tilt_x, tilt_y = self.opd_tilt_arcsec[self.source_index(source_name)] * ASEC2RAD * 1e9    # [nm/m]
        return tilt_x * x + tilt_y * y

    # There is no single value to get/set
    def get_value(self):
        raise NotImplementedError

    def set_value(self, v):
        raise NotImplementedError

    def get_fits_header(self):
        hdr = fits.Header()
        hdr['VERSION'] = 1
        hdr['OBJ_TYPE'] = 'TracedMaps'
        hdr['PIXPITCH'] = self.pixel_pitch
        hdr['N_SRC'] = len(self.source_names)
        hdr['N_SURF'] = len(self.surface_names)
        for i, name in enumerate(self.source_names):
            hdr[f'SRC{i}'] = name
        for i, name in enumerate(self.surface_names):
            hdr[f'SURF{i}'] = name
        return hdr

    def save(self, filename, overwrite=False):
        storage.write_object(filename, self.get_fits_header(),
                             {'source_polar_coordinates': self.source_polar_coordinates,
                              'source_heights': self.source_heights,
                              'surface_heights': self.surface_heights,
                              'coords': self.coords,
                              'opd_nm': self.opd_nm,
                              'opd_tilt_arcsec': self.opd_tilt_arcsec,
                              'intensity': self.intensity,
                              'weight': self.weight},
                             overwrite=overwrite)

    @staticmethod
    def from_header(hdr):
        raise NotImplementedError

    @staticmethod
    def restore(filename, target_device_idx=None):
        with storage.read_object(filename) as f:
            hdr = f.header
            if hdr.get('OBJ_TYPE') != 'TracedMaps':
                raise ValueError(f'Error: file {filename} does not contain a TracedMaps object')
            if hdr['VERSION'] != 1:
                raise ValueError(f"Error: unknown version {hdr['VERSION']} in file {filename}")
            return TracedMaps(
                pixel_pitch=hdr['PIXPITCH'],
                source_names=[hdr[f'SRC{i}'] for i in range(hdr['N_SRC'])],
                source_polar_coordinates=f.read('source_polar_coordinates'),
                source_heights=f.read('source_heights'),
                surface_names=[hdr[f'SURF{i}'] for i in range(hdr['N_SURF'])],
                surface_heights=f.read('surface_heights'),
                coords=f.read('coords'),
                opd_nm=f.read('opd_nm'),
                opd_tilt_arcsec=f.read('opd_tilt_arcsec'),
                intensity=f.read('intensity'),
                weight=f.read('weight') if f.has('weight') else None,
                target_device_idx=target_device_idx)

    def array_for_display(self):
        """Nominal optical path difference of all the sources, without tilt, side by side"""
        return np.hstack(list(self.opd_nm))
