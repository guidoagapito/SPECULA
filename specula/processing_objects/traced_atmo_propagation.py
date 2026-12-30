import numpy as np

from specula import cpuArray
from specula.data_objects.simul_params import SimulParams
from specula.data_objects.traced_maps import TracedMaps
from specula.lib.geometric_propagation import footprint
from specula.processing_objects.atmo_propagation import AtmoPropagation
from iteras.lib.interp2d import Interp2D
from scipy.ndimage import distance_transform_edt


class TracedAtmoPropagation(AtmoPropagation):
    """
    Geometric propagation through an optical system computed by a ray tracer.

    It is an :class:`~specula.processing_objects.atmo_propagation.AtmoPropagation` in which
    the point where each ray crosses each layer comes from a
    :class:`~specula.data_objects.traced_maps.TracedMaps` object, instead of from the
    height, shift, rotation and magnification of the layer. So it includes the distortion of
    the pupil and of the DMs, different for each source.

    For each source and each pixel of the pupil:

        phase = sum over the layers of  weight * layer phase(x, y)  +  nominal OPD
        amplitude = product over the layers of  layer amplitude(x, y)  *  sqrt(intensity)

    where (x, y) is the point of the layer crossed by the ray:

    - common layers with a map (see *common_layer_maps*): the traced position;
    - all the other layers, i.e. the turbulence and the common layers without a map: the ray
      is a straight line above the entrance pupil, from the traced position (x_p, y_p) on it.
      At the height h it is at theta * h + c * x_p, with c = 1 for a star and (H - h) / H for a
      source at the height H (plus the chromatic shift, if enabled).

    The geometry comes from the maps only: a layer with its own shift, rotation or
    magnification is an error, and so is a source or a layer with a direction or height
    different from those used by the ray tracer.

    The field distortion of the system moves the image of an off-axis source: it is the tilt of
    the nominal OPD. By default it is not applied, that is, each sensor is centred on the real
    image of its source. With *apply_nominal_tilt* the sensors are where an ideal system would
    form the images, and they see the tilt. The direction of the source on the sky, and so the
    footprints on the layers, are the same in the two cases.

    Close to the edge of the mask of a common layer the interpolation also reads pixels
    outside the mask: they are set to the phase of the nearest pixel inside, in the layer itself.

    Fresnel propagation, upwards propagation and one output per layer are not available.
    """
    # The maps are only used during the setup
    host_data_objects = ('traced_maps',)

    # Largest difference between the simulation and the maps
    _direction_tolerance_arcsec = 1e-3
    _height_tolerance_m = 1.0

    def __init__(self,
                 simul_params: SimulParams,
                 source_dict: dict,
                 traced_maps: TracedMaps,
                 common_layer_maps: list,
                 apply_nominal_tilt: bool=False,
                 telescope_altitude_m: float=None,
                 enable_chromatic_effect: bool=False,
                 chromatic_reference_wavelengthInNm: float=None,
                 target_device_idx: int=None,
                 precision: int=None):
        """
        Parameters
        ----------
        simul_params : SimulParams
            Simulation parameters.
        source_dict : dict
            Dictionary of the sources. Their names must be in *traced_maps*.
        traced_maps : TracedMaps
            Maps computed by the ray tracer.
        common_layer_maps : list of str or None
            Name of the surface of *traced_maps* for each layer of the input
            *common_layer_list*, in the same order. None (null in a yml file) for a layer
            without a map, that is ideally conjugated at its height.
        apply_nominal_tilt : bool
            Add the tilt of the nominal OPD, for all the sources (default: False).
        telescope_altitude_m : float [m], optional
            See AtmoPropagation (default: None).
        enable_chromatic_effect : bool
            See AtmoPropagation (default: False). It is applied to the atmospheric layers only.
        chromatic_reference_wavelengthInNm : float [nm], optional
            See AtmoPropagation (default: None).
        target_device_idx : int [1], optional
            Target device index for computation (CPU/GPU). Default is None (uses global setting).
        precision : int [1], optional
            Precision for computation (0 for double, 1 for single). Default is None
            (uses global setting).
        """
        super().__init__(simul_params=simul_params,
                         source_dict=source_dict,
                         telescope_altitude_m=telescope_altitude_m,
                         enable_chromatic_effect=enable_chromatic_effect,
                         chromatic_reference_wavelengthInNm=chromatic_reference_wavelengthInNm,
                         target_device_idx=target_device_idx,
                         precision=precision)
        self.traced_maps = traced_maps
        self.common_layer_maps = list(common_layer_maps)
        self._check_maps()

        # Static terms of each source, added after the sum over the layers
        self._nominal_opd = {}
        self._nominal_amplitude = {}
        for name in self.source_dict:
            i = traced_maps.source_index(name)
            opd_nm = traced_maps.opd_nm[i]
            if apply_nominal_tilt:
                opd_nm = opd_nm + traced_maps.tilt_opd_nm(name)
            self._nominal_opd[name] = self.to_xp(opd_nm, dtype=self.dtype)
            self._nominal_amplitude[name] = self.to_xp(np.sqrt(traced_maps.intensity[i]), dtype=self.dtype)

    # ---------------------------------------------------------------- checks

    def _check_maps(self):
        """The maps must have been computed for this pupil and for these sources"""
        maps = self.traced_maps
        if maps.pixel_pupil != self.pixel_pupil or not np.isclose(maps.pixel_pitch, self.pixel_pitch):
            raise ValueError(f'The traced maps have {maps.pixel_pupil} pixels of {maps.pixel_pitch} m,'
                             f' the simulation {self.pixel_pupil} pixels of {self.pixel_pitch} m')

        for name in self.common_layer_maps:
            if name is not None:
                maps.surface_index(name)        # raises an error if it does not exist

        for name, source in self.source_dict.items():
            i = maps.source_index(name)
            r, phi = maps.source_polar_coordinates[i]
            separation = np.hypot(r * np.cos(np.radians(phi)) - source.r_arcsec * np.cos(source.phi),
                                  r * np.sin(np.radians(phi)) - source.r_arcsec * np.sin(source.phi))
            if separation > self._direction_tolerance_arcsec:
                raise ValueError(f'Source {name} is at {cpuArray(source.polar_coordinates)} [arcsec, deg],'
                                 f' but the maps were traced for {maps.source_polar_coordinates[i]}')
            distance = source.height * self.airmass
            if not np.isclose(distance, maps.source_heights[i], rtol=0, atol=self._height_tolerance_m):
                raise ValueError(f'Source {name} is at {distance} m (height x airmass),'
                                 f' but the maps were traced for {maps.source_heights[i]} m')

    def _check_layers(self):
        """The geometry comes from the maps: the layers cannot have their own"""
        if len(self.common_layer_maps) != len(self.common_layer_list):
            raise ValueError(f'common_layer_maps has {len(self.common_layer_maps)} elements, but'
                             f' common_layer_list has {len(self.common_layer_list)} layers')

        for layer, surface_name in zip(self.common_layer_list, self.common_layer_maps):
            if surface_name is None:
                continue
            height = self.traced_maps.surface_heights[self.traced_maps.surface_index(surface_name)]
            if abs(layer.height - height) > self._height_tolerance_m:
                raise ValueError(f'Surface {surface_name} is conjugated at {height} m in the traced maps,'
                                 f' but its layer is at {layer.height} m')

        for layer in self.common_layer_list + self.atmo_layer_list:
            if not np.isclose(layer.pixel_pitch, self.pixel_pitch):
                raise ValueError(f'The layer at {layer.height} m has pixels of {layer.pixel_pitch} m,'
                                 f' the pupil has pixels of {self.pixel_pitch} m')
            if self.shiftXY_cond[layer] or layer.rotInDeg != 0 or layer.magnification != 1:
                raise ValueError(f'The layer at {layer.height} m has its own shift, rotation or'
                                 f' magnification: with traced maps the geometry comes from the maps only')

    # ---------------------------------------------------------------- geometry

    def _ray_position(self, source_name, layer, surface_name):
        """
        Sky-side position (x, y) [m] where the rays of a source cross a layer: from the maps,
        or on a straight line above the entrance pupil if *surface_name* is None
        """
        if surface_name is not None:
            return self.traced_maps.surface_position(source_name, surface_name)

        source = self.source_dict[source_name]
        height = self.layer_height[layer]
        source_height = self.source_height[source]
        if height >= source_height:
            raise ValueError(f'The layer at {height} m is not below the source {source_name}')

        cone = 1.0 if np.isinf(source_height) else (source_height - height) / source_height
        x_pupil, y_pupil = self.traced_maps.pupil_position(source_name)
        x = source.r * height * np.cos(source.phi) + cone * x_pupil
        y = source.r * height * np.sin(source.phi) + cone * y_pupil
        # The dispersion is along the elevation axis, i.e. y (as in AtmoPropagation)
        y = y + self.chromatic_shifts_m[source].get(layer, 0.0)
        return x, y

    def _to_layer_pixels(self, source_name, layer, x, y):
        """Convert sky-side positions [m] to pixel coordinates (column, row) of a layer"""
        n_rows, n_cols = layer.size
        col = (n_cols - 1) / 2 + x / self.pixel_pitch
        row = (n_rows - 1) / 2 + y / self.pixel_pitch

        # Rays with light must fall on the layer. Half a pixel is the edge of the
        # last pixel: there the interpolation returns its value.
        lit = self.traced_maps.intensity[self.traced_maps.source_index(source_name)] > 0
        outside = (col < -0.5) | (col > n_cols - 0.5) | (row < -0.5) | (row > n_rows - 0.5)
        if (outside & lit).any():
            raise ValueError(f'Source {source_name}: {(outside & lit).sum()} rays fall outside the layer'
                             f' at {layer.height} m, of {n_rows} x {n_cols} pixels. Columns from'
                             f' {col[lit].min():.1f} to {col[lit].max():.1f}, rows from'
                             f' {row[lit].min():.1f} to {row[lit].max():.1f}.')
        return col, row

    def setup_interpolators(self):
        """Interpolators from the traced positions, in place of those of AtmoPropagation"""
        self._check_layers()

        self.interpolators = {}
        self.interpolators_fresnel = {}
        self.chromatic_shifts_m = {}
        self._footprints = {}
        self._edge_pixels = {}
        self._weight_terms = {}

        layers = self.common_layer_list + self.atmo_layer_list
        surface_names = self.common_layer_maps + [None] * len(self.atmo_layer_list)

        for source_name, source in self.source_dict.items():
            self.interpolators[source] = {}
            self.chromatic_shifts_m[source] = {}
            self._footprints[source] = {}
            self._weight_terms[source_name] = []
            self.compute_chromatic_shifts(source, self.atmo_layer_list)

            for layer, surface_name in zip(layers, surface_names):
                x, y = self._ray_position(source_name, layer, surface_name)
                col, row = self._to_layer_pixels(source_name, layer, x, y)
                self.interpolators[source][layer] = self._interpolator(layer, col, row)
                if self._fused_propagation():  # pragma: gpu
                    self._footprints[source][layer] = footprint(self.interpolators[source][layer],
                                                                layer, self.pixel_pupil)

                if surface_name is not None and self.traced_maps.weight is not None:
                    weight = self.traced_maps.weight[self.traced_maps.source_index(source_name),
                                                     self.traced_maps.surface_index(surface_name)]
                    if (weight != 1).any():
                        # A separate interpolator: on GPU the others release their coordinates
                        self._weight_terms[source_name].append(
                            (layer, self._interpolator(layer, col, row),
                             self.to_xp(weight - 1, dtype=self.dtype)))

        self._warn_if_vignetted()

    def _warn_if_vignetted(self):
        """
        Warn if a DM (a layer with a map, not on the entrance pupil) stops rays that the
        pupil stop lets through. It happens if its mask has no margin around the ideal footprint.
        """
        for source_name in self.source_dict:
            lit = self.traced_maps.intensity[self.traced_maps.source_index(source_name)] > 0
            seen = {}           # rays that fall on the mask of each layer with a map
            for i, (layer, surface_name) in enumerate(zip(self.common_layer_list, self.common_layer_maps)):
                if surface_name is None:
                    continue
                col, row = self._to_layer_pixels(source_name, layer,
                                                 *self.traced_maps.surface_position(source_name, surface_name))
                n_rows, n_cols = layer.size
                # nearest pixel; the rays outside the layer are not lit, they are already excluded
                col = np.clip(np.rint(col).astype(int), 0, n_cols - 1)
                row = np.clip(np.rint(row).astype(int), 0, n_rows - 1)
                seen[i] = cpuArray(layer.A)[row, col] != 0

            on_pupil = [i for i in seen if self.common_layer_maps[i] == self.traced_maps.surface_names[0]]
            for i in on_pupil:
                lit = lit & seen[i]
            for i in seen:
                n_lost = (lit & ~seen[i]).sum()
                if n_lost > 0:
                    self.logger.warning(f'Source {source_name}: {n_lost} rays of {lit.sum()} fall outside the'
                                        f' mask of the layer {self.common_layer_maps[i]}. If this vignetting is'
                                        f' not real, use a mask larger than the footprint.')

    def _interpolator(self, layer, col, row):
        return Interp2D(layer.size, col.shape, xx=self.to_xp(col, dtype=self.dtype),
                        yy=self.to_xp(row, dtype=self.dtype), xp=self.xp, dtype=self.dtype)

    # ---------------------------------------------------------------- every step

    def _extend_phase(self, layer):
        """
        Copy the phase of the nearest valid pixel to the pixels just outside the mask of a
        common layer: with traced maps the rays never fall on the pixel centres, so close to
        the edge the interpolation also reads those pixels
        """
        if layer not in self.common_layer_list:
            return
        mask = layer.A != 0
        # The search is slow, but it is done again only if the mask changes
        if layer not in self._edge_pixels or not self.xp.array_equal(mask, self._edge_pixels[layer][0]):
            self._edge_pixels[layer] = (mask, *self._find_edge_pixels(cpuArray(mask)))
        _, edge, nearest = self._edge_pixels[layer]
        layer.phaseInNm[edge] = layer.phaseInNm[nearest]

    def _find_edge_pixels(self, mask):
        """(rows, columns) of the pixels just outside a mask, and of the nearest pixel inside for each"""
        if not mask.any():
            mask = np.ones_like(mask)       # no light at all: nothing to extend
        distance, (rows, cols) = distance_transform_edt(~mask, return_indices=True)
        # The bilinear interpolation reads up to one pixel away, along the diagonal too
        edge = np.nonzero((distance > 0) & (distance < 1.5))
        nearest = rows[edge], cols[edge]
        return tuple(self.to_xp(i) for i in edge), tuple(self.to_xp(i) for i in nearest)

    def can_accelerate(self):
        # trigger_code() below only adds operations on the device to that of the base class
        return super().can_accelerate()

    def trigger_code(self):
        # Sum of the phases and product of the amplitudes of the layers
        super().trigger_code()

        for source_name in self.source_dict:
            ef = self.outputs['out_' + source_name + '_ef']

            # The base class (and its GPU kernel) sums the layers with weight 1. The incidence
            # factor is added here: (weight - 1) * phase, with one more interpolation
            for layer, interpolator, weight_minus_1 in self._weight_terms[source_name]:
                interpolator.interpolate(layer.phaseInNm, out=self.ef_temp.phaseInNm)
                self.ef_temp.phaseInNm *= weight_minus_1
                ef.phaseInNm += self.ef_temp.phaseInNm

            ef.phaseInNm += self._nominal_opd[source_name]
            ef.A *= self._nominal_amplitude[source_name]
