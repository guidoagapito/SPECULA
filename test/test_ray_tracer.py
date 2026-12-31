'''
Sequential ray tracer (specula/lib/ray_tracing/tracer.py) against results known
in advance: conics and conjugate foci, third-order aberrations, affine geometry
of an ideal relay, first-order rule for surface errors, coordinate breaks,
aspheres, freeforms and the Zemax listing of the Keck telescope and AO relay.

Lengths in metres, angles in radians. Sky at +z: starlight travels toward -z.
The tracer is numpy only (CPU, double precision): no cpu_and_gpu here.
'''
import ast
import unittest
import warnings
from math import factorial

import numpy as np
from scipy.interpolate import griddata
from scipy.special import eval_jacobi

from specula.lib.ray_tracing import tracer as rt

ARCSEC = np.pi / (180 * 3600)
ARCMIN = np.pi / (180 * 60)
MM = 1e-3


def disc_grid(diameter, n_points, inner_diameter=0.0):
    '''Points of a regular grid inside a disc (or annulus)'''
    xx, yy, _ = rt.square_grid(diameter, n_points)
    r = np.hypot(xx, yy)
    keep = (r <= diameter / 2) & (r >= inner_diameter / 2)
    return xx[keep], yy[keep]


def star_rays(x, y, theta_x=0.0, theta_y=0.0, **kwargs):
    return rt.ngs_rays(x, y, rt.ngs_direction(theta_x, theta_y), **kwargs)


def star_opd(surfaces, x, y, image_point, theta_x=0.0, back=5.0, z_ref=0.0,
             chief_xy=(0.0, 0.0)):
    '''OPD of a star through `surfaces`, on the sphere centred on image_point'''
    out, hits = rt.trace(star_rays(x, y, theta_x, z_ref=z_ref, back=back), surfaces)
    chief, _ = rt.trace(star_rays(np.array([chief_xy[0]]), np.array([chief_xy[1]]),
                                  theta_x, z_ref=z_ref, back=back), surfaces)
    return rt.opd_reference_sphere(out, chief, image_point), out, hits


def point_source_opd(surfaces, x, y, source, image_point):
    out, _ = rt.trace(rt.point_source_rays(x, y, source), surfaces)
    chief, _ = rt.trace(rt.point_source_rays(np.zeros(1), np.zeros(1), source), surfaces)
    return rt.opd_reference_sphere(out, chief, image_point)


def fit(columns, values):
    '''Least-squares coefficients of `values` on the list of basis columns'''
    return np.linalg.lstsq(np.stack(columns, axis=1), values, rcond=None)[0]


class TestConics(unittest.TestCase):

    def test_paraboloid_on_axis_is_stigmatic(self):
        '''Star on the axis of a paraboloid: OPD = 0 and all rays through the focus'''
        f = 14.4
        m1 = rt.Surface('M1', 'mirror', curv=1 / (2 * f), conic=-1.0)
        x, y = disc_grid(8.0, 64)
        focus = np.array([0.0, 0.0, f])
        opd, out, hits = star_opd([m1], x, y, focus)
        self.assertTrue(hits[0].valid.all())
        # rounding only (measured RMS 8e-16 m, miss 5e-15 m)
        self.assertLess(np.std(opd), 1e-14)
        q = focus - out.P
        miss = np.linalg.norm(q - np.sum(q * out.D, axis=1)[:, None] * out.D, axis=1)
        self.assertLess(miss.max(), 5e-14)

    def test_paraboloid_off_axis_coma_is_seidel(self):
        '''Coma of a paraboloid: W131 = -theta a^3 / (4 f^2), OPD > 0 = longer path.

        The third-order value is exact only for a slow mirror: the relative
        error is fifth-order coma, ~(D/f)^2, and independent of theta.
        '''
        diameter = 8.0
        a = diameter / 2
        x, y = disc_grid(diameter, 64)
        xn, yn = x / a, y / a
        rho2 = xn**2 + yn**2
        basis = [np.ones_like(xn), xn, yn, xn**2, yn**2, xn * yn,
                 xn * rho2, yn * rho2, rho2**2]
        errors = {}
        for theta in (0.5 * ARCMIN, 8 * ARCMIN):
            for f_number in (1, 2, 4, 8):
                f = f_number * diameter
                m1 = rt.Surface('M1', 'mirror', curv=1 / (2 * f), conic=-1.0)
                image = np.array([-f * np.tan(theta), 0.0, f])
                opd, _, _ = star_opd([m1], x, y, image, theta_x=theta)
                w131 = -theta * a**3 / (4 * f**2)
                errors.setdefault(theta, []).append(fit(basis, opd)[6] / w131 - 1)
        small, large = (np.abs(errors[t]) for t in sorted(errors))
        # measured 7%, 1.9%, 0.47%, 0.12% at F/1, 2, 4, 8
        for error, limit in zip(small, (0.08, 0.022, 0.0055, 0.0014)):
            self.assertLess(error, limit)
        # (D/f)^2: factor 4 per F-number doubling (F/1 has higher orders too)
        ratios = small[:-1] / small[1:]
        self.assertTrue(np.all((ratios > 3.4) & (ratios < 4.3)), ratios)
        np.testing.assert_allclose(large, small, rtol=0.02)

    def test_sphere_spherical_aberration_is_seidel(self):
        '''Sphere, star on axis, paraxial focus: OPD = -r^4 / (4 R^3) + O(r^6)'''
        diameter = 8.0
        a = diameter / 2
        x, y = disc_grid(diameter, 64)
        rho = np.hypot(x, y) / a
        errors = []
        for f_number in (1, 2, 4, 8):
            radius = 2 * f_number * diameter
            sphere = rt.Surface('M1', 'mirror', curv=1 / radius)
            opd, _, _ = star_opd([sphere], x, y, np.array([0.0, 0.0, radius / 2]))
            c4 = fit([np.ones_like(rho), rho**2, rho**4], opd)[2]
            errors.append(abs(c4 / (-a**4 / (4 * radius**3)) - 1))
        errors = np.array(errors)
        # next order is (D/R)^2: factor 4 per step, ~2e-3 left at F/8
        ratios = errors[:-1] / errors[1:]
        self.assertTrue(np.all((ratios > 3.4) & (ratios < 4.6)), ratios)
        self.assertLess(errors[-1], 3e-3)

    def test_sphere_source_at_centre_of_curvature(self):
        x, y = disc_grid(8.0, 64)
        radius = 28.8
        sphere = rt.Surface('M1', 'mirror', curv=1 / radius)
        centre = np.array([0.0, 0.0, radius])
        opd = point_source_opd([sphere], x, y, centre, centre)
        self.assertLess(np.std(opd), 1e-14)     # rounding (measured ~1e-15 m)

    def test_lgs_on_matching_ellipsoid(self):
        '''LGS at 90 km and ellipsoid with foci on the LGS and on its image: OPD = 0.

        Also tests the start OPL of a point source: subtracting two ~1e5 m
        lengths would leave ~1e-10 m of rounding.
        '''
        x, y = disc_grid(8.0, 64)
        radius, s_obj = 28.8, 90e3
        s_img = 1 / (2 / radius - 1 / s_obj)
        conic = -((s_obj - s_img) / (s_obj + s_img))**2
        ellipsoid = rt.Surface('M1', 'mirror', curv=1 / radius, conic=conic)
        opd = point_source_opd([ellipsoid], x, y, np.array([0.0, 0.0, s_obj]),
                               np.array([0.0, 0.0, s_img]))
        self.assertLess(np.std(opd), 1e-14)     # measured ~1e-15 m

    def test_root_from_centre_of_curvature(self):
        '''Rays from the centre of a sphere (b = 0): t = +R, never the other cap'''
        x, y = disc_grid(8.0, 16)
        radius = 28.8
        start = np.tile([0.0, 0.0, radius], (len(x), 1))
        direction = np.stack([x, y, np.full_like(x, -radius)], axis=1)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        t, hit = rt.intersect_conic(start, direction, 1 / radius, 0.0)
        self.assertTrue(hit.all())
        np.testing.assert_allclose(t, radius, rtol=0, atol=1e-12)

    def test_root_from_paraboloid_focus_beyond_90_deg(self):
        '''From the focus, the parabola is at distance 2f / (1 + cos(phi)),
        phi measured from the vertex direction: the root must be the forward
        one also past 90 deg.'''
        f = 14.4
        phi = np.deg2rad([0.0, 89.0, 91.0, 120.0])
        direction = np.stack([np.sin(phi), np.zeros_like(phi), -np.cos(phi)], axis=1)
        start = np.tile([0.0, 0.0, f], (len(phi), 1))
        t, hit = rt.intersect_conic(start, direction, 1 / (2 * f), -1.0)
        self.assertTrue(hit.all())
        np.testing.assert_allclose(t, 2 * f / (1 + np.cos(phi)), rtol=1e-12)

    def test_first_of_two_valid_roots(self):
        '''A ray along x at z = 1 crosses the paraboloid z = r^2 / 4 at x = -2 and +2.
        Mirrors take the first one ahead, dummy surfaces the nearest one.'''
        start = np.array([[-10.0, 0, 1], [10.0, 0, 1], [-1.0, 0, 1]])
        direction = np.array([[1.0, 0, 0], [-1.0, 0, 0], [1.0, 0, 0]])
        for forward_only, expected in ((True, [8.0, 8.0, 3.0]), (False, [8.0, 8.0, -1.0])):
            with self.subTest(forward_only=forward_only):
                t, hit = rt.intersect_conic(start, direction, 0.5, -1.0, forward_only)
                self.assertTrue(hit.all())
                np.testing.assert_allclose(t, expected, rtol=0, atol=1e-13)

    def test_classical_cassegrain(self):
        '''Paraboloid + convex hyperboloid: OPD = 0 on axis. The root of M2
        nearest along the ray is on the wrong sheet.'''
        f1, z_m2, z_final = 14.4, 12.0, -2.0
        s_obj = f1 - z_m2                       # virtual object of M2
        s_img = z_m2 - z_final
        magnification = s_img / s_obj
        r_m2 = 2 * s_obj * s_img / (s_img - s_obj)
        k_m2 = -((magnification + 1) / (magnification - 1))**2
        surfaces = [
            rt.Surface('M1', 'mirror', curv=1 / (2 * f1), conic=-1.0),
            rt.Surface('M2', 'mirror', vertex=[0, 0, z_m2],
                       rot=rt.rotation_matrix(rx=np.pi), curv=-1 / r_m2, conic=k_m2)]
        x, y = disc_grid(8.0, 64)
        opd, _, hits = star_opd(surfaces, x, y, np.array([0.0, 0.0, z_final]), back=15.0)
        self.assertTrue(hits[1].valid.all())
        # M2 hits close to its vertex, not on the other sheet
        self.assertLess(np.abs(hits[1].P[:, 2] - z_m2).max(), 0.5)
        self.assertLess(np.std(opd), 1e-13)     # rounding


class TestIdealRelay(unittest.TestCase):
    '''L1, a rotated plane S conjugated to 10 km, L2 and the pupil image P.

    Ideal lenses image planes exactly, so the maps are the affine geometry used
    by SPECULA: X(h) = x0 + h tan(theta) for a star, x0 (1 - h/H) + xL h/H for
    an LGS at height H; on S (u, v) = Rot(-rot) m X with m = -F1 / (h - F1), on
    P (u, v) = -(F2/F1) x0. Intensity on S: 1 / (m cone)^2.
    '''
    F1, F2, H_CONJ, H_LGS = 20.0, 0.5, 10e3, 90e3
    ROT = np.deg2rad(10.0)

    def setUp(self):
        f1, f2 = self.F1, self.F2
        self.mag = -f1 / (self.H_CONJ - f1)
        after_focus = f1**2 / (self.H_CONJ - f1)
        self.surfaces = [
            rt.Surface('L1', 'ideal_lens', focal=f1),
            rt.Surface('S', 'dummy', vertex=[0, 0, -(f1 + after_focus)],
                       rot=rt.rotation_matrix(rz=self.ROT)),
            rt.Surface('L2', 'ideal_lens', vertex=[0, 0, -(f1 + f2)], focal=f2),
            rt.Surface('P', 'dummy', vertex=[0, 0, -(f1 + f2 + f2 * (f1 + f2) / f1)])]
        xx, yy, self.pitch = rt.square_grid(8.0, 32)
        self.shape = xx.shape
        self.x0, self.y0 = xx.ravel(), yy.ravel()

    def check(self, rays, x_alt, y_alt, cone):
        _, hits = rt.trace(rays, self.surfaces)
        s_hit, p_hit = hits[1], hits[3]
        c, s = np.cos(self.ROT), np.sin(self.ROT)
        gx, gy = self.mag * x_alt, self.mag * y_alt
        # rounding only (measured 2e-15 m)
        np.testing.assert_allclose(s_hit.p[:, 0], c * gx + s * gy, rtol=0, atol=2e-14)
        np.testing.assert_allclose(s_hit.p[:, 1], -s * gx + c * gy, rtol=0, atol=2e-14)
        ratio = -self.F2 / self.F1
        np.testing.assert_allclose(p_hit.p[:, 0], ratio * self.x0, rtol=0, atol=2e-14)
        np.testing.assert_allclose(p_hit.p[:, 1], ratio * self.y0, rtol=0, atol=2e-14)
        intensity = rt.relative_intensity(s_hit.p[:, 0].reshape(self.shape),
                                          s_hit.p[:, 1].reshape(self.shape), self.pitch)
        np.testing.assert_allclose(intensity * (self.mag * cone)**2, 1.0,
                                   rtol=0, atol=1e-10)

    def test_ngs_maps(self):
        theta_x, theta_y = 30 * ARCSEC, -20 * ARCSEC
        self.check(star_rays(self.x0, self.y0, theta_x, theta_y),
                   self.x0 + self.H_CONJ * np.tan(theta_x),
                   self.y0 + self.H_CONJ * np.tan(theta_y), cone=1.0)

    def test_lgs_maps_with_cone_effect(self):
        x_lgs = self.H_LGS * np.tan(45 * ARCSEC)
        y_lgs = self.H_LGS * np.tan(15 * ARCSEC)
        cone = 1 - self.H_CONJ / self.H_LGS
        h_ratio = self.H_CONJ / self.H_LGS
        self.check(rt.point_source_rays(self.x0, self.y0, [x_lgs, y_lgs, self.H_LGS]),
                   self.x0 * cone + x_lgs * h_ratio,
                   self.y0 * cone + y_lgs * h_ratio, cone=cone)

    def test_ideal_lens_collimated_input_has_no_opd(self):
        x, y = disc_grid(8.0, 32)
        theta = 1 * ARCMIN
        image = np.array([-self.F1 * np.tan(theta), 0.0, -self.F1])
        opd, _, _ = star_opd(self.surfaces[:1], x, y, image, theta_x=theta)
        self.assertLess(np.std(opd), 1e-13)     # rounding


class TestFirstOrderRule(unittest.TestCase):
    '''A surface displaced by delta along its normal, toward the light, changes
    the path by -2 delta cos(theta) (mirror) or -(n1 cos(theta1) - n2 cos(theta2))
    delta (refraction). Exact for a plane, otherwise the relative error is ~delta.
    '''
    DELTAS = (1e-6, 1e-5)
    RADIUS = 4.0

    def relative_errors(self, make_surface, rays, centre, predict):
        out, hits = rt.trace(rays, [make_surface(0.0)])
        radius = np.linalg.norm(out.P[0] - centre)
        ref0 = rt.to_reference_sphere(out, centre, radius)
        errors = []
        for delta in self.DELTAS:
            moved, _ = rt.trace(rays, [make_surface(delta)])
            ref1 = rt.to_reference_sphere(moved, centre, radius)
            # phase of the displaced ray at the point where the nominal one hits
            # the sphere, as a wavefront sensor sees it
            shift = np.sum(ref1.D * (ref0.P - ref1.P), axis=1)
            exact = ref1.opl + ref1.n * shift - ref0.opl
            predicted = predict(hits[0], delta)
            errors.append(np.max(np.abs(exact - predicted)) / np.max(np.abs(predicted)))
        return errors

    def assert_second_order(self, errors):
        self.assertLess(errors[1], 1e-6)                       # measured <= 3.5e-7
        # proportional to delta; rounding of errors[0] gives 9.5 ... 10.4
        self.assertAlmostEqual(errors[1] / errors[0], 10.0, delta=1.0)

    def test_plane_mirror_is_exact(self):
        fold = np.deg2rad(30.0)
        rot = rt.rotation_matrix(rx=fold)
        normal = rot[:, 2]
        rays = star_rays(*disc_grid(2.0, 32), back=2.0)
        d_in = np.array([0.0, 0.0, -1.0])
        d_out = d_in - 2 * np.dot(d_in, normal) * normal
        errors = self.relative_errors(
            lambda dl: rt.Surface('M', 'mirror', vertex=dl * normal, rot=rot),
            rays, 1e3 * d_out,
            lambda hit, dl: np.full(len(hit.opl), -2 * dl * np.cos(fold)))
        self.assertLess(max(errors), 5e-9)      # rounding of the path / delta (4e-10)

    def off_axis_sphere(self):
        theta = np.deg2rad(3.0)
        rays = star_rays(*disc_grid(2.0, 32), theta, back=2.0)
        image = np.array([-self.RADIUS / 2 * np.tan(theta), 0.0, self.RADIUS / 2])
        d_in = np.array([-np.sin(theta), 0.0, -np.cos(theta)])
        centre = np.array([0.0, 0.0, self.RADIUS])

        def cos_incidence(hit):
            return np.abs((hit.P - centre) @ d_in) / self.RADIUS

        return rays, image, cos_incidence

    def test_sphere_displaced_along_normal(self):
        rays, image, cos_inc = self.off_axis_sphere()
        self.assert_second_order(self.relative_errors(
            # concentric sphere
            lambda dl: rt.Surface('M', 'mirror', vertex=[0, 0, dl],
                                  curv=1 / (self.RADIUS - dl)),
            rays, image, lambda hit, dl: -2 * dl * cos_inc(hit)))

    def test_sphere_displaced_along_z(self):
        '''Normal component of the displacement: delta_z cos(local slope angle)'''
        rays, image, cos_inc = self.off_axis_sphere()

        def predict(hit, dl):
            cos_slope = np.sqrt(1 - (hit.P[:, 0]**2 + hit.P[:, 1]**2) / self.RADIUS**2)
            return -2 * dl * cos_slope * cos_inc(hit)

        self.assert_second_order(self.relative_errors(
            lambda dl: rt.Surface('M', 'mirror', vertex=[0, 0, dl], curv=1 / self.RADIUS),
            rays, image, predict))

    def test_refracting_sphere(self):
        n_glass = 1.5
        x, y = disc_grid(2.0, 32)
        # ray parallel to the axis at radius r on a sphere: sin(i) = r / R
        sin_i = np.hypot(x, y) / self.RADIUS
        cos1 = np.sqrt(1 - sin_i**2)
        cos2 = np.sqrt(1 - (sin_i / n_glass)**2)
        focus = np.array([0.0, 0.0, -n_glass * self.RADIUS / (n_glass - 1)])
        self.assert_second_order(self.relative_errors(
            lambda dl: rt.Surface('L', 'refract', vertex=[0, 0, dl],
                                  curv=-1 / (self.RADIUS + dl), n_after=n_glass),
            star_rays(x, y, back=2.0), focus,
            lambda hit, dl: -(cos1 - n_glass * cos2) * dl))


class TestPupilInversion(unittest.TestCase):
    '''F/2 paraboloid, DM plane conjugated to 10 km, fast parabolic collimator
    and sensor pupil: the M1 -> sensor map is not affine.'''
    D_M1, F_M1, F_COL = 8.0, 16.0, 0.5
    THETA = (1.0 * ARCMIN, 0.5 * ARCMIN)

    def setUp(self):
        self.d_dm = self.F_M1**2 / (10e3 - self.F_M1)
        dist = self.F_M1 + self.F_COL
        s_img = self.F_COL * dist / (dist - self.F_COL)     # image of M1
        self.pupil_size = self.D_M1 * s_img / dist
        self.surfaces = [
            rt.Surface('M1', 'mirror', curv=1 / (2 * self.F_M1), conic=-1.0),
            rt.Surface('DM', 'dummy', vertex=[0, 0, self.F_M1 + self.d_dm]),
            rt.Surface('COL', 'mirror', vertex=[0, 0, dist],
                       rot=rt.rotation_matrix(rx=np.pi),
                       curv=1 / (2 * self.F_COL), conic=-1.0),
            rt.Surface('PUP', 'dummy', vertex=[0, 0, dist - s_img])]

    def to_sensor(self, x, y):
        _, hits = rt.trace(star_rays(x, y, *self.THETA, back=1.0), self.surfaces)
        return hits[3].p[:, 0], hits[3].p[:, 1]

    def test_newton_inversion_and_intensity(self):
        xx, yy, pitch = rt.square_grid(self.D_M1, 64)
        uu, vv, pix = rt.square_grid(self.pupil_size, 64)
        x, y, errors = rt.invert_map(self.to_sensor, xx.ravel(), yy.ravel(),
                                     uu.ravel(), vv.ravel(), degree=2, n_newton=2)
        valid = np.hypot(x, y) <= self.D_M1 / 2
        max_error = [e[valid].max() / pix for e in errors]
        # in sensor pixels; measured 4e-5, 2e-13, 3e-14
        self.assertGreater(max_error[0], 1e-5)     # the coarse fit alone is not exact
        self.assertLess(max_error[1], 1e-11)       # one Newton step
        self.assertLess(max_error[2], 1e-12)       # rounding floor
        u, v = self.to_sensor(x[valid], y[valid])
        np.testing.assert_allclose(u, uu.ravel()[valid], rtol=0, atol=1e-9 * pix)
        np.testing.assert_allclose(v, vv.ravel()[valid], rtol=0, atol=1e-9 * pix)

        # intensity from the inverse map (M1 area per sensor area) and from the
        # direct map, interpolated at the same sensor points
        x_map, y_map = x.reshape(uu.shape), y.reshape(uu.shape)
        inverse = 1 / rt.relative_intensity(x_map, y_map, pix)
        u_fw, v_fw = self.to_sensor(xx.ravel(), yy.ravel())
        direct = rt.relative_intensity(u_fw.reshape(xx.shape), v_fw.reshape(xx.shape), pitch)
        direct = griddata((u_fw, v_fw), direct.ravel(), (uu.ravel(), vv.ravel()),
                          method='cubic')
        inner = np.hypot(x, y) <= 0.9 * self.D_M1 / 2    # np.gradient is 1st order on edges
        # finite differences and interpolation on 64 points (measured 4e-8)
        np.testing.assert_allclose(direct[inner], inverse.ravel()[inner], rtol=1e-6)

    def test_dm_map_on_axis_is_exact(self):
        '''All rays of the paraboloid cross at the focus: u = -d x / (f - r^2/4f)'''
        x, y = disc_grid(self.D_M1, 32)
        _, hits = rt.trace(star_rays(x, y, back=1.0), self.surfaces[:2])
        scale = -self.d_dm / (self.F_M1 - (x**2 + y**2) / (4 * self.F_M1))
        np.testing.assert_allclose(hits[1].p[:, 0], scale * x, rtol=0, atol=1e-14)
        np.testing.assert_allclose(hits[1].p[:, 1], scale * y, rtol=0, atol=1e-14)

    def test_relative_intensity_of_an_affine_map(self):
        '''u = J x: intensity = 1 / |det J|, also for a mirrored (det < 0) map'''
        xx, yy, pitch = rt.square_grid(2.0, 8)
        u = -0.5 * xx + 0.2 * yy
        v = 0.1 * xx + 0.3 * yy
        np.testing.assert_allclose(rt.relative_intensity(u, v, pitch),
                                   1 / abs(-0.5 * 0.3 - 0.2 * 0.1), rtol=1e-12)


class TestCoordinateBreaks(unittest.TestCase):

    def axes_after(self, **kwargs):
        return rt.CoordBreak(**kwargs).apply(np.zeros(3), np.eye(3))[1]

    def test_tilt_signs_are_right_handed(self):
        right = np.pi / 2
        ex, ey, ez = np.eye(3)
        # tilt about x turns y toward z, about y turns z toward x, about z x toward y
        cases = [('tilt_x', ey, ez), ('tilt_y', ez, ex), ('tilt_z', ex, ey)]
        for name, start, end in cases:
            with self.subTest(name):
                np.testing.assert_allclose(self.axes_after(**{name: right}) @ start,
                                           end, rtol=0, atol=1e-15)

    def test_order_of_the_tilts(self):
        '''order 0: about x, then new y, then new z; order 1: z, y, x.
        Expected local axes worked out by hand with 90 deg tilts.'''
        right = np.pi / 2
        ex, ey, ez = np.eye(3)
        cases = [
            (dict(tilt_x=right, tilt_y=right), 0, ez, ex),
            (dict(tilt_x=right, tilt_y=right), 1, ez, -ey),
            (dict(tilt_x=right, tilt_z=right), 0, ex, ez),
            (dict(tilt_x=right, tilt_z=right), 1, ex, ey),
            (dict(tilt_y=right, tilt_z=right), 0, ex, ey),
            (dict(tilt_y=right, tilt_z=right), 1, ex, -ez)]
        for tilts, order, local_axis, expected in cases:
            with self.subTest(tilts=list(tilts), order=order):
                rot = self.axes_after(order=order, **tilts)
                np.testing.assert_allclose(rot @ local_axis, expected, rtol=0, atol=1e-15)

    def test_decenter_before_or_after_the_tilt(self):
        right = np.pi / 2
        for order, expected in ((0, [1.0, 0.0, 0.0]), (1, [0.0, 1.0, 0.0])):
            with self.subTest(order=order):
                cb = rt.CoordBreak(decenter_x=1.0, tilt_z=right, order=order)
                origin, _ = cb.apply(np.zeros(3), np.eye(3))
                np.testing.assert_allclose(origin, expected, rtol=0, atol=1e-15)

    def test_rotation_matrix_about_global_axes(self):
        '''Global x, then global y: z -> -y by the first, unchanged by the second'''
        rot = rt.rotation_matrix(rx=np.pi / 2, ry=np.pi / 2)
        np.testing.assert_allclose(rot @ [0, 0, 1], [0, -1, 0], rtol=0, atol=1e-15)

    def test_break_followed_by_its_inverse(self):
        origin = np.array([0.3, -1.2, 2.0])
        rot = rt.rotation_matrix(0.4, -0.7, 1.1)
        for order in (0, 1):
            with self.subTest(order=order):
                cb = rt.CoordBreak(0.5, -0.3, 0.9, -0.4, 1.3, order=order)
                o2, r2 = cb.inverse().apply(*cb.apply(origin, rot))
                np.testing.assert_allclose(o2, origin, rtol=0, atol=1e-14)
                np.testing.assert_allclose(r2, rot, rtol=0, atol=1e-14)

    def test_fold_mirror_changes_nothing(self):
        '''45 deg fold inside a relay: same local maps and OPL differences'''
        f1, f2, after_focus, fold_at = 20.0, 0.5, 0.04, 12.0
        s_pup = f2 * (f1 + f2) / f1
        lens1 = rt.Surface('L1', 'ideal_lens', focal=f1)
        lens2 = rt.Surface('L2', 'ideal_lens', focal=f2)
        plane, pupil = rt.Surface('S', 'dummy'), rt.Surface('P', 'dummy')
        along_light = rt.rotation_matrix(rx=np.pi)      # local z toward -z global
        unfolded = rt.build_sequential(
            [(lens1, f1 + after_focus), (plane, f2 - after_focus), (lens2, s_pup),
             (pupil, 0.0)], rot=along_light)
        fold = rt.CoordBreak(tilt_x=np.pi / 4)
        folded = rt.build_sequential(
            [(lens1, fold_at), (fold, 0.0), (rt.Surface('FOLD', 'mirror'), 0.0),
             (fold, -(f1 + after_focus - fold_at)), (plane, -(f2 - after_focus)),
             (lens2, -s_pup), (pupil, 0.0)], rot=along_light)
        x, y = disc_grid(8.0, 32)
        rays = star_rays(x, y, 30 * ARCSEC, -20 * ARCSEC)
        _, hu = rt.trace(rays, unfolded)
        _, hf = rt.trace(rays, folded)
        self.assertTrue(hf[-1].valid.all())
        # incidence on the fold: slopes after L1 (in its frame, y = -y global)
        # against the normal at 45 deg in the y-z plane
        slope_x = -np.tan(30 * ARCSEC) - x / f1
        slope_y = np.tan(-20 * ARCSEC) + y / f1
        cos_inc = (1 - slope_y) / np.sqrt(2 * (1 + slope_x**2 + slope_y**2))
        np.testing.assert_allclose(hf[1].cos_inc, cos_inc, rtol=0, atol=1e-14)
        for i_u, i_f in ((1, 2), (3, 4)):              # S and P
            np.testing.assert_allclose(hf[i_f].p, hu[i_u].p, rtol=0, atol=1e-13)
        np.testing.assert_allclose(hf[4].opl - hf[4].opl[0], hu[3].opl - hu[3].opl[0],
                                   rtol=0, atol=1e-13)

    def test_tilted_plate_shift(self):
        '''Plane-parallel plate: shift T sin(i) (1 - cos(i) / sqrt(n^2 - sin^2 i)),
        toward the side of the refracted ray, and the wavefront stays plane.'''
        thickness, n_glass, angle = 0.05, 1.5, np.deg2rad(20.0)
        sin_i = np.sin(angle)
        shift = thickness * sin_i * (1 - np.cos(angle) / np.sqrt(n_glass**2 - sin_i**2))
        xs, ys = disc_grid(0.1, 16)
        beam = star_rays(xs, ys, z_ref=2.0)
        # with the frame along the light (Rx(pi)), a positive tilt about x
        # shifts the beam toward +y, about y toward +x
        for tilt, expected in ((dict(tilt_x=angle), (0.0, shift)),
                               (dict(tilt_y=angle), (shift, 0.0))):
            with self.subTest(tilt=list(tilt)):
                cb = rt.CoordBreak(**tilt)
                plate = rt.build_sequential(
                    [(cb, 0.0), (rt.Surface('front', 'refract', n_after=n_glass), thickness),
                     (rt.Surface('back', 'refract'), 0.0), (cb.inverse(), 1.0),
                     (rt.Surface('out', 'dummy'), 0.0)],
                    origin=[0, 0, 1.0], rot=rt.rotation_matrix(rx=np.pi))
                out, hits = rt.trace(beam, plate)
                np.testing.assert_allclose(hits[2].P[:, 0] - xs, expected[0],
                                           rtol=0, atol=1e-14)
                np.testing.assert_allclose(hits[2].P[:, 1] - ys, expected[1],
                                           rtol=0, atol=1e-14)
                np.testing.assert_allclose(out.D, beam.D, rtol=0, atol=1e-14)
                self.assertLess(np.ptp(hits[2].opl), 1e-13)

    def test_off_axis_paraboloid_by_decentred_parent(self):
        f, offset = 10.0, 3.0
        decenter = rt.CoordBreak(decenter_y=-offset)
        oap = rt.build_sequential(
            [(decenter, 0.0), (rt.Surface('OAP', 'mirror', curv=1 / (2 * f), conic=-1.0), 0.0),
             (decenter.inverse(), 0.0)])
        x, y = disc_grid(1.0, 32)
        focus = np.array([0.0, -offset, f])            # parent focus
        opd, out, hits = star_opd(oap, x, y, focus, back=2.0)
        np.testing.assert_allclose(hits[0].p[:, 1], y + offset, rtol=0, atol=1e-13)
        self.assertLess(np.std(opd), 1e-13)            # rounding
        chief, _ = rt.trace(star_rays(np.zeros(1), np.zeros(1), back=2.0), oap)
        # reflection on a parabola at height h turns the ray by 2 atan(h / 2f)
        self.assertAlmostEqual(np.arccos(chief.D[0, 2]), 2 * np.arctan(offset / (2 * f)),
                               delta=1e-12)


class TestAspheres(unittest.TestCase):

    def test_truncated_paraboloid_follows_first_order_rule(self):
        '''Paraboloid as sphere + even asphere cut at r^(2N): the sag error ds
        gives OPD = ds (d_in,z - d_out,z), up to second order in ds.'''
        diameter, f = 8.0, 8.0
        radius = 2 * f
        x, y = disc_grid(diameter, 64)
        r2 = x**2 + y**2
        slope2 = r2 / radius**2
        d_out_z = (1 - slope2) / (1 + slope2)          # reflection on the paraboloid
        sphere_sag = radius * (1 - np.sqrt(1 - slope2))
        # series of the sphere sag: b_n r^(2n), b_1 = 1/(2R), b_(n+1)/b_n
        coefs = [1 / (2 * radius)]
        for n in range(1, 8):
            coefs.append(coefs[-1] * (2 * n - 1) / (2 * n + 2) / radius**2)
        # |traced - predicted| [m]: measured 1.4e-7, 1.1e-12, 2.5e-15
        for n_max, limit in ((2, 3e-7), (4, 3e-12), (8, 1e-14)):
            with self.subTest(n_max=n_max):
                asphere = (0.0,) + tuple(-b for b in coefs[1:n_max])
                surf = rt.Surface('M1', 'mirror', curv=1 / radius, asphere=asphere)
                opd, _, hits = star_opd([surf], x, y, np.array([0.0, 0.0, f]))
                self.assertTrue(hits[0].valid.all())
                series = sum(b * r2**(i + 2) for i, b in enumerate(coefs[1:n_max]))
                ds = sphere_sag - series - r2 / (2 * radius)
                predicted = ds * (-1.0 - d_out_z)
                self.assertGreater(np.abs(predicted).max(), 50 * limit)
                np.testing.assert_allclose(opd, predicted, rtol=0, atol=limit)

    def schmidt(self, diameter, with_plate, theta=0.0):
        '''Spherical mirror, r^4 plate and stop at the centre of curvature'''
        radius, n_glass = 4.0, 1.5
        surfaces = [rt.Surface('mirror', 'mirror', curv=1 / radius)]
        if with_plate:
            a2 = 1 / (4 * (n_glass - 1) * radius**3)
            surfaces = [
                rt.Surface('front', 'refract', vertex=[0, 0, radius], n_after=n_glass,
                           asphere=(0.0, a2)),
                rt.Surface('back', 'refract', vertex=[0, 0, radius - 0.01])] + surfaces
        x, y = disc_grid(diameter, 64)
        rays = star_rays(x, y, theta, z_ref=radius, back=0.6)
        out, hits = rt.trace(rays, surfaces)
        chief, _ = rt.trace(star_rays(np.zeros(1), np.zeros(1), theta, z_ref=radius,
                                      back=0.6), surfaces)
        # chief ray on the paraxial focal plane z = R/2
        image = chief.P[0] + (radius / 2 - chief.P[0, 2]) / chief.D[0, 2] * chief.D[0]
        self.assertTrue(np.all([h.valid for h in hits]))
        return x / (diameter / 2), y / (diameter / 2), rt.opd_reference_sphere(out, chief, image)

    def test_schmidt_cancels_spherical_aberration(self):
        left = []
        for diameter in (1.0, 0.5):                    # F/2, F/4
            c4 = {}
            for with_plate in (False, True):
                xn, yn, opd = self.schmidt(diameter, with_plate)
                rho2 = xn**2 + yn**2
                c4[with_plate] = fit([np.ones_like(rho2), rho2, rho2**2], opd)[2]
            left.append(abs(c4[True] / c4[False]))
        self.assertLess(left[0], 0.045)                # third order cancelled (0.037)
        # what is left is higher order, (D/R)^2
        self.assertAlmostEqual(left[0] / left[1], 4.0, delta=0.5)

    def test_schmidt_has_almost_no_coma(self):
        diameter, theta, f = 0.5, np.deg2rad(1.0), 2.0
        xn, yn, opd = self.schmidt(diameter, True, theta)
        rho2 = xn**2 + yn**2
        # field along x here (star_rays tilts in x)
        basis = [np.ones_like(xn), xn, yn, xn**2, yn**2, xn * yn,
                 xn * rho2, yn * rho2, rho2**2]
        paraboloid_coma = -theta * (diameter / 2)**3 / (4 * f**2)
        self.assertLess(abs(fit(basis, opd)[6] / paraboloid_coma), 2e-3)      # 8e-4


class TestFreeforms(unittest.TestCase):
    RHO0, F_PAR = 0.5, 2.0

    @staticmethod
    def evaluate(poly, u, v):
        return sum(c * u**i * v**k for (i, k), c in poly.items())

    def test_zernike_to_xy_matches_noll_table(self):
        '''Noll 1976, table 1: ordering, cos/sin parity and RMS normalization'''
        rho = np.linspace(0.05, 1.0, 40)
        phi = np.linspace(0.0, 2 * np.pi, 40) * 3.7
        u, v = rho * np.cos(phi), rho * np.sin(phi)
        r3, r8 = 3 * rho**3 - 2 * rho, np.sqrt(8)
        table = [
            np.ones_like(rho), 2 * rho * np.cos(phi), 2 * rho * np.sin(phi),
            np.sqrt(3) * (2 * rho**2 - 1), np.sqrt(6) * rho**2 * np.sin(2 * phi),
            np.sqrt(6) * rho**2 * np.cos(2 * phi), r8 * r3 * np.sin(phi),
            r8 * r3 * np.cos(phi), r8 * rho**3 * np.sin(3 * phi),
            r8 * rho**3 * np.cos(3 * phi), np.sqrt(5) * (6 * rho**4 - 6 * rho**2 + 1)]
        for j, expected in enumerate(table, start=1):
            with self.subTest(j=j):
                np.testing.assert_allclose(self.evaluate(rt.zernike_to_xy(j), u, v),
                                           expected, rtol=0, atol=1e-13)

    def test_zernike_orthonormal_up_to_radial_order_10(self):
        # exact quadrature on the disc: Gauss-Legendre in rho^2, uniform in phi
        nodes, weights = np.polynomial.legendre.leggauss(12)
        n_phi = 24
        rho, phi = np.meshgrid(np.sqrt((nodes + 1) / 2), np.arange(n_phi) * 2 * np.pi / n_phi)
        w = np.tile(weights / 2, (n_phi, 1)).ravel() / n_phi
        u, v = (rho * np.cos(phi)).ravel(), (rho * np.sin(phi)).ravel()
        n_modes = factorial(12) // factorial(10) // 2     # 66 modes up to n = 10
        modes = np.stack([self.evaluate(rt.zernike_to_xy(j), u, v)
                          for j in range(1, n_modes + 1)])
        gram = (modes * w) @ modes.T
        np.testing.assert_allclose(gram, np.eye(n_modes), rtol=0, atol=1e-11)

    def test_z2_is_a_tilted_plane(self):
        '''Z2 = 2 u: sag 2 A x / rho0, a plane tilted by atan(2 A / rho0)'''
        coef = 0.05
        x, y = disc_grid(2 * self.RHO0, 32)
        rays = star_rays(x, y, np.deg2rad(5.0), np.deg2rad(-3.0), back=1.0)
        freeform = rt.Surface('Z2', 'mirror', zernike={2: coef}, norm_radius=self.RHO0)
        tilted = rt.Surface('plane', 'mirror',
                            rot=rt.rotation_matrix(ry=-np.arctan(2 * coef / self.RHO0)))
        o1, h1 = rt.trace(rays, [freeform])
        o2, h2 = rt.trace(rays, [tilted])
        self.assertTrue(h1[0].valid.all())
        np.testing.assert_allclose(h1[0].P, h2[0].P, rtol=0, atol=1e-13)
        np.testing.assert_allclose(o1.D, o2.D, rtol=0, atol=1e-13)
        np.testing.assert_allclose(o1.opl, o2.opl, rtol=0, atol=1e-13)

    def test_z4_z2_is_a_decentred_paraboloid(self):
        curv = 1 / (2 * self.F_PAR)
        a4 = curv * self.RHO0**2 / (4 * np.sqrt(3))
        a2 = 0.02
        # sqrt(3) a4 (2 r^2/rho0^2 - 1) + 2 a2 x/rho0 = curv/2 ((x - x_v)^2 + y^2) + z_v
        x_v = -2 * a2 / self.RHO0 / curv
        z_v = -np.sqrt(3) * a4 - curv / 2 * x_v**2
        surf = rt.Surface('Z4+Z2', 'mirror', zernike={4: a4, 2: a2}, norm_radius=self.RHO0)
        x, y = disc_grid(2 * self.RHO0, 32)
        opd, _, hits = star_opd([surf], x, y, np.array([x_v, 0.0, z_v + self.F_PAR]),
                                back=1.0, chief_xy=(x_v, 0.0))
        self.assertTrue(hits[0].valid.all())
        self.assertLess(np.std(opd), 1e-13)             # rounding

    def test_off_axis_paraboloid_as_xy_polynomial(self):
        '''Plane + xy polynomial fitted to the parent in the tangent frame of the
        segment: OPD = sag error * (d_in,z - d_out,z), local frame.'''
        f, y0, a = self.F_PAR, 1.0, 0.25
        angle = np.arctan(y0 / (2 * f))
        c, s = np.cos(angle), np.sin(angle)
        p0 = np.array([0.0, y0, y0**2 / (4 * f)])
        rot = rt.rotation_matrix(rx=angle)

        def parent_sag(u, v):
            '''Distance along the local z from the tangent plane to the parent'''
            y_t, z_t = y0 + v * c, p0[2] + v * s
            b = 2 * s * y_t + 4 * f * c
            g = u**2 + y_t**2 - 4 * f * z_t
            return 2 * g / (b + np.sqrt(b**2 - 4 * s**2 * g))

        uf, vf = disc_grid(2.4 * a, 40)
        x, y = disc_grid(2 * a, 32)
        y = y + y0
        # nominal paraboloid: hit points and reflected rays towards the focus
        points = np.stack([x, y, (x**2 + y**2) / (4 * f)], axis=1)
        to_focus = np.array([0.0, 0.0, f]) - points
        d_out = to_focus / np.linalg.norm(to_focus, axis=1, keepdims=True)
        local = (points - p0) @ rot
        d_in_z = -c                                    # (0, 0, -1) . local z
        d_out_z = d_out @ rot[:, 2]
        d_chief_z = (np.array([0.0, -y0, f - p0[2]]) @ rot[:, 2]
                     / np.linalg.norm([0.0, -y0, f - p0[2]]))
        # |OPD - rule|: rounding (measured 2e-15 m). The fit residual gives
        # 9 nm of OPD at degree 4 and is down to rounding at degree 8.
        for degree in (4, 8):
            with self.subTest(degree=degree):
                terms = [(i, n - i) for n in range(degree + 1) for i in range(n + 1)]
                coef = fit([(uf / a)**i * (vf / a)**k for i, k in terms], parent_sag(uf, vf))
                surf = rt.Surface('OAP', 'mirror', vertex=p0, rot=rot,
                                  xy=dict(zip(terms, coef)), norm_radius=a)
                opd, _, hits = star_opd([surf], x, y, np.array([0.0, 0.0, f]),
                                        back=1.0, chief_xy=(0.0, y0))
                self.assertTrue(hits[0].valid.all())
                ds = surf.sag(local[:, 0], local[:, 1]) - local[:, 2]
                ds_chief = surf.sag(np.zeros(1), np.zeros(1))[0]
                predicted = ds * (d_in_z - d_out_z) - ds_chief * (d_in_z - d_chief_z)
                np.testing.assert_allclose(opd, predicted, rtol=0, atol=2e-14)
                if degree == 4:
                    self.assertGreater(np.abs(predicted).max(), 1e-9)


class TestKeck(unittest.TestCase):
    '''Keck telescope + AO relay (two off-axis parabolas, DM tilted by 10 deg):
    Keck AO Note 107 (1996), App. C and sect. 3.3. Zemax frame, light toward +z.
    '''
    D_M1 = 10.949
    # (y, z) of the vertices printed by Zemax [mm]
    ZEMAX_YZ = {'OAP1': (749.586093, 4107.479884), 'DM': (-859.771509, 2517.032270),
                'OAP2': (78.310861, 4216.183943), 'image': (-76.255799, 2449.222555)}

    def setUp(self):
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
        self.relay = rt.build_sequential([(el, t * MM) for el, t in listing])
        self.index = {s.name: i for i, s in enumerate(self.relay)}

    def trace_field(self, surfaces, x, y, theta=0.0):
        d = np.array([0.0, np.sin(theta), np.cos(theta)])
        return rt.trace(rt.ngs_rays(x, y, d, back=20.0), surfaces)

    def test_vertex_coordinates(self):
        for name, (y, z) in self.ZEMAX_YZ.items():
            with self.subTest(name):
                # printed digits of the input: 0.3 um
                np.testing.assert_allclose(self.relay[self.index[name]].vertex,
                                           [0.0, y * MM, z * MM], rtol=0, atol=0.3e-6)

    def test_footprint_on_dm(self):
        phi = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        _, hits = self.trace_field(self.relay, self.D_M1 / 2 * np.cos(phi),
                                   self.D_M1 / 2 * np.sin(phi))
        width_x, width_y = np.ptp(hits[self.index['DM']].p[:, :2], axis=0)
        # note value, printed with 0.01 mm
        self.assertAlmostEqual(width_x, 136.25 * MM, delta=0.02 * MM)
        self.assertAlmostEqual(width_y / width_x, 1 / np.cos(np.deg2rad(10)), delta=2e-5)

    def test_relay_magnification_is_minus_one(self):
        telescope = self.relay[:2] + [rt.Surface('image', 'dummy',
                                                 vertex=[0, 0, 2500.019428 * MM])]
        # distortion of the relay grows with field: measured 0.02% at 7"
        heights = []
        for surfaces in (telescope, self.relay):
            out, _ = self.trace_field(surfaces, np.zeros(1), np.zeros(1), 7 * ARCSEC)
            heights.append((out.P[0] - surfaces[-1].vertex) @ surfaces[-1].rot[:, 1])
        self.assertGreater(abs(heights[0]), 4 * MM)      # plate scale ~0.73 mm/arcsec
        self.assertAlmostEqual(heights[1] / heights[0], -1.0, delta=5e-4)


class TestFlagsAndErrors(unittest.TestCase):

    def test_bad_surface_definitions_raise(self):
        cases = {
            'unknown kind': dict(kind='lens'),
            'zernike without norm_radius': dict(kind='mirror', zernike={4: 1e-6}),
            'xy without norm_radius': dict(kind='mirror', xy={(2, 0): 1e-6}),
            'ideal lens without focal length': dict(kind='ideal_lens'),
            'ideal lens with zero focal length': dict(kind='ideal_lens', focal=0.0),
            'ideal lens with asphere': dict(kind='ideal_lens', focal=1.0, asphere=(0.0, 1e-3)),
            'ideal lens with xy': dict(kind='ideal_lens', focal=1.0, xy={(2, 0): 1e-3},
                                       norm_radius=1.0)}
        for label, kwargs in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                rt.Surface('s', **kwargs)

    def test_missed_ray_is_invalid_downstream(self):
        '''A ray at r > R misses the sphere: invalid there and after, OPD NaN'''
        x = np.array([0.0, 0.5, 1.5])
        for label, kwargs in (('conic', {}), ('asphere', dict(asphere=(1e-4,)))):
            with self.subTest(label):
                surfaces = [rt.Surface('M', 'mirror', curv=1.0, **kwargs),
                            rt.Surface('out', 'dummy', vertex=[0, 0, 2.0])]
                out, hits = rt.trace(star_rays(x, np.zeros(3), back=5.0), surfaces)
                for flags in (hits[0].valid, hits[1].valid, out.valid):
                    np.testing.assert_array_equal(flags, [True, True, False])
                self.assertTrue(np.isfinite(out.D).all())
                chief, _ = rt.trace(star_rays(np.zeros(1), np.zeros(1), back=5.0), surfaces)
                opd = rt.opd_reference_sphere(out, chief, np.array([0.0, 0.0, 0.5]))
                np.testing.assert_array_equal(np.isnan(opd), [False, False, True])

    def test_ray_missing_the_departure_is_invalid(self):
        '''Sag x^2 / 4 as asphere on a plane: the ray z = x / 2 - 1 crosses the base
        plane but never the surface (x^2 / 4 - x / 2 + 1 = 0 has no real root)'''
        direction = np.array([[1.0, 0.0, 0.5]]) / np.sqrt(1.25)
        rays = rt.Rays(np.array([[-2.0, 0.0, -2.0]]), direction, np.zeros(1))
        out, hits = rt.trace(rays, [rt.Surface('s', 'mirror', asphere=(0.25,))])
        self.assertFalse(hits[0].valid[0])
        self.assertFalse(out.valid[0])

    def test_mirror_behind_the_ray_is_missed(self):
        '''Real surfaces must be ahead of the ray, dummy planes may be behind'''
        rays = star_rays(np.zeros(1), np.zeros(1), back=1.0)
        for kind, expected in (('mirror', False), ('refract', False), ('dummy', True)):
            with self.subTest(kind):
                out, _ = rt.trace(rays, [rt.Surface('s', kind, vertex=[0, 0, 3.0])])
                self.assertEqual(out.valid[0], expected)

    def assert_same_trace(self, surfaces, with_dummies, rays):
        '''Same rays after the last surface, with and without the dummy planes'''
        out, _ = rt.trace(rays, surfaces)
        out_dummies, _ = rt.trace(rays, with_dummies)
        self.assertTrue(out.valid.all())
        self.assertTrue(out_dummies.valid.all())
        for name in ('P', 'D', 'opl'):
            np.testing.assert_allclose(getattr(out_dummies, name), getattr(out, name),
                                       rtol=0, atol=1e-13, err_msg=name)

    def test_stop_plane_on_the_vertex_of_m1(self):
        '''Usual in Zemax files: the edge of a concave M1 is before the plane of its stop'''
        rays = star_rays(*disc_grid(8.0, 16), 1 * ARCMIN, back=5.0)
        stop = rt.Surface('stop', 'dummy')
        for label, kwargs in (('conic', {}), ('asphere', dict(asphere=(0.0, 1e-6)))):
            with self.subTest(label):
                m1 = rt.Surface('M1', 'mirror', curv=1 / 28.8, conic=-1.0, **kwargs)
                self.assert_same_trace([m1], [stop, m1], rays)
                self.assert_same_trace([m1], [stop, stop, m1], rays)

    def test_dummy_planes_never_change_the_rays(self):
        '''Cassegrain with planes in front of the mirrors and beyond them'''
        r_m2, k_m2 = 2 * 2.4 * 14 / 11.6, -((14 + 2.4) / 11.6)**2
        m1 = rt.Surface('M1', 'mirror', curv=1 / 28.8, conic=-1.0)
        m2 = rt.Surface('M2', 'mirror', vertex=[0, 0, 12.0],
                        rot=rt.rotation_matrix(rx=np.pi), curv=-1 / r_m2, conic=k_m2)

        def plane(z):
            return rt.Surface('plane', 'dummy', vertex=[0, 0, z])

        rays = star_rays(*disc_grid(8.0, 16), 1 * ARCMIN, back=15.0)
        self.assert_same_trace([m1, m2], [plane(3.0), plane(-1.0), m1, plane(5.0),
                                          plane(14.0), m2], rays)

    def test_coincident_surfaces(self):
        '''Zero thickness between two tilted planes: rounding must not lose rays'''
        rot = rt.rotation_matrix(0.3, 0.2)
        rays = star_rays(*disc_grid(2.0, 16), 1e-3, 7e-4)
        mirror = rt.Surface('M', 'mirror', rot=rot)
        self.assert_same_trace([mirror], [rt.Surface('plane', 'dummy', rot=rot), mirror], rays)
        # two real surfaces: a glass plate of zero thickness does nothing
        plate = [rt.Surface('front', 'refract', rot=rot, n_after=1.5),
                 rt.Surface('back', 'refract', rot=rot)]
        out, _ = rt.trace(rays, plate)
        self.assertTrue(out.valid.all())
        np.testing.assert_allclose(out.D, rays.D, rtol=0, atol=1e-14)

    def test_mirror_before_the_last_mirror_is_missed(self):
        '''A dummy plane does not allow to go back beyond the last real surface'''
        rays = star_rays(np.zeros(1), np.zeros(1), back=1.0)
        fold = rt.Surface('M1', 'mirror')                       # light goes back to +z
        plane = rt.Surface('plane', 'dummy', vertex=[0, 0, 2.0])
        for z, expected in ((1.0, True), (-0.5, False)):
            with self.subTest(z=z):
                last = rt.Surface('M2', 'mirror', vertex=[0, 0, z])
                out, _ = rt.trace(rays, [fold, plane, last])
                self.assertEqual(out.valid[0], expected)

    def test_vignetted_rays_are_flagged_but_traced(self):
        '''Clear aperture: Hit.inside only, the ray stays valid'''
        x = np.array([0.1, 0.5, 1.5])
        mirror = rt.Surface('M', 'mirror', radius=1.0, inner_radius=0.2)
        out, hits = rt.trace(star_rays(x, np.zeros(3)), [mirror])
        np.testing.assert_array_equal(hits[0].inside, [False, True, False])
        np.testing.assert_array_equal(hits[0].valid, [True, True, True])
        np.testing.assert_array_equal(out.valid, [True, True, True])

    def test_empty_bundle(self):
        '''No rays: empty results, no error'''
        for label, kwargs in (('conic', {}), ('asphere', dict(asphere=(1e-3,)))):
            with self.subTest(label):
                out, hits = rt.trace(star_rays(np.zeros(0), np.zeros(0)),
                                     [rt.Surface('M', 'mirror', curv=0.1, **kwargs)])
                self.assertEqual(out.P.shape, (0, 3))
                self.assertEqual(len(hits[0].valid), 0)

    def test_total_internal_reflection(self):
        '''Glass to air: Snell below asin(1/n) = 41.8 deg, invalid above'''
        n_glass = 1.5
        angle = np.deg2rad([0.0, 41.0, 43.0, 70.0])
        direction = np.stack([np.sin(angle), np.zeros(4), np.cos(angle)], axis=1)
        rays = rt.Rays(-direction, direction, np.zeros(4), n=n_glass)
        out, hits = rt.trace(rays, [rt.Surface('face', 'refract', n_after=1.0)])
        expected = [True, True, False, False]
        np.testing.assert_array_equal(hits[0].valid, expected)
        np.testing.assert_array_equal(out.valid, expected)
        np.testing.assert_allclose(out.D[:2, 0], n_glass * np.sin(angle[:2]),
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(out.opl, n_glass * 1.0, rtol=0, atol=1e-14)

    def test_tracer_imports_nothing_from_specula(self):
        '''The tracer must be usable, or movable, by itself'''
        with open(rt.__file__, encoding='utf-8') as f:
            tree = ast.parse(f.read())
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                # a relative import would reach the rest of SPECULA
                modules.append('specula' if node.level else node.module)
        self.assertIn('numpy', modules)
        forbidden = [m for m in modules if m.split('.')[0] in ('specula', 'iteras')]
        self.assertEqual(forbidden, [])

    def test_opd_needs_the_chief_ray_and_a_radius(self):
        '''Without these errors the OPD would be finite and wrong, or all NaN'''
        mirror = rt.Surface('M', 'mirror', curv=0.4)
        rays, _ = rt.trace(star_rays(np.array([0.0, 0.1]), np.zeros(2)), [mirror])
        chief, _ = rt.trace(star_rays(np.zeros(1), np.zeros(1)), [mirror])
        with self.assertRaisesRegex(ValueError, 'radius 0'):
            rt.opd_reference_sphere(rays, chief, chief.P[0])
        # a sphere of radius 0.1 at 1 m on the side of the chief ray
        with self.assertRaisesRegex(ValueError, 'does not reach the reference sphere'):
            rt.opd_reference_sphere(rays, chief, np.array([1.0, 0.0, 1.25]), radius=0.1)
        chief.valid[0] = False
        # also with the image on the point of the lost ray, where the radius would be 0
        for image_point in (np.array([0.0, 0.0, 1.25]), chief.P[0]):
            with self.subTest(image_point=image_point):
                with self.assertRaisesRegex(ValueError, 'chief ray is lost'):
                    rt.opd_reference_sphere(rays, chief, image_point)


class TestRaysLostOrWrong(unittest.TestCase):

    def test_diverging_ideal_lens_has_no_opd(self):
        '''f < 0, collimated light: a spherical wave from the virtual focus'''
        x, y = disc_grid(0.5, 16)
        focal = -2.0
        lens = rt.Surface('L', 'ideal_lens', focal=focal)
        cases = {'on axis, +z': (0.0, 0.0, 1.0), 'oblique, +z': (0.1, -0.05, 1.0),
                 'on axis, -z': (0.0, 0.0, -1.0), 'oblique, -z': (0.1, -0.05, -1.0)}
        for label, direction in cases.items():
            with self.subTest(label):
                d = np.array(direction) / np.linalg.norm(direction)
                focus = focal * d / abs(d[2])
                out, hits = rt.trace(rt.ngs_rays(x, y, d), [lens])
                chief, _ = rt.trace(rt.ngs_rays(np.zeros(1), np.zeros(1), d), [lens])
                self.assertTrue(hits[0].valid.all())
                opd = rt.opd_reference_sphere(out, chief, focus)
                np.testing.assert_allclose(opd, 0, rtol=0, atol=1e-14)

    def test_ray_starting_on_the_far_side_of_the_sphere(self):
        '''back = 2 R: the chief ray starts on the sphere, and must still reach the mirror.

        Sphere, paraxial focus, sin(t) = r / R: the reflected ray makes 2t with the
        axis, and reaches the reference sphere (radius R / 2) after the path s with
        s^2 + 2 b s + g = 0, b = R (cos(2t) / 2 - cos t), g = R^2 (1 - cos t).
        '''
        radius = 2.5
        mirror = rt.Surface('M', 'mirror', curv=1 / radius)
        x, y = disc_grid(1.0, 16)
        focus = np.array([0.0, 0.0, radius / 2])
        chief, _ = rt.trace(star_rays(np.zeros(1), np.zeros(1), back=2 * radius), [mirror])
        self.assertTrue(chief.valid[0])
        opd, out, _ = star_opd([mirror], x, y, focus, back=2 * radius)
        self.assertTrue(out.valid.all())
        np.testing.assert_allclose(opd, star_opd([mirror], x, y, focus, back=4.0)[0],
                                   rtol=0, atol=1e-13)

        t = np.arcsin(np.hypot(x, y) / radius)
        b = radius * (np.cos(2 * t) / 2 - np.cos(t))
        g = radius**2 * (1 - np.cos(t))
        expected = -radius * (1 - np.cos(t)) + g / (-b + np.sqrt(b**2 - g))
        np.testing.assert_allclose(opd, expected, rtol=0, atol=1e-13)

    def test_crossing_of_the_reference_sphere(self):
        '''Ray at the distance e from the centre C: P = N + s D, N the point nearest to C. It
        crosses the sphere of radius R at s = -h (before C) and +h (after), h = sqrt(R^2 - e^2).
        after_center=None takes the one nearest to the ray. The OPL changes by n (s - s_start)'''
        radius, e, index = 2.0, 0.5, 1.5
        h = np.sqrt(radius**2 - e**2)
        centre = np.array([0.3, -0.2, 1.0])
        direction = np.array([2.0, 3.0, 6.0]) / 7
        nearest = centre + e * np.array([3.0, -2.0, 0.0]) / np.sqrt(13)     # normal to D
        start = np.array([-7.0, -0.5, 0.5, 5.0])    # s: before and after C, out and in
        rays = rt.Rays(nearest + start[:, None] * direction, np.tile(direction, (4, 1)),
                       np.full(4, 10.0), n=index)
        for after_center, s in ((False, np.full(4, -h)), (True, np.full(4, h)),
                                (None, np.array([-h, -h, h, h]))):
            with self.subTest(after_center=after_center):
                out = rt.to_reference_sphere(rays, centre, radius, after_center)
                self.assertTrue(out.valid.all())
                np.testing.assert_allclose(out.P, nearest + s[:, None] * direction,
                                           rtol=0, atol=1e-12)
                np.testing.assert_allclose(out.opl, 10 + index * (s - start), rtol=0, atol=1e-12)

    def test_thin_asphere_with_the_base_conic_behind_the_ray(self):
        '''The outer ray leaves the first face (z = 2.25 mm) after the base plane of the
        second one (z = 2 mm), but before its aspheric surface (z = 5.4 mm)'''
        x = np.array([0.005, 0.010, 0.015])
        surfaces = [rt.Surface('S1', 'refract', curv=20.0, n_after=1.5),
                    rt.Surface('S2', 'refract', vertex=[0, 0, 0.002], asphere=(15.0,))]
        rays = rt.ngs_rays(x, np.zeros(3), np.array([0.0, 0.0, 1.0]), back=0.1)
        out, hits = rt.trace(rays, surfaces)
        self.assertTrue(out.valid.all())
        p = hits[1].p
        np.testing.assert_allclose(p[:, 2], 15.0 * (p[:, 0]**2 + p[:, 1]**2),
                                   rtol=0, atol=1e-12)
        self.assertTrue(np.all(hits[1].opl - hits[0].opl > 0))


class TestLimitsOfTheInput(unittest.TestCase):

    def test_ray_on_the_edge_of_the_conic_domain_is_lost(self):
        '''Hemisphere plus asphere, hit at r = R where the slope is vertical'''
        d = np.array([[0.0, 0.5, -np.sqrt(0.75)]])
        rays = rt.Rays(np.array([0.0, 1.0, 0.8]) - 0.2 * d, d, np.zeros(1))
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)     # no division by zero
            out, hits = rt.trace(rays, [rt.Surface('s', 'mirror', curv=1.0, asphere=(-0.2,))])
        self.assertFalse(hits[0].valid[0])
        self.assertFalse(out.valid[0])
        self.assertTrue(np.isfinite(out.D).all())

    def test_ray_parallel_to_an_ideal_lens_is_lost(self):
        rays = rt.Rays(np.array([[-1.0, 0.1, 0.5]]), np.array([[1.0, 0.0, 0.0]]),
                       np.zeros(1))
        out, _ = rt.trace(rays, [rt.Surface('L', 'ideal_lens', focal=1.0)])
        self.assertFalse(out.valid[0])
        for name in ('P', 'D', 'opl'):
            self.assertTrue(np.isfinite(getattr(out, name)).all(), name)

    def test_very_long_path_to_a_surface_with_departure(self):
        '''1e5 m: the rounding of p + t d is ~1e-11 m, the rays must not be lost'''
        x, y = np.linspace(-4, 4, 20), np.linspace(3, -2, 20)
        rays = star_rays(x, y, 1 * ARCMIN, back=1e5)
        out, hits = rt.trace(rays, [rt.Surface('far', 'mirror', asphere=(1e-4,))])
        self.assertTrue(out.valid.all())
        p = hits[0].p
        np.testing.assert_allclose(p[:, 2], 1e-4 * (p[:, 0]**2 + p[:, 1]**2),
                                   rtol=0, atol=1e-10)

    def test_wrong_surface_parameters(self):
        cases = [
            ('norm_radius 0', dict(norm_radius=0.0), 'norm_radius must be positive'),
            ('norm_radius < 0', dict(norm_radius=-1.0), 'norm_radius must be positive'),
            ('inner_radius < 0', dict(inner_radius=-0.1), 'clear aperture'),
            ('inner_radius = radius', dict(radius=1.0, inner_radius=1.0), 'clear aperture'),
            ('inner_radius > radius', dict(radius=1.0, inner_radius=2.0), 'clear aperture'),
            ('radius < 0', dict(radius=-1.0), 'clear aperture'),
            ('n_after 0', dict(n_after=0.0), 'n_after must be positive'),
            ('n_after inf', dict(n_after=np.inf), 'n_after must be positive and finite'),
            ('Noll 0', dict(zernike={0: 1e-6}, norm_radius=1.0), 'starts from 1'),
            # first Noll index of the radial order 31
            ('order 31', dict(zernike={31 * 32 // 2 + 1: 1e-6}, norm_radius=1.0),
             'radial order 31')]
        for label, kwargs, message in cases:
            with self.subTest(label), self.assertRaisesRegex(ValueError, message):
                rt.Surface('s', 'mirror', **kwargs)

    def test_zernike_of_the_maximum_radial_order(self):
        '''Z = sqrt(n + 1) R_n^0, R_n^0(rho) = (-1)^(n/2) P_(n/2)(1 - 2 rho^2)'''
        n = 30
        j = n * (n + 1) // 2 + 1                        # m = 0
        rho = np.linspace(0, 1, 201)
        surface = rt.Surface('s', 'mirror', zernike={j: 1.0}, norm_radius=1.0)
        # an oblique meridian, to use both u and v
        sag = surface.sag(0.6 * rho, 0.8 * rho)
        expected = np.sqrt(n + 1) * (-1)**(n // 2) * eval_jacobi(n // 2, 0, 0, 1 - 2 * rho**2)
        # relative to the value on the edge, sqrt(n + 1)
        np.testing.assert_allclose(sag, expected, rtol=0, atol=1e-4 * np.sqrt(n + 1))

    def test_integer_start_points_keep_z_ref(self):
        x, y = np.array([0, 1]), np.array([2, 0])
        sources = {
            'star': rt.ngs_rays(x, y, np.array([0.0, 0.0, -1.0]), z_ref=0.7, back=1.0),
            'point source': rt.point_source_rays(x, y, np.array([0.0, 0.0, 100.0]),
                                                 z_ref=0.7, back=1.0)}
        for label, rays in sources.items():
            with self.subTest(label):
                np.testing.assert_allclose(rays.P + 1.0 * rays.D,
                                           [[0, 2, 0.7], [1, 0, 0.7]], rtol=0, atol=1e-14)

    def test_invert_map_on_a_line_along_y(self):
        '''All x = 0: the extent of the start grid comes from y only'''
        y_grid = np.linspace(-1.0, 1.0, 11)
        y_true = np.array([-0.55, 0.05, 0.75])
        zero = np.zeros(3)
        x, y, _ = rt.invert_map(lambda x, y: (2.0 * x, -0.5 * y + 0.1), np.zeros(11), y_grid,
                                zero, -0.5 * y_true + 0.1, degree=2)
        np.testing.assert_allclose(x, zero, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y, y_true, rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
