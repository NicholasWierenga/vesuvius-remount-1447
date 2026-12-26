"""Tests with artificial coordinate systems. No acquired volumes or parameters."""
import json

import numpy as np
import pytest

from .grid import d0_to_f2_grid, f2_to_d0_grid, grid
from .r2 import R2, f0_to_f2, f2_to_f0, load


def toy():
    def bend(center, value):
        return dict(centre=center, scale=5., control_points=[[1., 2., 3.], [-8., 1., 7.]],
                    weights=[[value, -value/3, 0.], [0., value/5, -value/5]],
                    affine=[[1., 2., 3.], [.1, .2, .3], [0., 0., 0.], [0., 0., 0.]])
    d = bend([6.,7.,8.], .05)
    d["inverse"] = bend([5.,12.,2.], -.2)
    return R2(dict(transformation_matrix=[[2,0,0,1],[0,3,0,2],[0,0,4,3]], deformation=d))


def test_axis_order_units_and_distinct_inverse():
    m = toy()
    x = np.array([1., 2., 3.])
    np.testing.assert_array_equal(m.affine(x), [0., 0., 0.])
    np.testing.assert_array_equal(m.affine(x, inverse=True), [3., 8., 15.])
    residual = np.array([1., 2., 3.]) - .8*np.array([.1,.2,.3])
    residual -= np.sqrt(98.)/5*np.array([0., -.04, .04])
    np.testing.assert_allclose(m.forward(x), residual, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(f2_to_f0([0, 1, 2]), [1.5, 5.5, 9.5])
    np.testing.assert_array_equal(f0_to_f2(f2_to_f0(x)), x)
    assert m.inverse(np.empty((0,3))).shape == (0,3)


@pytest.mark.parametrize("inverse", [False, True])
def test_analytic_jacobian_and_tangent_bound(inverse):
    m = toy()
    fn = m.inverse if inverse else m.forward
    seed = np.random.default_rng(7841)
    p = seed.normal(size=(128, 3))
    p[0] = [1,2,3]  # At a cusp the centered difference uses a symmetric radial derivative.
    h = 1.e-4
    approx = np.stack([(fn(p + e) - fn(p - e))/(2*h) for e in np.eye(3)*h], axis=-1)
    J = m.jacobian(p, inverse=inverse)
    np.testing.assert_allclose(approx, J, atol=1e-8, rtol=0)
    delta = seed.normal(size=p.shape)
    for radius in (0, .01, 1, 100):
        d = radius * delta / np.linalg.norm(delta, axis=-1, keepdims=True)
        actual = np.linalg.norm(fn(p + d) - fn(p) - np.einsum("nij,nj->ni", J, d), axis=-1)
        assert np.all(actual <= m.tangent_bound(p, radius, inverse=inverse) + 1e-11)


@pytest.mark.parametrize("shape", [(3,7,11), (1,7,9), (17,1,1), (1,1,1)])
@pytest.mark.parametrize("fine", [False,True])
def test_regular_grid_axes_and_bound(shape, fine):
    m = toy()
    origin = [-2., -2., -2.]
    coords = np.indices(shape)[::-1].transpose(1,2,3,0) + origin
    fn = f2_to_d0_grid if fine else d0_to_f2_grid
    exact = m.inverse(f2_to_f0(coords)) if fine else f0_to_f2(m.forward(coords))
    for tolerance in [0., .001, .1, 1.]:
        got, stats = fn(m, origin, shape, tol_d=tolerance)
        assert got.shape == (*shape,3) and got.dtype == np.float64
        error = np.linalg.norm(exact - got, axis=-1).max()
        distance = error if fine else error * 4 * 2.403/9.366
        assert distance <= stats["bound_d"] + 1e-11
        assert stats["bound_d"] <= tolerance + 1e-15


def test_untrusted_projection_rejected(tmp_path):
    params = dict(schema_version="1.3.0", fixed_volume="x", transformation_matrix=np.eye(3,4).tolist(),
                  deformation=dict(model="thin-plate-spline", kernel="-r", centre=[0]*3, scale=1.,
                                   weights=[], affine=[], control_points=[]))
    params["deformation"]["inverse"] = dict(params["deformation"])
    file = tmp_path/"incorrect.json"
    file.write_text(json.dumps(params))
    with pytest.raises(ValueError, match="exact PHerc"):
        load(file)
    with pytest.raises(ValueError):
        grid(toy(), [1,2,3], shape_zyx=(0,5,1))
