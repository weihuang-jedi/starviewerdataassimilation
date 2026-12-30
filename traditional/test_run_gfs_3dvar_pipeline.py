"""Tests for observation placement and the 3D-Var gradient. Run: pytest traditional"""

import numpy as np
import pytest
from run_gfs_3dvar_pipeline import SIGMA_B, STATE_VARS, interpolation_matrix, make_cost_function

HEIGHTS = np.array([2.0, 1000.0, 5000.0, 10000.0, 20000.0])
LATS = np.arange(90.0, -91.0, -5.0)  # north to south, as in GFS
LONS = np.arange(0.0, 360.0, 5.0)
SHAPE = (len(HEIGHTS), len(LATS), len(LONS))


@pytest.mark.parametrize("lons", [LONS, np.where(LONS > 180, LONS - 360, LONS)])
@pytest.mark.parametrize(
    "lat, lon", [(39.8, -104.9), (51.5, -0.1), (-33.9, 151.2), (-0.2, 281.5), (10.0, 179.9), (90.0, 0.0), (-90.0, 0.0)]
)
def test_observation_lands_at_its_location(lat, lon, lons):
    H, inside = interpolation_matrix(np.array([lat]), np.array([lon]), np.array([5574.0]), LATS, lons, HEIGHTS)
    z, y, x = np.meshgrid(HEIGHTS, LATS, np.radians(lons), indexing="ij")
    assert inside[0]
    assert H @ z.ravel() == pytest.approx(5574.0)
    assert H @ y.ravel() == pytest.approx(lat)
    found = np.degrees(np.arctan2(H @ np.sin(x).ravel(), H @ np.cos(x).ravel()))[0]
    assert (found - lon + 180) % 360 - 180 == pytest.approx(0.0, abs=0.1)


def test_observations_outside_the_grid_are_flagged():
    _, inside = interpolation_matrix(np.zeros(2), np.zeros(2), np.array([-30000.0, 25000.0]), LATS, LONS, HEIGHTS)
    assert not inside.any()


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    n = 40
    H, _ = interpolation_matrix(
        rng.uniform(-90, 90, n), rng.uniform(-180, 180, n), rng.uniform(2, 20000, n), LATS, LONS, HEIGHTS
    )
    obs = {v: {"H": H, "d": rng.normal(size=n) * SIGMA_B[v], "error": np.full(n, SIGMA_B[v])} for v in STATE_VARS}
    cost = make_cost_function(obs, SHAPE)
    v, dv = rng.normal(size=(2, len(STATE_VARS) * int(np.prod(SHAPE))))
    eps = 1e-4
    numeric = (sum(cost(v + eps * dv)[:2]) - sum(cost(v - eps * dv)[:2])) / (2 * eps)
    assert cost(v)[2] @ dv == pytest.approx(numeric, rel=1e-6)
