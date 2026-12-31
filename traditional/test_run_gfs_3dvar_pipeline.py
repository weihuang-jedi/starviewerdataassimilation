"""Tests for observation placement and the 3D-Var gradient. Run: pytest traditional"""

import amsua
import numpy as np
import pytest
import xarray as xr
from run_gfs_3dvar_pipeline import (
    SIGMA_B,
    STATE_VARS,
    horizontal_matrix,
    interpolation_matrix,
    make_cost_function,
)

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


@pytest.fixture
def amsua_case(tmp_path):
    """Radiances simulated from a warmer atmosphere, with satellite and scan biases and one broken channel."""
    rng = np.random.default_rng(0)
    n = 40000  # enough per satellite and scan position for a stable median
    p = 101325.0 * np.exp(-HEIGHTS / 7000.0)[:, None, None] * np.ones(SHAPE)
    t = (np.maximum(288.0 - 0.0065 * HEIGHTS, 215.0))[:, None, None] * np.ones(SHAPE)
    lat, lon = rng.uniform(-90, 90, n), rng.uniform(-180, 180, n)
    sat, scan = rng.integers(1, 4, n), rng.integers(1, 31, n)
    zenith = np.abs(scan - 15.5) * 3.8
    warm = 1.0 * np.sin(np.radians(2 * lon))  # zero median, so bias correction keeps it

    tb = np.full((n, 15), 250.0)
    ln_p = np.log(np.tile(p[:, 0, 0] / 100.0, (n, 1)))
    for ch in amsua.CHANNELS:
        weights = amsua.weighting_function(ln_p, ch, zenith)
        tb[:, ch - 1] = weights @ t[:, 0, 0] + warm + sat + 0.1 * scan
    tb[sat == 3, 6 - 1] += rng.normal(0, 20, np.sum(sat == 3))

    path = tmp_path / "amsua.nc"
    obs = {"latitude": lat, "longitude": lon, "sat_id": sat, "scan_position": scan, "zenith_angle": zenith}
    obs |= {"surface_height": np.zeros(n), "time_offset": rng.uniform(-3, 3, n)}
    ds = xr.Dataset({k: ("obs_idx", v) for k, v in obs.items()} | {"tb": (("obs_idx", "channel"), tb)})
    ds.assign_coords(channel=np.arange(1, 16)).to_netcdf(path)
    return path, {"t": t, "p": p}


def test_amsua_recovers_signal_after_bias_correction(amsua_case, capsys):
    path, xb = amsua_case
    obs = amsua.ingest_amsua(path, xb, horizontal_matrix, LATS, LONS)
    warm = np.broadcast_to(np.sin(np.radians(2 * LONS)), SHAPE).ravel()
    assert np.corrcoef(obs["H"] @ warm, obs["d"])[0, 1] > 0.97
    assert "channel 6" in capsys.readouterr().out.split("rejected: [3]")[0]


def test_amsua_weights_sum_to_one(amsua_case):
    obs = amsua.ingest_amsua(*amsua_case, horizontal_matrix, LATS, LONS)
    np.testing.assert_allclose(obs["H"] @ np.ones(int(np.prod(SHAPE))), 1.0)
