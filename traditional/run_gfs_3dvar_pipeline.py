#!/usr/bin/env python3
"""
GFS / ANEMOI 5-VARIABLE 3D-VAR DA PIPELINE (Z-LEVEL COORDINATE SYSTEM)
----------------------------------------------------------------------
Solves 3D-Var with proper Adjoint H^T formulation, normalized control variables,
and spatial B-matrix background error covariance smoothing.
"""

import argparse
import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
import xarray as xr
from amsua import ingest_amsua

STATE_VARS = ["p", "t", "u", "v", "q"]

# Typical physical scale factors for normalization
SIGMA_B = {
    "p": 100.0,    # Pressure (Pa)
    "t": 1.5,      # Temperature (K)
    "u": 3.0,      # Wind U (m/s)
    "v": 3.0,      # Wind V (m/s)
    "q": 0.001,    # Specific Humidity (kg/kg)
}


def td_to_q(td_k, p_pa):
    """Calculates specific humidity q (kg/kg) from Td (K) and p (Pa)."""
    td_c = td_k - 273.15
    e = 611.2 * np.exp((17.67 * td_c) / (td_c + 243.5))
    q = (0.622 * e) / (p_pa - (0.378 * e))
    return np.maximum(q, 1e-7)


def load_background(bg_path):
    print(f"\n[1/4] Ingesting background state x_b: '{bg_path}'")
    ds = xr.open_dataset(bg_path)

    lat_key = next(k for k in ["latitude", "lat", "LAT"] if k in ds.coords or k in ds.data_vars)
    lon_key = next(k for k in ["longitude", "lon", "LON"] if k in ds.coords or k in ds.data_vars)
    height_key = next(k for k in ["height", "z", "level", "isobaricInhPa"] if k in ds.coords or k in ds.data_vars)

    lats = ds[lat_key].values.astype(np.float64)
    lons = ds[lon_key].values.astype(np.float64)
    heights = ds[height_key].values.astype(np.float64)

    grid_shape = (len(heights), len(lats), len(lons))
    xb_dict = {}

    for var in STATE_VARS:
        if var in ds:
            data = ds[var].values.astype(np.float32)
            if var == "p" and np.max(data) < 2000:
                data = data * 100.0
            xb_dict[var] = data
        else:
            if var == "p":
                p_prof = 101325.0 * np.exp(-heights / 7000.0) if np.max(heights) > 200 else 100000.0 - heights * 100.0
                xb_dict[var] = np.tile(p_prof[:, None, None], (1, len(lats), len(lons))).astype(np.float32)
            elif var == "q":
                xb_dict[var] = np.full(grid_shape, 0.005, dtype=np.float32)
            elif var == "t":
                xb_dict[var] = np.full(grid_shape, 288.15, dtype=np.float32)
            else:
                xb_dict[var] = np.zeros(grid_shape, dtype=np.float32)

    return xb_dict, lats, lons, heights


def locate(x, axis):
    """
    Finds the two grid points around each x and the weight of the second one.

    The axis may be ascending or descending (GFS latitudes run north to south).
    Returns (index_0, index_1, weight_1, inside).
    """
    order = np.argsort(axis)
    ordered = axis[order]
    lo = np.clip(np.searchsorted(ordered, x, side="right") - 1, 0, len(axis) - 2)
    weight = (x - ordered[lo]) / (ordered[lo + 1] - ordered[lo])
    return order[lo], order[lo + 1], weight, (x >= ordered[0]) & (x <= ordered[-1])


def is_global(lons_grid):
    """True if the longitudes go all the way round, so the last point neighbors the first."""
    ordered = np.sort(lons_grid % 360.0)
    return ordered[0] + 360.0 - ordered[-1] < 1.5 * np.median(np.diff(ordered))


def locate_longitude(x, lons_grid):
    """Like locate(), for longitudes in any convention. Global grids wrap around."""
    if not is_global(lons_grid):
        start = np.min(lons_grid)
        return locate((x - start) % 360.0 + start, lons_grid)
    axis = lons_grid % 360.0
    first = np.argmin(axis)
    x = (x - axis[first]) % 360.0 + axis[first]
    i0, i1, weight, inside = locate(x, np.append(axis, axis[first] + 360.0))
    n = len(axis)
    return np.where(i0 == n, first, i0), np.where(i1 == n, first, i1), weight, inside


def interpolation_matrix(obs_lat, obs_lon, obs_z, lats_grid, lons_grid, heights_grid):
    """Sparse trilinear interpolation from the (height, lat, lon) grid to observations, and an inside-grid mask."""
    k = locate(obs_z, heights_grid)
    i = locate(obs_lat, lats_grid)
    j = locate_longitude(obs_lon, lons_grid)
    shape_3d = (len(heights_grid), len(lats_grid), len(lons_grid))

    rows, cols, weights = [], [], []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                rows.append(np.arange(len(obs_z)))
                cols.append(np.ravel_multi_index((k[a], i[b], j[c]), shape_3d))
                weights.append(np.prod([ax[2] if side else 1.0 - ax[2] for ax, side in ((k, a), (i, b), (j, c))], axis=0))

    matrix = sp.csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(obs_z), int(np.prod(shape_3d))),
    )
    return matrix, k[3] & i[3] & j[3]


def horizontal_matrix(obs_lat, obs_lon, lats_grid, lons_grid):
    """Sparse bilinear interpolation from the (lat, lon) grid to observations, and an inside-grid mask."""
    matrix, inside = interpolation_matrix(
        obs_lat, obs_lon, np.zeros(len(obs_lat)), lats_grid, lons_grid, np.array([0.0, 1.0])
    )
    matrix = matrix[:, : len(lats_grid) * len(lons_grid)]
    matrix.eliminate_zeros()
    return matrix, inside


def merge_obs(first, second):
    """Joins two sets of observations of the same variable."""
    return {
        "H": sp.vstack([first["H"], second["H"]], format="csr"),
        "d": np.concatenate([first["d"], second["d"]]),
        "error": np.concatenate([first["error"], second["error"]]),
    }


def ingest_conventional_obs(conv_path, xb_dict, lats_grid, lons_grid, heights_grid):
    """
    Reads observations and builds, for each variable, the innovation y - H(x_b) and linear operator H.

    Pressure is interpolated in log(p), because it falls off exponentially between height levels.
    """
    print(f"[2/4] Ingesting conventional observations: '{conv_path}'")
    with xr.open_dataset(conv_path) as ds_conv:
        if "height" not in ds_conv:
            raise ValueError(f"'{conv_path}' has no 'height' variable. Recreate it with fetch_nnja_obs.py.")
        df = ds_conv[
            ["variable", "observation_value", "observation_error", "latitude", "longitude", "level", "height"]
        ].to_dataframe()

    # Dewpoint -> specific humidity
    is_td = df["variable"] == "td"
    df.loc[is_td, "observation_value"] = td_to_q(
        df.loc[is_td, "observation_value"], df.loc[is_td, "level"] * 100.0
    ).astype(np.float32)
    df.loc[is_td, "observation_error"] = 0.001
    df.loc[is_td, "variable"] = "q"

    conv_obs = {}
    for var in STATE_VARS:
        obs = df[(df["variable"] == var) & np.isfinite(df["observation_value"]) & (df["observation_error"] > 0)]
        H, inside = interpolation_matrix(
            *(obs[c].to_numpy(dtype=np.float64) for c in ("latitude", "longitude", "height")),
            lats_grid, lons_grid, heights_grid,
        )
        H, obs = H[inside], obs[inside]
        if obs.empty:
            continue

        xb = xb_dict[var].ravel().astype(np.float64)
        if var == "p":
            hx = np.exp(H @ np.log(xb))
            H = sp.diags(hx) @ H @ sp.diags(1.0 / xb)
        else:
            hx = H @ xb

        innovation = obs["observation_value"].to_numpy(dtype=np.float64) - hx
        conv_obs[var] = {"H": H.tocsr(), "d": innovation, "error": obs["observation_error"].to_numpy(dtype=np.float64)}
        rms = np.sqrt(np.mean(innovation**2))
        print(f"  -> {var}: {len(obs):6d} obs | y - H(x_b): mean {innovation.mean():10.4g}, rms {rms:10.4g}")

    if not conv_obs:
        raise ValueError(f"No observations in '{conv_path}' fall inside the background grid.")
    return conv_obs


# Smoothing lengths of B^{1/2} in grid points (height, latitude, longitude)
B_SMOOTHING = (1.0, 2.0, 2.0)


def spatial_b_norm():
    """Scale that gives B unit diagonal away from the edges, so SIGMA_B is the actual background error."""
    impulse = np.zeros([2 * int(4 * s + 0.5) + 1 for s in B_SMOOTHING])
    impulse[tuple(n // 2 for n in impulse.shape)] = 1.0
    return 1.0 / np.sqrt(np.sum(gaussian_filter(impulse, sigma=B_SMOOTHING, mode="constant") ** 2))


def apply_spatial_b(grid_3d, lon_mode="wrap"):
    """Applies Gaussian spatial smoothing to model B-matrix covariances. The operator is self-adjoint."""
    return gaussian_filter(grid_3d, sigma=B_SMOOTHING, mode=("reflect", "reflect", lon_mode)) * spatial_b_norm()


def make_cost_function(conv_obs, shape_3d, lon_mode="wrap"):
    """Returns J(v) and its gradient for the control variable v, where delta_x = B^{1/2} v."""
    n_grid = int(np.prod(shape_3d))

    def cost_and_grad(v_vec):
        J_b = 0.5 * np.sum(v_vec**2)
        J_o = 0.0
        grad = v_vec.copy()

        for idx, var in enumerate(STATE_VARS):
            if var not in conv_obs:
                continue
            obs = conv_obs[var]
            part = slice(idx * n_grid, (idx + 1) * n_grid)

            # Increment, then residual d - H delta_x
            dx = apply_spatial_b(v_vec[part].reshape(shape_3d) * SIGMA_B[var], lon_mode)
            residual = obs["d"] - obs["H"] @ dx.ravel()
            J_o += 0.5 * np.sum((residual / obs["error"]) ** 2)

            # Adjoint: (B^{1/2})^T H^T R^{-1} residual
            grad_x = -(obs["H"].T @ (residual / obs["error"] ** 2))
            grad[part] += (apply_spatial_b(grad_x.reshape(shape_3d), lon_mode) * SIGMA_B[var]).ravel()

        return J_b, J_o, grad

    return cost_and_grad


def run_3dvar(xb_dict, conv_obs, lons_grid, maxiter=30):
    print("\n==================================================================")
    print("      GFS / ANEMOI 5-VARIABLE 3D-VAR DA PIPELINE")
    print("==================================================================")
    print(f"[3/4] Minimizing Cost Function via L-BFGS-B (Max Iterations: {maxiter})...")

    shape_3d = xb_dict[STATE_VARS[0]].shape
    n_grid = int(np.prod(shape_3d))
    lon_mode = "wrap" if is_global(lons_grid) else "reflect"
    cost = make_cost_function(conv_obs, shape_3d, lon_mode)

    evaluations = [0]

    def objective(v_vec):
        J_b, J_o, grad = cost(v_vec)
        evaluations[0] += 1
        if evaluations[0] % 5 == 0 or evaluations[0] == 1:
            print(f"  Eval {evaluations[0]:02d} | Cost J: {J_b + J_o:.4f} (J_b: {J_b:.4f}, J_o: {J_o:.4f})")
        return J_b + J_o, grad

    res = opt.minimize(
        objective,
        np.zeros(n_grid * len(STATE_VARS), dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-6, "gtol": 1e-5},
    )

    print(f"  -> Stopped after {res.nit} iterations: {res.message}. Final Cost J: {res.fun:.4f}")

    # Convert optimal v back to physical analysis xa = xb + B^{1/2} v
    v_opt = res.x
    xa_dict = {}
    for idx, var in enumerate(STATE_VARS):
        v_var = v_opt[idx * n_grid : (idx + 1) * n_grid].reshape(shape_3d)
        dx_opt = apply_spatial_b(v_var * SIGMA_B[var], lon_mode).astype(np.float32)
        xa_dict[var] = xb_dict[var] + dx_opt

    return xa_dict, res.nit


def main():
    parser = argparse.ArgumentParser(description="Run GFS 3D-Var Pipeline in Z-Level Coordinates")
    parser.add_argument("--bg", type=str, required=True, help="Background NetCDF file")
    parser.add_argument("--conv", type=str, default=None, help="Conventional obs NetCDF file")
    parser.add_argument("--amsua", type=str, default=None, help="AMSU-A NetCDF file")
    parser.add_argument("--output", type=str, default="gfs.20230701.t12z.1p00.anal.nc", help="Output NetCDF file")
    parser.add_argument("--maxiter", type=int, default=30, help="Max iterations")

    args = parser.parse_args()
    if not (args.conv or args.amsua):
        parser.error("give --conv, --amsua or both")

    xb_dict, lats, lons, heights = load_background(args.bg)

    obs = {}
    if args.conv:
        obs = ingest_conventional_obs(args.conv, xb_dict, lats, lons, heights)
    if args.amsua:
        amsua = ingest_amsua(args.amsua, xb_dict, horizontal_matrix, lats, lons)
        obs["t"] = merge_obs(obs["t"], amsua) if "t" in obs else amsua

    xa_dict, n_iters = run_3dvar(xb_dict, obs, lons, maxiter=args.maxiter)

    print(f"\n[4/4] Exporting analysis output to: '{args.output}'")

    data_vars = {}
    for var in STATE_VARS:
        bg = xb_dict[var]
        anal = xa_dict[var]
        inc = anal - bg

        v_upper = var.upper()
        data_vars[f"{var}_background"] = (
            ("height", "latitude", "longitude"),
            bg,
            {"long_name": f"GFS Background State ({v_upper})"},
        )
        data_vars[f"{var}_analysis"] = (
            ("height", "latitude", "longitude"),
            anal,
            {"long_name": f"Constrained 3D-Var Analysis ({v_upper})"},
        )
        data_vars[f"{var}_increment"] = (
            ("height", "latitude", "longitude"),
            inc,
            {"long_name": f"Constrained 3D-Var Increment ({v_upper})"},
        )

    out_ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "height": ("height", heights),
            "latitude": ("latitude", lats),
            "longitude": ("longitude", lons),
        },
        attrs={
            "title": "5-Variable GFS 3D-Var Analysis",
            "institution": "Anemoi DA Environment",
            "variables_assimilated": "p, t, u, v, q",
            "iterations": str(n_iters),
        },
    )

    out_ds.to_netcdf(args.output)
    print("==================================================================")
    print("3D-Var Data Assimilation Completed Successfully!")
    print("==================================================================")


if __name__ == "__main__":
    main()
