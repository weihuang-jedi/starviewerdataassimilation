"""
AMSU-A brightness temperature assimilation for the 3D-Var.

The observation operator is a weighted mean of the temperature profile, with a Gaussian weight in log(pressure):

    Tb(c) = sum_k W_c(p_k) T_k,    sum_k W_c(p_k) = 1

It replaces a radiative transfer model such as CRTM or RTTOV, so only channels that see the middle and upper
troposphere, with little signal from the surface or from above the model top, are used.

Peaks, widths and standard deviations were fitted to real NNJA-AI radiances and a GFS 6 h forecast for 2023-06-28 12 UTC.
"""

import numpy as np
import scipy.sparse as sp
import xarray as xr

# Channel: (peak pressure at nadir in hPa, width in ln(p), standard deviation of y - H(x_b) in K)
CHANNELS = {
    6: (307.0, 0.69, 0.40),
    7: (213.0, 0.68, 0.40),
    8: (142.0, 0.70, 0.45),
}

# The departures are mostly error of this simplified operator, which is similar over large areas, so the
# observation error is much larger than their standard deviation. Even so, the analysis
# fits held-back radiosondes slightly worse than it does without AMSU-A (see the README).
ERROR_INFLATION = 4.0

MAX_SURFACE_HEIGHT = 1000.0  # m, higher terrain is seen by channel 6
VALID_TB = (150.0, 300.0)  # K
THINNING_DEG = 2.0  # box size, about 220 km
MAX_NOISE_RATIO = 1.5  # reject a satellite's channel if this much noisier than the best satellite
GROSS_CHECK = 3.0  # reject departures larger than this many standard deviations


def weighting_function(ln_p, channel, zenith_deg):
    """Normalized weights, shape [obs, level]. Slanted views see higher in the atmosphere."""
    peak, width, _ = CHANNELS[channel]
    ln_peak = np.log(peak) + 0.5 * np.log(np.cos(np.radians(zenith_deg)))
    layer = np.abs(np.gradient(ln_p, axis=1))
    weights = layer * np.exp(-0.5 * ((ln_p - ln_peak[:, None]) / width) ** 2)
    return weights / weights.sum(axis=1, keepdims=True)


def robust_std(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def remove_bias(departure, sat_id, scan_position):
    """Subtracts the median departure of each satellite and scan position."""
    corrected = departure.copy()
    groups = sat_id.astype(np.int64) * 100 + scan_position
    for group in np.unique(groups):
        mask = groups == group
        corrected[mask] -= np.median(departure[mask])
    return corrected


def reliable_satellites(departure, sat_id):
    """Satellites whose channel is not much noisier than the best one. Finds failed channels."""
    noise = {s: robust_std(departure[sat_id == s]) for s in np.unique(sat_id)}
    return [s for s, value in noise.items() if value <= MAX_NOISE_RATIO * min(noise.values())]


def thin(lat, lon, time_offset):
    """Indices of one observation per roughly equal-area box, the closest in time to the analysis."""
    row = np.floor((lat + 90.0) / THINNING_DEG).astype(np.int64)
    row_lat = np.radians((row + 0.5) * THINNING_DEG - 90.0)
    n_cols = np.maximum(1, np.round(360.0 / THINNING_DEG * np.cos(row_lat))).astype(np.int64)
    col = np.floor((lon % 360.0) / 360.0 * n_cols).astype(np.int64)
    order = np.argsort(np.abs(time_offset), kind="stable")
    _, first = np.unique(row[order] * 100000 + col[order], return_index=True)
    return np.sort(order[first])


def ingest_amsua(path, xb_dict, horizontal_matrix, lats_grid, lons_grid):
    """
    Reads AMSU-A radiances and returns the bias-corrected departures and the operator linear in temperature.

    horizontal_matrix(lat, lon) must return the sparse [obs, lat * lon] interpolation and an inside-grid mask.
    """
    print(f"  -> Reading AMSU-A radiances: '{path}'")
    with xr.open_dataset(path, decode_timedelta=False) as ds:
        if "scan_position" not in ds:
            raise ValueError(f"'{path}' has no 'scan_position' variable. Recreate it with fetch_nnja_obs.py.")
        ds = ds.load()

    names = ("latitude", "longitude", "zenith_angle", "surface_height", "time_offset")
    lat, lon, zenith, surface, offset = (ds[n].values.astype(np.float64) for n in names)
    sat_id, scan = ds["sat_id"].values, ds["scan_position"].values
    usable = np.isfinite(lat + lon + zenith + offset) & (surface < MAX_SURFACE_HEIGHT)

    n_lev = xb_dict["t"].shape[0]
    temp_grid = xb_dict["t"].reshape(n_lev, -1).T.astype(np.float64)
    ln_p_grid = np.log(xb_dict["p"].reshape(n_lev, -1).T.astype(np.float64) / 100.0)

    departures, operators, errors = [], [], []
    for channel, (_, _, spread) in CHANNELS.items():
        tb = ds["tb"].sel(channel=channel).values.astype(np.float64)
        idx = np.flatnonzero(usable & (tb > VALID_TB[0]) & (tb < VALID_TB[1]))
        H2, inside = horizontal_matrix(lat[idx], lon[idx], lats_grid, lons_grid)
        H2, idx = H2[inside], idx[inside]
        if len(idx) == 0:
            continue

        weights = weighting_function(H2 @ ln_p_grid, channel, zenith[idx])
        departure = remove_bias(tb[idx] - np.sum(weights * (H2 @ temp_grid), axis=1), sat_id[idx], scan[idx])

        good_sats = reliable_satellites(departure, sat_id[idx])
        keep = np.flatnonzero(np.isin(sat_id[idx], good_sats) & (np.abs(departure) < GROSS_CHECK * spread))
        keep = keep[thin(lat[idx[keep]], lon[idx[keep]], offset[idx[keep]])]

        # Columns follow the (height, lat, lon) order of the state vector
        operators.append(sp.hstack([sp.diags(weights[keep, k]) @ H2[keep] for k in range(n_lev)], format="csr"))
        departures.append(departure[keep])
        errors.append(np.full(len(keep), ERROR_INFLATION * spread))

        rejected = sorted(set(np.unique(sat_id[idx]).tolist()) - {int(s) for s in good_sats})
        print(
            f"  -> AMSU-A channel {channel}: {len(keep):6d} of {len(idx)} radiances | y - H(x_b): "
            f"rms {np.sqrt(np.mean(departure[keep] ** 2)):.3f} K | noisy satellites rejected: {rejected or 'none'}"
        )

    if not operators:
        raise ValueError(f"No usable AMSU-A radiances in '{path}'.")
    return {"H": sp.vstack(operators, format="csr"), "d": np.concatenate(departures), "error": np.concatenate(errors)}
