#!/usr/bin/env python3
"""
NNJA-AI Observation Downloader & NetCDF Exporter for GFS 3D-Var Pipeline
------------------------------------------------------------------------
Fetches ADPUPA conventional soundings and AMSU-A satellite radiances.
Reformats data for a Z-level DA system (state vector: t, td, u, v, p).
"""

import argparse
from datetime import datetime, timezone
import re
import numpy as np
import pandas as pd
import xarray as xr
from nnja_ai import DataCatalog

# Observation Error Standard Deviations (\sigma_o)
CONV_ERROR_DEFAULTS = {
    "t": 1.0,      # Temperature error (K)
    "td": 2.0,     # Dewpoint error (K)
    "u": 2.5,      # Zonal wind error (m/s)
    "v": 2.5,      # Meridional wind error (m/s)
    "p": 100.0,    # Pressure observation error (Pa)
}

# Geopotential (m^2/s^2) to geopotential height (m)
GRAVITY = 9.80665

# NCEP quality marks: 0-3 are usable, 4 and above are suspect or rejected
MAX_QUALITY_MARK = 3


def load_time_window(catalog: DataCatalog, dataset: str, target_dt: datetime, half_window_h: float) -> pd.DataFrame:
    """Loads reports with target - half_window <= time < target + half_window (may span two days)."""
    start = pd.Timestamp(target_dt) - pd.Timedelta(hours=half_window_h)
    end = pd.Timestamp(target_dt) + pd.Timedelta(hours=half_window_h)

    frames = []
    for day in pd.date_range(start.normalize(), end, freq="D", inclusive="left"):
        df = catalog[dataset].sel(time=day.strftime("%Y-%m-%d")).load_dataset(backend="pandas")
        times = pd.to_datetime(df["OBS_TIMESTAMP"], utc=True)
        frames.append(df[(times >= start) & (times < end)])

    df = pd.concat(frames, ignore_index=True)
    print(f"  -> {len(df)} reports from {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC.")
    return df


def extract_conv_obs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts wide ADPUPA mandatory-level columns into one row per observation.

    NNJA-AI names the columns <VARIABLE>_PRLC<level>, with the level in Pa. Heights come from the
    reported geopotential (GP10), so levels without one are skipped, as are levels below the station.
    """
    levels_pa = sorted({int(m.group(1)) for c in df.columns if (m := re.match(r"^GP10_PRLC(\d+)$", str(c)))})
    if not levels_pa:
        raise ValueError("No mandatory level columns (GP10_PRLC<Pa>) found.")

    def column(name, level):
        col = f"{name}_PRLC{level}"
        return df[col].to_numpy(dtype=np.float64) if col in df else np.full(len(df), np.nan)

    def checked(name, mark, level):
        """Column values with suspect or rejected reports set to NaN."""
        return np.where(column(mark, level) > MAX_QUALITY_MARK, np.nan, column(name, level))

    elevation = df["UASID.SELV"].to_numpy(dtype=np.float64) if "UASID.SELV" in df else np.full(len(df), np.nan)

    parts = []
    for level in levels_pa:
        height = checked("GP10", "QMGP", level) / GRAVITY
        height = np.where(height < elevation, np.nan, height)

        temp = checked("TMDB", "QMAT", level)
        # TMDP is the dewpoint temperature itself, not the dewpoint depression
        dewpoint = checked("TMDP", "QMDD", level)
        dewpoint = np.where(dewpoint > temp, np.nan, dewpoint)

        speed = checked("WSPD", "QMWN", level)
        direction = np.radians(checked("WDIR", "QMWN", level))

        values = {
            "t": temp,
            "td": dewpoint,
            "u": -speed * np.sin(direction),
            "v": -speed * np.cos(direction),
            "p": np.full(len(df), float(level)),
        }
        for var, vals in values.items():
            parts.append(pd.DataFrame({
                "variable": var,
                "observation_value": vals,
                "observation_error": CONV_ERROR_DEFAULTS[var],
                "latitude": df["LAT"].to_numpy(),
                "longitude": df["LON"].to_numpy(),
                "level": level / 100.0,
                "height": height,
            }))

    # The same report is often received more than once
    return pd.concat(parts, ignore_index=True).dropna().drop_duplicates(ignore_index=True)


def fetch_conv_adpupa(catalog: DataCatalog, target_dt: datetime, half_window_h: float) -> xr.Dataset:
    print(f"\n[1/2] Fetching conventional upper-air obs (NC002001) for {target_dt:%Y-%m-%d %H:%M} UTC...")
    obs = extract_conv_obs(load_time_window(catalog, "conv-adpupa-NC002001", target_dt, half_window_h))
    if obs.empty:
        raise ValueError("No valid conventional observations in the time window.")
    print(f"  -> Extracted {len(obs)} conventional observations: {obs['variable'].value_counts().to_dict()}")

    ds_out = xr.Dataset(
        {
            name: ("obs", obs[name].to_numpy(dtype=str if name == "variable" else np.float32))
            for name in obs.columns
        },
        attrs={"analysis_time": f"{target_dt:%Y-%m-%dT%H:%M:%SZ}", "half_window_hours": half_window_h},
    )
    ds_out["level"].attrs["units"] = "hPa"
    ds_out["height"].attrs.update(units="m", long_name="Reported geopotential height")
    return ds_out


def fetch_amsua(catalog: DataCatalog, target_dt: datetime, half_window_h: float) -> xr.Dataset:
    print(f"\n[2/2] Fetching AMSU-A radiances (NC021023) for {target_dt:%Y-%m-%d %H:%M} UTC...")
    df = load_time_window(catalog, "amsua-1bamua-NC021023", target_dt, half_window_h)
    if df.empty:
        raise ValueError("No AMSU-A radiances in the time window.")

    # BRITCSTC.CSTC_* are cold space corrections, not brightness temperatures
    tb = df[[f"BRITCSTC.TMBR_{ch:05d}" for ch in range(1, 16)]].to_numpy(dtype=np.float32)
    print(f"  -> Extracted {len(tb)} AMSU-A radiance profiles (15 channels).")

    offset_h = (pd.to_datetime(df["OBS_TIMESTAMP"], utc=True) - pd.Timestamp(target_dt)).dt.total_seconds() / 3600.0

    def field(values, dtype, **attrs):
        return ("obs_idx", np.asarray(values, dtype=dtype), attrs)

    return xr.Dataset(
        {
            "tb": (("obs_idx", "channel"), tb, {"units": "K", "long_name": "Brightness temperature"}),
            "sat_id": field(df["SAID"], np.int32, long_name="WMO satellite identifier"),
            "scan_position": field(df["FOVN"], np.int32, long_name="Field of view number, 1 to 30"),
            "zenith_angle": field(df["SAZA"], np.float32, units="degrees"),
            "surface_height": field(df["HOLS"], np.float32, units="m"),
            "time_offset": field(offset_h, np.float32, units="hours", long_name="Time from the analysis"),
        },
        coords={
            "latitude": field(df["LAT"], np.float32),
            "longitude": field(df["LON"], np.float32),
            "channel": np.arange(1, 16),
        },
        attrs={"analysis_time": f"{target_dt:%Y-%m-%dT%H:%M:%SZ}", "half_window_hours": half_window_h},
    )


def main():
    parser = argparse.ArgumentParser(description="Download NNJA-AI Observations with Errors for GFS 3D-Var")
    parser.add_argument("--datetime", type=str, default="2023-07-01T12:00:00")
    parser.add_argument("--half_window", type=float, default=3.0, help="Hours either side of --datetime to accept")
    parser.add_argument("--skip_amsua", action="store_true", help="Do not download AMSU-A radiances")
    parser.add_argument("--out_conv", type=str, default="conv_adpupa_NC002001.nc")
    parser.add_argument("--out_amsua", type=str, default="amsua_NC021023.nc")

    args = parser.parse_args()
    target_dt = datetime.fromisoformat(args.datetime).replace(tzinfo=timezone.utc)

    catalog = DataCatalog(mirror="gcp_brightband")

    conv_ds = fetch_conv_adpupa(catalog, target_dt, args.half_window)
    conv_ds.to_netcdf(args.out_conv)
    print(f"  -> Saved conventional observations to '{args.out_conv}'")

    if args.skip_amsua:
        return

    amsua_ds = fetch_amsua(catalog, target_dt, args.half_window)
    amsua_ds.to_netcdf(args.out_amsua)
    print(f"  -> Saved AMSU-A radiance observations to '{args.out_amsua}'\n")


if __name__ == "__main__":
    main()
