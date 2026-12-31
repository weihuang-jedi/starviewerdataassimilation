# StarViewer Data Assimilation

Experiments in atmospheric data assimilation (DA), from classical 3D-Var to a graph neural network. The repository has three parts:

1. **3D-Var prototypes on real observations.** Small, readable Python scripts that assimilate surface and radiosonde reports from the [NOAA-NASA Joint Archive](https://psl.noaa.gov/data/nnja_obs/) (NNJA), using Brightband's AI-ready version and the [`nnja-ai`](https://github.com/brightbandtech/nnja-ai) package.
2. **Background error covariance tools.** Estimates of the B matrix from forecast differences, analyses or an ensemble.
3. **AIDA, a neural network DA prototype.** A graph neural network on an icosahedral mesh that predicts the analysis increment, with differentiable satellite operators in its training loss.

This is research code. The forecast model that grew out of it is in [aiweathermodel](https://github.com/huangwei0123/aiweathermodel).

## Status

| Part | Observations | State |
|---|---|---|
| `test/` 3D-Var and sounding scripts | **Real** (NNJA-AI) | Run end to end; idealized background, small regional grid |
| `traditional/` global 3D-Var | **Real** (NNJA-AI radiosondes, AMSU-A) | Prototype; tested on one real case, results below |
| `bmatrix/` | Not applicable | Standalone tools; the 3D-Var scripts do not read their output yet |
| `aida/` neural network | **Synthetic** | Prototype; no assimilation skill is claimed |

## Real NNJA-AI data used here

| Observations | NNJA-AI dataset | Script | Use |
|---|---|---|---|
| Surface stations | `conv-adpsfc-NC000001` | `test/3dvar_spatial.py` | Assimilated |
| Radiosondes | `conv-adpupa-NC002001` | `test/da_sounding.py`, `test/3dvar_spatial_vertical.py`, `traditional/` | Assimilated |
| **AMSU-A satellite radiances** (15 channels) | `amsua-1bamua-NC021023` | `traditional/` | Assimilated (channels 6 to 8), experimental: does not improve the analysis yet |
| **ATMS satellite radiances** | `atms-atms-NC021203` | `test/check-atms.py` | Downloaded only; the script does not extract the radiances yet |

The satellite operators in `aida/` have only been used with synthetic radiances so far.

## Quick start: 3D-Var on real observations

This needs only [`uv`](https://docs.astral.sh/uv/) and an internet connection. It downloads one day of data from a public bucket, with no account needed.

```bash
git clone https://github.com/weihuang-jedi/starviewerdataassimilation.git
cd starviewerdataassimilation

RUN="uv run --no-project --python 3.12 --exclude-newer 2025-08-15 \
  --with nnja-ai[complete] --with scipy --with matplotlib --with netcdf4 --with xarray"

# One radiosonde profile, optimal interpolation in the vertical
$RUN python test/da_sounding.py

# Surface temperature, 2D 3D-Var
$RUN python test/3dvar_spatial.py

# Radiosonde temperature, 3D 3D-Var, NetCDF output
$RUN python test/3dvar_spatial_vertical.py --time 2021-01-01 --output 3dvar_analysis_output.nc
```

`--exclude-newer` pins the packages to August 2025. With the newest packages (December 2026), `nnja-ai` 1.0.0 stops with an error about a missing `OBS_DATE` field.

## The 3D-Var method

The scripts minimize the usual incremental cost function in a preconditioned control variable `v`, where the increment is `dx = L v` and `B = L L^T`:

```
J(v) = 1/2 v^T v + 1/2 (d - H L v)^T R^-1 (d - H L v),    d = y - H(x_b)
```

| | `test/3dvar_spatial.py` | `test/3dvar_spatial_vertical.py` | `traditional/run_gfs_3dvar_pipeline.py` |
|---|---|---|---|
| Domain | Regional, surface | Regional, 5 pressure levels | Global, 32 height levels |
| Variables | T | T | p, T, u, v, q |
| Background | Idealized | Standard atmosphere | GFS 6 h forecast |
| Observations | Surface stations | Radiosondes | Radiosondes, optional AMSU-A |
| B matrix | Gaussian with Gaspari-Cohn localization | Horizontal and vertical parts combined by Kronecker product | Fixed variances with Gaussian correlations |
| Quality control | Valid-value filter | Innovation check (5 sigma) | Reported quality marks and domain filter |
| Minimizer | L-BFGS-B | L-BFGS-B | L-BFGS-B |

To run the global case, make a GFS background with `data/utils/interpolate_to_heights.py`, then:

```bash
cd traditional
python fetch_nnja_obs.py --datetime 2023-07-01T12:00:00 --skip_amsua
python run_gfs_3dvar_pipeline.py \
  --bg ../data/regular_grid/gfs.20230701.t06z.1p00.f006.nc \
  --conv conv_adpupa_NC002001.nc \
  --output gfs.20230701.t12z.1p00.anal.nc
```

Observations within 3 hours of the analysis time are used (`--half_window` changes this). Each one is placed at its reported geopotential height and interpolated from the eight surrounding grid points.

**Check on one real case** (2023-07-01 12 UTC, 1-degree GFS background). A random 20% of the radiosonde stations were held back, and the analysis was compared with them. This is a single case, not a measure of general skill.

| RMS difference from held-back stations | Background | Analysis |
|---|---|---|
| Temperature (K) | 1.66 | 1.47 |
| Pressure (Pa) | 107 | 82 |
| Zonal wind (m/s) | 2.91 | 2.83 |
| Meridional wind (m/s) | 2.84 | 2.86 |
| Specific humidity (g/kg) | 0.81 | 0.77 |

The analysis is further from the GFS analysis than the background is, which is expected of a system with one observation type and an untuned B matrix.

### AMSU-A radiances (experimental)

Leave out `--skip_amsua` in the first command and add `--amsua amsua_NC021023.nc` to the second. `traditional/amsua.py` then:

1. simulates channels 6, 7 and 8 as a weighted mean of the temperature profile, with weights fitted to real radiances from another day (2023-06-28);
2. removes the median bias of each satellite and scan position;
3. rejects failed channels by their noise, such as channel 8 on NOAA-19;
4. thins the data to one radiance per channel in each box of about 220 km.

**It does not improve the analysis yet.** RMS temperature difference from held-back radiosonde stations (K):

| Case | Background | Radiosondes only | Radiosondes and AMSU-A |
|---|---|---|---|
| 2023-07-01 12 UTC | 1.66 | 1.47 | 1.51 |
| 2023-07-08 12 UTC | 1.61 | 1.44 | 1.47 |

After bias correction, the satellite departures (about 0.4 K) are almost unrelated to those of nearby radiosondes: correlations are near 0 for channels 6 and 7, and 0.11 to 0.15 for channel 8. This points to the simplified operator as the main error. The next step is a real radiative transfer model.

Run the tests with `pytest traditional`.

## Background error covariance

| Script | Method |
|---|---|
| `bmatrix/generate_bmatrix_nmc.py` | NMC method: 48 h minus 24 h forecasts valid at the same time |
| `bmatrix/generate_bmatrix_from_analyses.py` | Time anomalies of 6-hourly analyses |
| `bmatrix/estimate_bmatrix_from_ensemble.py` | Spread across a set of files |

## AIDA: the neural network prototype

The network takes a background state, gridded observations with a mask, and static fields. It returns an increment:

```
x_a = x_b + GNN(x_b, observations, mask, static fields)
```

- **State:** `[ln T, u, v, w, q, ln rho, ln p]`. Logarithms keep temperature, density and pressure positive and make the ideal gas law linear.
- **Grid:** M6 icosahedral mesh, 40,962 nodes and 32 terrain-following levels. It has no pole singularity.
- **Network:** 4 message-passing layers with 128 hidden channels and learned edge features.
- **Loss:** state error, observation misfits, and soft physical penalties such as pressure smoothness, lapse rate and boundary-layer drag.
- **Satellite operators:** differentiable PyTorch operators turn a temperature profile into brightness temperatures, using a weighting function for each channel. AMSU-A and IASI are switched on in the default configuration. HMS, ATMS, CrIS, SEVIRI, GOES and Himawari are written but have zero weight. They are simplified and do not replace CRTM or RTTOV.

### What it does not show yet

- **The observations are synthetic.** `data/utils/fetch_all_nnja_data.py` downloads NOAA GDAS files but does not decode them. It writes random values around climatological profiles.
- **The training target is a copy of the background**, so the network is rewarded for changing nothing except where the synthetic observations and penalties pull on it.

For both reasons, the scores in `aida/docs/` and in older slides are not evidence of assimilation skill and should not be compared with other systems.

### Running it

The job scripts were written for NOAA HPC. Change the paths in `svg.env` and the paths, account and partition in each script first.

```bash
# Mesh
cd graph
python build_icosahedral_mesh.py -k 6 -o graph-grid
python append_static_to_icosahedral.py -m graph-grid/global_icosahedral_mesh_m6.nc -e <ETOPO_2022 file>

# GFS data, then the Zarr store
cd ../data
bash get_data.sh
sbatch pack-data.sh
sbatch download.slurm        # synthetic observations

# Train, then produce an analysis
cd ../aida
sbatch training.slurm
sbatch runaida.slurm         # add --obs_dir in the script to pass observations
```

## Known issues

In `traditional/`:

- There is no check against the background, so a few observations with very large departures (up to 36 times their assumed error) are still assimilated.
- Background and observation errors are fixed values that have not been tuned, and each variable is analyzed separately, with no wind-pressure balance.

In `test/3dvar_spatial_vertical.py`:

- Levels are matched by partial name, so some reports get the wrong level (100 hPa is read as 1000 hPa, and 250 hPa as 500 hPa). The innovation check removes many of them, but not reliably.
- If no observations load, the script prints a warning and continues with synthetic ones.

## Next steps

1. Add a background check and balance constraints to `traditional/`, and test more cases.
2. Feed AIDA the real NNJA-AI observations.
3. Train AIDA on a 6 h forecast as background and the analysis as target.
4. Replace the simplified AMSU-A operator with a radiative transfer model such as RTTOV or CRTM, then add ATMS. Use the estimated B matrix in the 3D-Var.
5. Verify against independent observations, with 3D-Var as the baseline.

## Repository layout

| Path | Contents |
|---|---|
| `test/` | 3D-Var, optimal interpolation and data-access examples on NNJA-AI |
| `traditional/` | Global 3D-Var with a GFS background |
| `bmatrix/` | Background error covariance estimation |
| `aida/` | Neural network, satellite operators, training, analysis, plots |
| `data/` | GFS download, interpolation, Zarr packing, synthetic observations |
| `graph/` | Icosahedral mesh construction |

## Author

Wei Huang ([@weihuang-jedi](https://github.com/weihuang-jedi), [@huangwei0123](https://github.com/huangwei0123))
