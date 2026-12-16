#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LMR-4Dvar_2026, the NG04 hero reconstruction (decided 2026-12-05): Common Era
annual caches and loaders shared by warmth_and_trends and paleo_xyt (moved here
from warmth_and_trends/lmr4dvar.py on 2026-12-15).

LMR-4Dvar_2026 is the preliminary LMR4D-Var v0.1 (Meng et al., 2026,
P2k_BH_T12k configuration), registered in ce_fields as version '4Dvar_2026'.
The public files hold one mean reconstruction per LIM prior model (CCSM4,
CESM-LME, MPI-ESM-P, MPI-ESM1-2-LR, MRI-ESM2-0) on a 2 deg grid, quarterly,
-500 to 2000. The spread across priors measures sensitivity to the prior, not
posterior uncertainty; the 5 x 20 Monte Carlo members have been requested.
Analyses therefore run once per prior along the `model` dimension and never
average across priors. Code written against `REALIZATION_DIMS` will take the
members (an extra `member` dimension) when they arrive.

Choices:

* period: the Common Era only, CE = (1, 2000) (astronomical years). Results
  before 1 CE are not trusted, and 2000 years make a neat analysis period. The
  cache is cut to CE, so nothing downstream can use earlier years by accident.
* annual means: December-November, as ce_fields annualizes quarterly LMR
  (quarters stamped Jan = DJF, Apr, Jul, Oct).
* anomalies: each prior comes with its own anomaly reference. The cache keeps
  the values as delivered; the loaders re-centre every grid cell (and GMST) of
  every prior on REF = 1951-1980 by default, the reference of the FH24 and DOF
  work.
* 5 deg: `load_tas(grid='5deg')` regrids conservatively onto the grid of
  DCENT-I 1.1.0.0 (`ce_fields.io.regrid_to`), as for LMR Seasonal members.

Usage:
    python -m ce_fields.lmr4dvar     # builds the caches (reads ~5 GB of quarterly tas once)

Created on Sat Dec 5 2026
@author: Julien Emile-Geay with Claude AI assistance
"""

from pathlib import Path

import numpy as np
import xarray as xr

VERSION = '4Dvar_2026'
LABEL = 'LMR-4Dvar_2026'
CE = (1, 2000)
REF = (1951, 1980)
PRIORS = ['CCSM4', 'CESM-LME', 'MPI-ESM-P', 'MPI-ESM1-2-LR', 'MRI-ESM2-0']
PRIOR_COLORS = dict(zip(PRIORS, ['#1b9e77', '#7570b3', '#e7298a', '#66a61e', '#a6761d']))
REALIZATION_DIMS = ('model', 'member')   # priors now; MC members once delivered
OCEAN_VARS = {'sst': 'sst', 'ohc300': 'ohc300', 'ohc300_2000': 'ohc300_2000'}
GRID_5DEG = ('dcent_i', '1.1.0.0')    # product and explicit version whose grid load_tas(grid='5deg') uses


def cache_dir():
    """Next to the delivered files: <lmr_data>/LMR4Dvar/annual_CE/."""
    from .data_config import DataConfig
    tas_glob = Path(DataConfig().get_file_path('lmr_4dvar_2026_tas_mean'))
    return tas_glob.parent.parent.parent / 'annual_CE'


def color():
    """The ce_fields plot color of LMR-4Dvar_2026."""
    from .data_config import DataConfig
    return DataConfig().get_plot_color('lmr_4dvar_2026')


def _attrs(**extra):
    return {'source': f'ce_fields LMR.from_version({VERSION!r}, annualize=True), Dec-Nov means',
            'period': f'{CE[0]}-{CE[1]} (astronomical years)',
            'anomaly_reference': 'as delivered, one per prior model',
            'created_by': 'warmth_and_trends/lmr4dvar.py (now ce_fields.lmr4dvar)', **extra}


def _ocean_mean(d):
    """Cos-lat mean over ocean cells: land is 0 in the OHC fields and NaN in SST."""
    first = d.isel(year=slice(0, 20))
    ocean = (first.notnull() & (first != 0)).any('year')
    w = np.cos(np.deg2rad(d['lat'])) * ocean
    return (d.fillna(0) * w).sum(['lat', 'lon']) / w.sum(['lat', 'lon'])


def build_cache(overwrite=False):
    """Write the Common Era annual caches:

    tas_annual_CE.nc       (model, year, lat, lon) float32, 2 deg
    gmst_annual_CE.nc      (model, year), cos-lat mean of tas, as ce_fields' 'gmst'
    gmst_quarterly_CE.nc   (model, time), the same per quarter (DJF, MAM, JJA, SON), time in
                           decimal years as ce_fields gives it, `season` and `year` coordinates
    ocean_annual_CE.nc     (model, year) ocean means of sst, ohc300, ohc300_2000
    """
    from .lmr import LMR
    out = cache_dir()
    out.mkdir(exist_ok=True)

    f = out / 'tas_annual_CE.nc'
    if overwrite or not f.exists():
        d = LMR.from_version(VERSION, variable='tas', annualize=True).data.sel(year=slice(*CE))
        d = d.astype('float32').load()
        d.name = 'tas'
        d.attrs = {**d.attrs, **_attrs()}
        d.to_netcdf(f, encoding={'tas': {'zlib': True, 'complevel': 1}})
        print(f'wrote {f} {dict(d.sizes)}')

    f = out / 'gmst_annual_CE.nc'
    if overwrite or not f.exists():
        tas = xr.open_dataarray(out / 'tas_annual_CE.nc')
        g = tas.weighted(np.cos(np.deg2rad(tas['lat']))).mean(['lat', 'lon']).astype('float64').load()
        g.name = 'gmst'
        g.attrs = _attrs(long_name='Global mean surface temperature anomaly (cos-lat weighted tas)',
                         units='degC')
        g.to_netcdf(f)
        print(f'wrote {f} {dict(g.sizes)}')

    f = out / 'gmst_quarterly_CE.nc'
    if overwrite or not f.exists():
        q = LMR.from_version(VERSION, variable='gmst', annualize=False).data
        yr = np.floor(q['time'].values).astype(int)
        q = q.assign_coords(year=('time', yr)).isel(time=(yr >= CE[0]) & (yr <= CE[1])).load()
        q.name = 'gmst'
        q.attrs = _attrs(long_name='Quarterly global mean surface temperature anomaly (cos-lat weighted tas)',
                         units='degC', note='DJF of year y holds Dec y-1 to Feb y')
        q.to_netcdf(f)
        print(f'wrote {f} {dict(q.sizes)}')

    f = out / 'ocean_annual_CE.nc'
    if overwrite or not f.exists():
        ds = xr.Dataset({name: _ocean_mean(LMR.from_version(VERSION, variable=var, annualize=True)
                                           .data.sel(year=slice(*CE))).load()
                         for name, var in OCEAN_VARS.items()})
        ds.attrs = _attrs(note='cos-lat means over ocean cells (cells non-NaN and nonzero in the first 20 years)')
        ds.to_netcdf(f)
        print(f'wrote {f} {dict(ds.sizes)}')


def _open(name):
    f = cache_dir() / name
    if not f.exists():
        raise FileNotFoundError(f'{f} missing: run `python -m ce_fields.lmr4dvar` to build the caches')
    return f


def recentre(da, ref=REF):
    """Subtract each prior's (and each grid cell's) mean over `ref`."""
    if ref is None:
        return da
    out = da - da.sel(year=slice(*ref)).mean('year')
    out.attrs = {**da.attrs, 'anomaly_reference': f'{ref[0]}-{ref[1]}, per prior and grid cell'}
    return out


def load_gmst(ref=REF):
    """Annual GMST (model, year), Common Era, re-centred on `ref` (None: as delivered)."""
    return recentre(xr.open_dataarray(_open('gmst_annual_CE.nc')).load(), ref)


def load_gmst_quarterly(ref=REF):
    """Quarterly GMST (model, time), Common Era, with `season` and `year` coordinates; each
    season re-centred on its own `ref` mean (None: as delivered)."""
    q = xr.open_dataarray(_open('gmst_quarterly_CE.nc')).load()
    if ref is None:
        return q
    inref = (q['year'] >= ref[0]) & (q['year'] <= ref[1])
    clim = q.where(inref).groupby('season').mean('time')
    out = q.groupby('season') - clim
    out.attrs = {**q.attrs, 'anomaly_reference': f'{ref[0]}-{ref[1]}, per prior and season'}
    return out.drop_vars('season', errors='ignore').assign_coords(season=q['season'])


def load_tas(ref=REF, grid='2deg', period=CE, lazy=False):
    """Annual tas field (model, year, lat, lon), Common Era, re-centred on `ref`.

    grid='5deg' regrids conservatively onto DCENT-I's 5 deg grid (as LMR Seasonal
    members are for the FH24 and local-moment work); `period` subsets the years."""
    da = xr.open_dataarray(_open('tas_annual_CE.nc'), chunks={'model': 1} if lazy else None)
    if not lazy:
        da = da.load()
    da = recentre(da, ref).sel(year=slice(*period))
    if grid == '5deg':
        from .instrumental import Instrumental
        from .io import regrid_to
        target = Instrumental.field(*GRID_5DEG).data.isel(year=0)
        da = regrid_to(da, target).astype('float32')
    elif grid != '2deg':
        raise ValueError(f"grid must be '2deg' or '5deg', got {grid!r}")
    return da


def load_ocean(ref=REF):
    """Annual ocean means (model, year) of sst, ohc300 (0-300 m) and ohc300_2000 (300-2000 m, J m-2)."""
    ds = xr.open_dataset(_open('ocean_annual_CE.nc')).load()
    return ds if ref is None else ds - ds.sel(year=slice(*ref)).mean('year')


def realizations(da):
    """Iterate over (label, DataArray) for every realization of `da`: each prior now,
    each (prior, member) once Monte Carlo members are delivered."""
    dims = [d for d in REALIZATION_DIMS if d in da.dims]
    if not dims:
        yield LABEL, da
        return
    stacked = da.stack(_r=dims)
    for i in range(stacked.sizes['_r']):
        key = stacked['_r'].values[i]
        label = key if isinstance(key, str) else ' / '.join(map(str, np.atleast_1d(key)))
        yield label, stacked.isel(_r=i).drop_vars(['_r', *dims])


if __name__ == '__main__':
    build_cache()
