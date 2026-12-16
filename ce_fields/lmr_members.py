#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The 200 annualized LMR Seasonal tas members held locally, loaded one at a time
and optionally regridded (moved here from warmth_and_trends/instrumental_splice.py
on 2026-12-15, so that warmth_and_trends and paleo_xyt share one loader).
"""

import numpy as np
import xarray as xr

from .io import regrid_to

N_LMR_SEASONAL_MEMBERS = 200  # annualized LMR Seasonal tas members held locally (tas_ens0 ... tas_ens199),
                              # written by warmth_and_trends/scripts/fetch_lmr_seasonal_members_annual.py


def _annual_seasonal_member(path, period):
    """Annual (December-November) means of one LMR Seasonal tas file, labelled as in ce_fields:
    the seasonal time stamps sit on Jan (DJF), Apr, Jul, Oct, so grouping by calendar year
    gives Dec-Nov years."""
    da = xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))['tas']
    if 'ens_num' in da.dims:
        da = da.squeeze('ens_num', drop=True)
    da = da.sel(time=slice(f'{period[0]:04d}', f'{period[1]:04d}-12')).astype('float32')
    return da.groupby(da['time'].dt.year.rename('year')).mean('time')


def load_lmr_seasonal_members(target=None, period=(1000, 2000), n=N_LMR_SEASONAL_MEMBERS):
    """The first `n` locally held LMR Seasonal tas members (annual Dec-Nov means, as in
    ce_fields), regridded conservatively onto `target`'s grid (e.g. DCENT-I's 5 deg field) or,
    with target=None, on their native 2 deg grid. Loaded one member at a time to keep memory
    low. Returns a DataArray (year, member, lat, lon), ready for
    warmth_and_trends' `splice_field` with instrumental members. The stored annualization is checked against ce_fields' ensemble mean
    (via the quarterly mean file) and against the quarterly member 0 when that is on disk."""
    import pandas as pd
    from pathlib import Path
    from .data_config import DataConfig
    from .lmr import LMR
    mean_file = Path(DataConfig().get_file_path('lmr_seasonal_tas_mean'))
    annual_dir = mean_file.parent.parent / 'ensemble_members_annual'
    ref = LMR.from_version('seasonal').data.sel(year=slice(*period))
    chk = _annual_seasonal_member(mean_file, period)
    if not np.allclose(chk.values, ref.sel(year=chk.year).values, atol=1e-5):
        raise ValueError('annualization differs from ce_fields')
    quarterly0 = mean_file.parent.parent / 'ensemble_members' / 'tas_ens0.nc'

    def member(k):
        da = xr.open_dataset(annual_dir / f'tas_ens{k}.nc')['tas'].sel(year=slice(*period)).load()
        if k == 0 and quarterly0.exists():
            q = _annual_seasonal_member(quarterly0, period)
            if not np.allclose(da.values, q.sel(year=da.year).values, atol=1e-5):
                raise ValueError(f'{annual_dir.name}/tas_ens0.nc differs from the quarterly member')
        return da if target is None else regrid_to(da, target)

    members = [member(k) for k in range(n)]
    return xr.concat(members, dim=pd.Index(np.arange(n), name='member')).transpose('year', 'member', 'lat', 'lon')
