#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for lmr4dvar on synthetic data (no files needed)."""

import numpy as np
import xarray as xr

from ce_fields.lmr4dvar import CE, _ocean_mean, realizations, recentre


def field(dims, shape):
    rng = np.random.default_rng(0)
    coords = {'year': np.arange(1900, 1900 + shape[dims.index('year')])}
    if 'model' in dims:
        coords['model'] = ['A', 'B']
    if 'member' in dims:
        coords['member'] = np.arange(shape[dims.index('member')])
    return xr.DataArray(rng.normal(size=shape), dims=dims, coords=coords)


def test_ce_is_two_millennia():
    assert CE == (1, 2000)


def test_recentre_zeroes_reference_mean_per_prior():
    da = field(('model', 'year'), (2, 100)) + xr.DataArray([5.0, -3.0], dims='model')
    out = recentre(da, (1951, 1980))
    np.testing.assert_allclose(out.sel(year=slice(1951, 1980)).mean('year'), 0, atol=1e-12)
    assert recentre(da, None) is da


def test_realizations_priors_then_members():
    labels = [k for k, x in realizations(field(('model', 'year'), (2, 10)))]
    assert labels == ['A', 'B']
    out = list(realizations(field(('model', 'member', 'year'), (2, 3, 10))))
    assert len(out) == 6 and out[0][0] == 'A / 0' and out[0][1].dims == ('year',)
    assert [k for k, _ in realizations(field(('year',), (10,)))] == ['LMR-4Dvar_2026']


def test_ocean_mean_ignores_nan_and_zero_land():
    lat, lon = np.array([-30.0, 30.0]), np.array([0.0, 90.0])
    v = np.ones((20, 2, 2))
    v[:, 0, 0] = np.nan          # SST land
    v[:, 1, 1] = 0.0             # OHC land
    d = xr.DataArray(v, dims=('year', 'lat', 'lon'), coords={'year': np.arange(20), 'lat': lat, 'lon': lon})
    np.testing.assert_allclose(_ocean_mean(d), 1.0)
