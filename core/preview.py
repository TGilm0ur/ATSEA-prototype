"""Fast preview spectra for the search list (binned broadening). Downloads and the cross-section page use the exact model.

The preview uses a SEPARATE module instance of model_cK (loaded from the same file under another name) whose
apply_gaussian_broadening_vec is replaced by `binned_broadening`. The app's normal `model_cK` module is never modified,
so an exact build running at the same time (e.g. a download, which Streamlit runs on another thread) is unaffected.

Binned broadening: each line's intensity is split linearly between its two neighbouring grid points (5 cm-1), then the
whole grid is convolved once with the same area-normalised Gaussian (truncated at +/-8 sigma). This moves each line by at
most half a grid step (2.5 cm-1) against a 25 cm-1 FWHM: peak heights change by at most ~2% and band shapes look the
same (SIS preview vs exact > 0.999 on the molecules tested). The cost no longer depends on the Gaussian width.
"""
import importlib.util
import math
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def binned_broadening(freqs, weights, fwhm, wn_low, wn_high, grid, **_):
    """Same signature and grid as model_cK.apply_gaussian_broadening_vec; approximate (see module docstring)."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    x_grid = np.arange(wn_low, wn_high + grid, grid)
    n = len(x_grid)
    f = np.asarray(freqs, dtype=float)
    w = np.asarray(weights, dtype=float)
    pos = (f - wn_low) / grid
    i = np.floor(pos).astype(np.int64)
    a = pos - i                                         # fraction of the way to the next grid point
    sticks = np.zeros(n)
    for j, wj in ((i, w * (1.0 - a)), (i + 1, w * a)):
        ok = (j >= 0) & (j < n)
        sticks += np.bincount(j[ok], weights=wj[ok], minlength=n)
    half = int(math.ceil(8.0 * sigma / grid)) + 1
    kernel = np.exp(-0.5 * ((np.arange(-half, half + 1) * grid) / sigma) ** 2)
    y = np.convolve(sticks, kernel, mode='same')
    return x_grid, y * (1.0 / (sigma * math.sqrt(2.0 * math.pi)))


def _load_preview_model():
    spec = importlib.util.spec_from_file_location('model_cK_preview', os.path.join(_HERE, 'model_cK.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.apply_gaussian_broadening_vec = binned_broadening
    return mod


model_preview = _load_preview_model()
