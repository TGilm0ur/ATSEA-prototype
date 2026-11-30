"""Estimated build time of preview spectra, for the search box's time estimate (no model runs).

cost(molecule, T) = sum over its bands of the number of rotational levels the band needs, estimated from the
rotational partition function: T^1.5 / sqrt(A B C) for K-resolved tops, T / B for linear molecules and diatomics.
Seconds = exp(a + b ln(1 + cost)), with a and b fitted by tools/calibrate_timing.py (data/timing_model.json).
A rough guide: the fit's typical error is a factor of ~2 for one molecule, much less for the sum over a list.
"""
import json
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_JSON = os.path.join(os.path.dirname(_HERE), 'data', 'timing_model.json')
K_TYPES = ('symmetric_top', 'asymmetric_top')


def cost_from_constants(mol_type, A, B, C, n_bands, T):
    """Rotational-level count proxy for one molecule (all its bands)."""
    if mol_type in K_TYPES and A > 0 and B > 0 and C > 0:
        per_band = T ** 1.5 / math.sqrt(A * B * C)
    elif B > 0:
        per_band = T / B
    else:
        per_band = 0.0
    return n_bands * per_band


def molecule_cost(rec, T):
    """Cost of one molecule record, counting only the bands the app's model grid keeps."""
    import spectra
    A, B, C = rec['rot_constants']
    mol_type = 'linear' if rec['mol_class'] == 'diatomic' else rec['mol_type']
    n = spectra.bands_in_grid([m['raw_freq'] for m in rec['modes']], rec['mol_class'],
                              [m['mode_type'] for m in rec['modes']])
    return cost_from_constants(mol_type, A, B, C, n, T)


def load_model():
    try:
        with open(MODEL_JSON) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def seconds(costs, model=None):
    """Estimated seconds for each cost (array-like) -> numpy array."""
    import numpy as np
    m = model or load_model() or {'a': -2.0, 'b': 0.25}
    return np.exp(m['a'] + m['b'] * np.log1p(np.asarray(costs, dtype=float)))
