"""Loading and filtering the pre-computed stretch index (no model runs)."""
import os

import pandas as pd
import streamlit as st

_HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(os.path.dirname(_HERE), 'data', 'stretch_index.parquet')
COLUMNS = ['molecule', 'label', 'smiles', 'exomol_name', 'mol_class', 'n_atoms', 'elements', 'n_matching_bands',
           'max_intensity']


@st.cache_resource(show_spinner=False)     # one shared, read-only copy (cache_data would copy it for every caller)
def load_index():
    return pd.read_parquet(INDEX)


@st.cache_data(show_spinner=False, max_entries=64)
def find_molecules(lo_cm, hi_cm, elements_required=None, n_atoms_range=None, mol_class=None, index=None,
                   only_elements=None, max_atoms=None):
    """Molecules with at least one stretch fundamental (scaled centre) inside [lo_cm, hi_cm].
    One row per molecule. `elements_required`: the molecule must contain ALL of them. `only_elements`: the molecule
    may contain NO other elements. `n_atoms_range`: (min, max) inclusive; `max_atoms`: at most this many atoms.
    Sorted by the strongest matching band (descending), then by molecule key (SMILES)."""
    idx = load_index() if index is None else index
    lo, hi = min(lo_cm, hi_cm), max(lo_cm, hi_cm)
    m = idx[(idx.scaled_centre_cm >= lo) & (idx.scaled_centre_cm <= hi)]
    if elements_required:
        req = set(elements_required)
        m = m[m.elements.map(lambda s: req <= set(s.split(';')))]
    if only_elements:
        allowed = set(only_elements)
        m = m[m.elements.map(lambda s: set(s.split(';')) <= allowed)]
    if max_atoms:
        m = m[m.n_atoms <= max_atoms]
    if n_atoms_range:
        m = m[(m.n_atoms >= n_atoms_range[0]) & (m.n_atoms <= n_atoms_range[1])]
    if mol_class and mol_class != 'all':
        m = m[m.mol_class == mol_class]
    if not len(m):
        return pd.DataFrame(columns=COLUMNS)
    out = (m.groupby('molecule', sort=False)
           .agg(mol_class=('mol_class', 'first'), n_atoms=('n_atoms', 'first'), elements=('elements', 'first'),
                n_matching_bands=('mode_idx', 'size'), max_intensity=('intensity_kmmol', 'max'))
           .reset_index())
    import spectra
    cat = spectra.load_catalogue()[['molecule', 'label', 'smiles', 'exomol_name']]
    out = out.merge(cat, on='molecule', how='left')
    out['n_atoms'] = out.n_atoms.astype(int)
    return out.sort_values(['max_intensity', 'molecule'], ascending=[False, True]).reset_index(drop=True)[COLUMNS]


def all_elements():
    """Every element that occurs in the index, sorted."""
    return sorted({e for s in load_index().elements.unique() for e in s.split(';')})


def estimate_seconds(molecules, T, per_page=5):
    """Estimated preview build time for a result list: (seconds for the first page, seconds for every page).
    From the rotational constants (core/timing.py); molecules whose preview is already stored count as 0."""
    import numpy as np
    import spectra
    import timing
    if len(molecules) == 0:
        return 0.0, 0.0
    cat = spectra.load_catalogue().set_index('molecule')
    c = cat.loc[list(molecules)]
    costs = [timing.cost_from_constants('linear' if cls == 'diatomic' else mt, a, b, cc, n, T)
             for cls, mt, a, b, cc, n in zip(c.mol_class, c.mol_type, c.rot_A, c.rot_B, c.rot_C, c.n_modes)]
    sec = timing.seconds(costs)
    done = np.array([spectra.has_preview(m, T) for m in molecules])
    sec[done] = 0.0
    return float(sec[:per_page].sum()), float(sec.sum())
