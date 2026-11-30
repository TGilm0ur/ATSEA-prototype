#!/usr/bin/env python
"""Refresh the app's data from the project master table and build the search index.

    python tools/build_index.py          (from app/)

1. Copies ../data/molecules_master.parquet to data/molecules_master.parquet (the app stays self-contained).
2. Builds data/stretch_index.parquet: one row per stretch fundamental with its SCALED band centre (the centre
   model_cK uses for the band), so the search page needs no model runs.
Exclusions (printed, and summarised in data/README.md):
  * molecules with a sentinel value (-1 / 'not_foundd') in a field the model needs;
  * stretch modes with intensity < MIN_INTENSITY_KMMOL (IR-inactive: they would match a range but show no band).
"""
import os
import shutil
import sys

import pandas as pd

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(APP, 'core'))
import model_cK                           # noqa: E402  (the app's own copy)
from formula import parse_formula         # noqa: E402

MIN_INTENSITY_KMMOL = 0.01
SOURCE = os.path.join(APP, '..', 'data', 'molecules_master.parquet')
MASTER = os.path.join(APP, 'data', 'molecules_master.parquet')
OUT = os.path.join(APP, 'data', 'stretch_index.parquet')
NUMERIC_NEEDED = ['rot_A', 'rot_B', 'rot_C', 'B_eff', 'raw_freq', 'intensity', 'mu']
STRING_NEEDED = ['mol_type', 'mode_type', 'band_type']
SENT_NUM, SENT_STR = -1, 'not_foundd'


def build(copy=True):
    if copy:
        shutil.copy2(SOURCE, MASTER)
    df = pd.read_parquet(MASTER)
    cfg = model_cK.Config(MOLECULES_CSV=MASTER)
    db = model_cK.load_molecules(MASTER)
    bad = pd.Series(False, index=df.index)
    for c in NUMERIC_NEEDED:
        bad |= (df[c] == SENT_NUM) | df[c].isna()
    for c in STRING_NEEDED:
        bad |= (df[c].astype(str) == SENT_STR) | df[c].isna()
    bad_mols = sorted(df.molecule[bad].unique())
    first = df.drop_duplicates('molecule').set_index('molecule')
    rows, excluded = [], []
    for mol in sorted(db):
        if mol in bad_mols:
            continue
        rec = db[mol]
        counts = parse_formula(first.at[mol, 'formula'])
        for mode in rec['modes']:
            if mode['mode_type'] != 'stretch':
                continue
            if mode['intensity'] < MIN_INTENSITY_KMMOL:
                excluded.append((mol, mode['idx'], mode['intensity'], mode['raw_freq']))
                continue
            cat = model_cK.band_category(rec, mode)
            centre = model_cK.scale_frequency(mode['raw_freq'], cfg, cat)
            rows.append({'molecule': mol, 'mol_class': rec['mol_class'], 'n_atoms': sum(counts.values()),
                         'elements': ';'.join(sorted(counts)), 'mode_idx': mode['idx'], 'mode_type': mode['mode_type'],
                         'band_type': mode['band_type'], 'degeneracy': mode['degeneracy'],
                         'raw_freq_cm': mode['raw_freq'], 'scaled_centre_cm': centre,
                         'scaled_centre_um': 1e4 / centre, 'intensity_kmmol': mode['intensity']})
    idx = pd.DataFrame(rows)
    idx.to_parquet(OUT, index=False)
    return idx, excluded, bad_mols


if __name__ == '__main__':
    idx, excluded, bad = build()
    print(f'copied {SOURCE} -> {MASTER}')
    print(f'indexed {idx.molecule.nunique()} molecules, {len(idx)} stretch modes -> {OUT}')
    print(f'molecules excluded for sentinel values: {bad if bad else "none"}')
    print(f'stretch modes excluded (intensity < {MIN_INTENSITY_KMMOL} km/mol): {len(excluded)}')
    for m, i, inten, w in excluded[:30]:
        print(f'  {m} mode {i}: raw {w:.1f} cm-1, intensity {inten:g} km/mol')
    if len(excluded) > 30:
        print(f'  ... and {len(excluded) - 30} more')
