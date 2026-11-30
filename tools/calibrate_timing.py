#!/usr/bin/env python
"""Calibrate the search-page time estimate: time PREVIEW builds for a stratified sample of molecules at a few
temperatures and fit the power law   ln t = a + b ln(1 + cost)   with   cost = sum over bands of the number of
rotational levels the band needs, estimated from the rotational partition function:
    K-resolved (symmetric / near-symmetric / asymmetric tops):  T^1.5 / sqrt(A B C)
    linear and diatomic (J only):                               T / B
Writes data/timing_model.json (read by core/timing.py) and data/timing_samples.csv.

    python tools/calibrate_timing.py          (from app/; takes ~30 minutes)
    python tools/calibrate_timing.py --refit  (refit from data/timing_samples.csv without re-timing)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [APP, os.path.join(APP, 'core')]
import model_cK            # noqa: E402
import preview             # noqa: E402
import timing              # noqa: E402

MASTER = os.path.join(APP, 'data', 'molecules_master.parquet')
TEMPS = (300, 1100, 2300)
N_SAMPLE = 120


def fit(s):
    lx, ly = np.log(1.0 + s.cost.values), np.log(s.seconds.values)
    b, a = np.polyfit(lx, ly, 1)
    pred = np.exp(a + b * lx)
    ratio = pred / s.seconds.values
    out = {'form': 'seconds = exp(a + b * ln(1 + cost))', 'a': float(a), 'b': float(b), 'n_samples': int(len(s)),
           'r2_log': float(1 - ((ly - (a + b * lx)) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()),
           'ratio_pred_to_actual_p10_p50_p90': [float(np.percentile(ratio, q)) for q in (10, 50, 90)],
           'sum_pred_over_sum_actual_by_T': {int(T): float(pred[s['T'].values == T].sum() / s.seconds[s['T'] == T].sum())
                                             for T in sorted(s['T'].unique())},
           'temps': sorted(int(t) for t in s['T'].unique())}
    json.dump(out, open(os.path.join(APP, 'data', 'timing_model.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


def main():
    if '--refit' in sys.argv:
        return fit(pd.read_csv(os.path.join(APP, 'data', 'timing_samples.csv')))
    db = model_cK.load_molecules(MASTER)
    keys = []
    for k in sorted(db):              # leave out the few molecules the model refuses (e.g. inconsistent rotor type)
        try:
            model_cK.rotor_of(db[k])
        except ValueError:
            if db[k]['mol_class'] != 'diatomic':
                continue
        keys.append(k)
    feats = pd.DataFrame({'molecule': keys, 'cost300': [timing.molecule_cost(db[k], 300) for k in keys]})
    # stratify on cost so cheap and expensive molecules are both well covered
    feats['bin'] = pd.qcut(np.log10(feats.cost300 + 1), 12, labels=False, duplicates='drop')
    rng = np.random.default_rng(0)
    sample = feats.groupby('bin', group_keys=False).apply(
        lambda g: g.sample(min(len(g), N_SAMPLE // 12), random_state=int(rng.integers(1e9))))
    import spectra
    cfg = preview.model_preview.Config(MOLECULES_CSV=MASTER, WN_LOW=spectra.MODEL_GRID_CM[0],
                                       WN_HIGH=spectra.MODEL_GRID_CM[1])
    rows = []
    for i, k in enumerate(sample.molecule, 1):
        for T in TEMPS:
            t0 = time.perf_counter()
            preview.model_preview.build_spectrum(db[k], float(T), cfg)
            rows.append({'molecule': k, 'T': T, 'cost': timing.molecule_cost(db[k], T),
                         'seconds': time.perf_counter() - t0})
        if i % 10 == 0:
            print(f'  {i}/{len(sample)}', flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(APP, 'data', 'timing_samples.csv'), index=False)
    fit(s)


if __name__ == '__main__':
    main()
