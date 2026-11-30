# app/data

| File | What it is |
|---|---|
| `molecules_master.parquet` | **Copy** of `../data/molecules_master.parquet` (the project master table: one row per vibrational mode, keyed by canonical SMILES; see `../data/README.md`). Read by `core/model_cK.py` through `model_cK.Config(MOLECULES_CSV=...)` and by `core/spectra.py` for the molecule catalogue. |
| `stretch_index.parquet` | Built by `tools/build_index.py` from `molecules_master.parquet`: one row per stretching fundamental with its **scaled** band centre (the centre the model uses). The search page reads only this file. |

`core/model_cK.py` is a copy of `../model_cK.py` (`tests/test_core.py` checks the two files are identical). Since the
ExoMol analysis it has two changes, both also in `../model_cK.py`: `load_molecules` can read `.parquet`, and
`apply_gaussian_broadening_vec` evaluates each line's Gaussian only within +/-8 sigma (same spectra to ~1e-14, about 15x
faster for large molecules).

## Molecule names in the app
* The key of every molecule is its canonical SMILES (`molecule` column, e.g. `N` for ammonia, `[C-]#[O+]` for carbon monoxide).
* It is **shown** by its ExoMol name if it has one (`NH3`, `CO`), otherwise by its Hill formula (`CH4O`), always with the SMILES.
* The lookup box takes a formula (matched by element counts, any order) or a SMILES (canonicalised with RDKit 2025.09.1,
  the version that made the stored SMILES). Text that can mean several molecules (`CO`: carbon monoxide by formula, methanol
  by SMILES; `C5H8O`: 75 isomers) gives a list to choose from, ExoMol-referenced molecules first.
* Download file names: `{ExoMol name}_{T}K_modelCK.xsec`, or `{formula}_{SMILES}_{T}K_modelCK.xsec` with `\ / : * ? " < > |`
  replaced by `_`.

## stretch_index.parquet columns
`molecule` (SMILES key), `mol_class` (diatomic/polyatomic), `n_atoms`, `elements` (sorted, ';'-separated; both from the Hill
formula), `mode_idx`, `mode_type`, `band_type`, `degeneracy`, `raw_freq_cm` (harmonic, cm-1), `scaled_centre_cm` (band centre
after the 3-region frequency scaling, cm-1), `scaled_centre_um` (10^4 / cm-1), `intensity_kmmol`.

## What is in and out of the index (master of 2026-11-29: 14,644 molecules)
* 14,640 molecules and 106,545 stretching modes are indexed. Degenerate pairs appear once.
* Molecules excluded for missing data (sentinel values `-1` / `not_foundd` in a field the model needs): none.
* Stretching modes excluded as IR-inactive (intensity < 0.01 km/mol, `MIN_INTENSITY_KMMOL` in `tools/build_index.py`): 361.
  They would match a range but produce no visible band. (4 molecules have only such stretches and are not searchable,
  but can still be looked up.)
* Bends are never indexed: the search is by stretch fundamentals only.

## Refreshing after the master changes
From `app/`: `python tools/build_index.py` (copies the master in and rebuilds the index). If `../model_cK.py` changed,
copy it to `core/` as well.
