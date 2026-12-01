"""Cached wrappers around model_cK: build a spectrum, convert units, and produce the .xsec bytes.

Units (checked from model_cK): every band is rescaled so that  sum(y) * grid  =  intensity[km/mol] * 1.6605e-19,
i.e. the band's integrated cross section in cm molecule^-1 when x is in cm^-1, so y is a cross section in
cm^2 molecule^-1.
"""
import os
import re
import sys
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import model_cK  # noqa: E402  (the app's own copy of the model)

APP_DIR = os.path.dirname(_HERE)
MOLECULES_CSV = os.path.join(APP_DIR, 'data', 'molecules_master.parquet')   # the master table (keyed by SMILES)
VALIDATED_T = (300, 2300)
VALIDATED_CM = (1500, 4000)     # wavenumber range (cm⁻¹) the model has been validated over; output is limited to it
# The app runs the model on a 500-5000 cm⁻¹ grid (the research model's default is 100-10000). Bands whose centre lies
# outside it are skipped (saving build time); they reach the validated window only in far, negligible wings.
# A band partly off the grid keeps its full-grid values (model_cK.normalise_band_area scales by its line total).
MODEL_GRID_CM = (500.0, 5000.0)


def make_config():
    """model_cK defaults with the data path set explicitly (the copied module looks for data/ next to itself)."""
    return model_cK.Config(MOLECULES_CSV=MOLECULES_CSV, WN_LOW=MODEL_GRID_CM[0], WN_HIGH=MODEL_GRID_CM[1])


def bands_in_grid(raw_freqs, mol_class, mode_types):
    """How many of a molecule's bands the app's model grid keeps (scaled centre inside MODEL_GRID_CM)."""
    cfg = make_config()
    n = 0
    for f, mt in zip(raw_freqs, mode_types):
        cat = ('diatomic_stretch' if mol_class == 'diatomic'
               else 'polyatomic_stretch' if mt == 'stretch' else 'polyatomic_bend')
        n += MODEL_GRID_CM[0] <= model_cK.scale_frequency(float(f), cfg, cat) <= MODEL_GRID_CM[1]
    return n


# ---- molecule database: loaded once per server, in a background thread started by preload_db() as soon as the app
# ---- first runs (the start page doesn't need it), so it is usually ready before the first search or lookup.
_db = None
_db_lock = threading.Lock()
_db_preload_started = False

# the master-table columns model_cK.load_molecules reads (the others, e.g. sources and hashes, are not needed)
_MODE_COLS = ['mode_idx', 'raw_freq', 'intensity', 'TX', 'TY', 'TZ', 'mode_type', 'band_type', 'has_Q', 'degeneracy',
              'mu']
_MOL_COLS = ['mol_class', 'point_group', 'mol_type', 'rot_A', 'rot_B', 'rot_C', 'B_eff']


def read_master(columns):
    """Columns of the master table, with the text columns read as categories: each distinct text is stored once,
    instead of once per row (as Python strings, ~400,000 rows of them take a few hundred MB)."""
    import pyarrow.parquet as pq
    schema = pq.read_schema(MOLECULES_CSV)
    text = [c for c in columns if str(schema.field(c).type) in ('string', 'large_string')]
    return pq.read_table(MOLECULES_CSV, columns=columns, read_dictionary=text).to_pandas()


def _plain(values):
    """Category values -> plain Python objects (str for text), as model_cK.load_molecules gives them."""
    return [v.item() if isinstance(v, np.generic) else v for v in values]


class LeanDB:
    """The molecule database in little memory: only the columns the model needs, as compact arrays grouped by
    molecule (text as category codes). db[molecule] builds that molecule's record on request, exactly as
    model_cK.load_molecules would (tests/test_core.py checks this). The full {molecule: record} dict that
    load_molecules builds takes a few hundred MB more."""

    def __init__(self, path):
        df = read_master(['molecule'] + _MODE_COLS + _MOL_COLS)
        codes = df.molecule.cat.codes.to_numpy()
        order = np.argsort(codes, kind='stable')                 # group each molecule's rows, keeping the file's order
        df = df.iloc[order].reset_index(drop=True)
        codes = codes[order]
        starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        ends = np.r_[starts[1:], len(codes)]
        names = df.molecule.cat.categories
        self._rows = dict(sorted((str(names[codes[s]]), (int(s), int(e))) for s, e in zip(starts, ends)))
        self._col = {}
        for c in _MODE_COLS:              # per mode: numbers as arrays, text as (codes, distinct values)
            col = df[c]
            self._col[c] = ((col.cat.codes.to_numpy(), _plain(col.cat.categories)) if col.dtype == 'category'
                            else col.to_numpy())
        for c in _MOL_COLS:               # per molecule: only the first row's value is used
            self._col[c] = _plain(df[c].iloc[starts].tolist())
        self._mol_pos = {name: i for i, name in enumerate(str(names[codes[s]]) for s in starts)}

    def _mode_value(self, c, i):
        v = self._col[c]
        return v[1][v[0][i]] if isinstance(v, tuple) else v[i]

    def __contains__(self, molecule):
        return molecule in self._rows

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, molecule):
        s, e = self._rows[molecule]
        g = self._mode_value
        modes = [{
            'idx': int(g('mode_idx', i)),
            'raw_freq': float(g('raw_freq', i)),
            'intensity': float(g('intensity', i)),
            'TX': float(g('TX', i)), 'TY': float(g('TY', i)), 'TZ': float(g('TZ', i)),
            'mode_type': g('mode_type', i),
            'band_type': g('band_type', i),
            'has_Q': bool(g('has_Q', i)),
            'degeneracy': int(g('degeneracy', i)),
            'mu': float(g('mu', i)),
        } for i in range(s, e)]
        k = self._mol_pos[molecule]
        c = self._col
        return {
            'mol_class': c['mol_class'][k],
            'point_group': c['point_group'][k],
            'mol_type': c['mol_type'][k],
            'rot_constants': [float(c['rot_A'][k]), float(c['rot_B'][k]), float(c['rot_C'][k])],
            'B_eff': float(c['B_eff'][k]),
            'modes': modes,
        }


def _load_db_now():
    global _db
    with _db_lock:                    # a second caller waits for the load in progress instead of loading again
        if _db is None:
            _db = LeanDB(MOLECULES_CSV)
    return _db


def preload_db():
    """Start loading the database in the background (once per server). Returns immediately."""
    global _db_preload_started
    with _db_lock:
        if _db is not None or _db_preload_started:
            return
        _db_preload_started = True
    threading.Thread(target=_load_db_now, name='preload-db', daemon=True).start()


def load_db():
    """The database ({molecule: record}); waits, with a spinner, only if the background load hasn't finished."""
    if _db is not None:
        return _db
    with st.spinner("Loading the molecule database…"):
        return _load_db_now()


@st.cache_resource(show_spinner=False)     # one shared copy (cache_data would hand every caller a fresh copy)
def load_catalogue():
    """One row per molecule: molecule (key = SMILES), smiles, exomol_name, formula, method, mol_class, n_atoms,
    elements (';'-separated), label (ExoMol name if it has one, else the Hill formula). No model data, so it is
    quick to load (the start page needs only this). Shared and read-only: callers must not modify it."""
    cols = ['molecule', 'smiles', 'exomol_name', 'formula', 'method', 'mol_class', 'mol_type', 'rot_A', 'rot_B', 'rot_C',
            'raw_freq', 'mode_type']
    rows = read_master(cols)
    # bands the model actually builds on the app's grid (for the time estimate)
    n_bands = {str(m): bands_in_grid(g.raw_freq.values, g.mol_class.iat[0], g.mode_type.values)
               for m, g in rows.groupby('molecule', sort=False, observed=True)}
    cat = rows.drop(columns=['raw_freq', 'mode_type']).drop_duplicates('molecule').reset_index(drop=True)
    del rows
    for c in cat.columns:                     # the catalogue has one row per molecule: plain text columns again
        if cat[c].dtype == 'category':
            cat[c] = cat[c].astype(cat[c].cat.categories.dtype)
    cat['n_modes'] = cat.molecule.map(n_bands).astype(int)
    import formula as F
    parsed = cat.formula.map(F.parse_formula)
    cat['n_atoms'] = parsed.map(lambda d: sum(d.values())).astype(int)
    cat['elements'] = parsed.map(lambda d: ';'.join(sorted(d)))
    cat['label'] = cat.exomol_name.where(cat.exomol_name != '', cat.formula)
    return cat


def molecule_names():
    return sorted(load_catalogue().molecule)


def molecule_row(molecule):
    """Catalogue row (a dict) of one molecule key."""
    cat = load_catalogue()
    return cat[cat.molecule == molecule].iloc[0].to_dict()


def label(molecule):
    return molecule_row(molecule)['label']


def choice_text(molecule):
    """One line naming a molecule unambiguously, for lists: 'CO · [C-]#[O+]'."""
    r = molecule_row(molecule)
    return f"{r['label']}  ·  {r['smiles']}"


def molecule_info(molecule):
    rec = load_db()[molecule]
    return rec['mol_class'], rec


# One spectrum build at a time across the whole app (all visitors and the background page builder): a heavy build
# briefly needs a few hundred MB, and several at once could push the server over its memory limit.
_build_lock = threading.Lock()


def compute_spectrum(molecule, T, db=None):
    """Plain (uncached) spectrum build. Returns x (cm^-1), y (cm^2 molecule^-1) and a band table."""
    db = db if db is not None else load_db()
    cfg = make_config()
    with _build_lock:
        x, y, info = model_cK.build_spectrum(db[molecule], float(T), cfg)
    bands = pd.DataFrame([{
        'Band': b['label'], 'Type': b['mode_type'], 'Centre (cm-1)': b['centre_model'],
        'Centre (um)': 1e4 / b['centre_model'], 'Intensity (km/mol)': b['intensity_kmmol'],
    } for b in info])
    return x, y, bands


@st.cache_data(show_spinner=False, max_entries=256)
def get_spectrum(molecule, T):
    """Cached on (molecule, T)."""
    return compute_spectrum(molecule, T)


def compute_preview(molecule, T, db=None):
    """Fast PREVIEW spectrum (binned broadening, see preview.py) for the search list. Not used for downloads."""
    import preview
    db = db if db is not None else load_db()
    cfg = preview.model_preview.Config(MOLECULES_CSV=MOLECULES_CSV, WN_LOW=MODEL_GRID_CM[0], WN_HIGH=MODEL_GRID_CM[1])
    with _build_lock:
        x, y, _ = preview.model_preview.build_spectrum(db[molecule], float(T), cfg)
    return x, y


# ---- preview store: shared by all sessions for the life of the server, so a page that has been built once
# ---- (this search or an earlier one) comes back instantly; the next page is built in the background.
PREVIEW_STORE_SIZE = 3000            # previews kept (x and y: ~32 kB each, so ~100 MB at most); oldest dropped first
_store = OrderedDict()               # (molecule, T) -> (x, y)
_inflight = {}                       # (molecule, T) -> Future of a background build
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='preview')


def _keep(key, xy):
    with _lock:
        _store[key] = xy
        _store.move_to_end(key)
        while len(_store) > PREVIEW_STORE_SIZE:
            _store.popitem(last=False)
        _inflight.pop(key, None)


def has_preview(molecule, T):
    with _lock:
        return (molecule, int(T)) in _store


def get_preview(molecule, T):
    """Preview spectrum (x, y): from the store, or waits for a background build already running, or builds it."""
    key = (molecule, int(T))
    with _lock:
        if key in _store:
            _store.move_to_end(key)
            return _store[key]
        fut = _inflight.get(key)
    if fut is not None:
        return fut.result()
    xy = compute_preview(molecule, T)
    _keep(key, xy)
    return xy


def prefetch_previews(molecules, T):
    """Queue background builds of the previews not stored yet (e.g. the next page). Returns immediately."""
    db = load_db()                    # resolved here, in the script thread (the worker has no Streamlit context)

    def job(m, key):
        try:
            xy = compute_preview(m, T, db)
            _keep(key, xy)
            return xy
        except Exception:
            with _lock:
                _inflight.pop(key, None)
            raise

    for m in molecules:
        key = (m, int(T))
        with _lock:
            if key in _store or key in _inflight:
                continue
            _inflight[key] = _pool.submit(job, m, key)


def exact_xsec_bytes(molecule, T):
    """.xsec bytes of the EXACT spectrum, clipped to the validated range (what the cross-section page downloads).
    Used as a deferred download from the search list: Streamlit calls it only when the button is clicked."""
    x, y, _ = get_spectrum(molecule, T)
    return xsec_bytes(*clip_to_validated(x, y))


def clip_to_validated(x, y):
    """Keep only the part of a spectrum inside the validated wavenumber range."""
    x = np.asarray(x); y = np.asarray(y)
    m = (x >= VALIDATED_CM[0]) & (x <= VALIDATED_CM[1])
    return x[m], y[m]


def xsec_bytes(x, y):
    """The bytes model_cK.save_xsec writes: two columns, %.8e, no header."""
    fd, path = tempfile.mkstemp(suffix='.xsec')
    os.close(fd)
    try:
        model_cK.save_xsec(x, y, path)
        with open(path, 'rb') as f:
            return f.read()
    finally:
        os.remove(path)


def xsec_filename(molecule, T):
    """ExoMol name if the molecule has one ('CO_300K_modelCK.xsec'), else Hill formula + SMILES with the characters
    file systems reject replaced by '_' ('CH4O_CO_300K_modelCK.xsec')."""
    r = molecule_row(molecule)
    safe_smiles = re.sub(r'[\\/:*?"<>|]', '_', r['smiles'])
    stem = r['exomol_name'] or f"{r['formula']}_{safe_smiles}"
    return f'{stem}_{int(T)}K_modelCK.xsec'


def um_to_cm(lo_um, hi_um):
    """Wavelength range (um) -> wavenumber range (cm^-1), always returned as (low, high)."""
    a, b = 1e4 / lo_um, 1e4 / hi_um
    return (min(a, b), max(a, b))


def cm_to_um(lo_cm, hi_cm):
    a, b = 1e4 / lo_cm, 1e4 / hi_cm
    return (min(a, b), max(a, b))


def default_view(bands, margin=300.0, lo=MODEL_GRID_CM[0], hi=MODEL_GRID_CM[1]):
    """Initial zoom: lowest fundamental centre - margin to highest + margin, clipped to the model grid."""
    if len(bands) == 0:
        return lo, hi
    return max(lo, float(bands['Centre (cm-1)'].min()) - margin), min(hi, float(bands['Centre (cm-1)'].max()) + margin)
