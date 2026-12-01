import hashlib
import os
import sys

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (APP, os.path.join(APP, 'core')):
    if p not in sys.path:
        sys.path.insert(0, p)

import formula as F          # noqa: E402
import model_cK              # noqa: E402
import search_index as SI    # noqa: E402
import spectra as SP         # noqa: E402

CAT = SP.load_catalogue()
EXO = dict(zip(CAT.exomol_name[CAT.exomol_name != ''], CAT.molecule[CAT.exomol_name != '']))


def K(exomol_name):
    """Molecule key (SMILES) of a molecule with an ExoMol reference name."""
    return EXO[exomol_name]


# ---------------------------------------------------------------------------------------------- formulas
def test_parse_formula():
    assert F.parse_formula('H2CO') == {'H': 2, 'C': 1, 'O': 1}
    assert F.parse_formula(' H 2 O ') == {'H': 2, 'O': 1}
    assert F.parse_formula('Co') == {'Co': 1} and F.parse_formula('CO') == {'C': 1, 'O': 1}


def test_hill_formula():
    assert F.hill_formula({'O': 1, 'H': 4, 'C': 1}) == 'CH4O'
    assert F.hill_formula({'N': 1, 'H': 3}) == 'H3N' and F.hill_formula({'N': 1, 'C': 1}) == 'CN'


@pytest.mark.parametrize('text,expected', [('H2O', 'H2O'), ('OH2', 'H2O'), ('CH2O', 'H2CO'), ('NH3', 'NH3'),
                                           ('HCN', 'HCN'), ('NCH', 'HCN'), ('C=O', 'H2CO'), ('[C-]#[O+]', 'CO')])
def test_lookup_single_match(text, expected):
    matches, sugg, err = F.lookup(text, CAT)
    assert matches == [K(expected)] and sugg == [] and err is None


def test_formula_that_is_also_a_smiles_returns_both():
    """'CO' is carbon monoxide's formula and methanol's SMILES: both are offered, the ExoMol one first."""
    for text in ('CO', 'OC'):
        matches, _, _ = F.lookup(text, CAT)
        assert matches == [K('CO'), 'CO']
    assert F.lookup('CN', CAT)[0] == [K('CN'), 'CN']                  # CN radical, then methylamine


def test_isomers_all_returned():
    matches, _, _ = F.lookup('C5H8O', CAT)
    assert len(matches) == int((CAT.formula == 'C5H8O').sum()) > 10


def test_lowercase_has_no_match_but_suggests():
    matches, sugg, err = F.lookup('co', CAT)
    assert matches == [] and K('CO') in sugg and 'capital letter' in err


def test_unknown_element_is_an_error():
    with pytest.raises(F.FormulaError):
        F.parse_formula('Xx2')
    matches, sugg, err = F.lookup('Zz', CAT)
    assert matches == [] and 'Unknown element' in err


def test_suggestions_limited_to_five():
    _, sugg, _ = F.lookup('H2', CAT)
    assert 0 < len(sugg) <= 5


def test_catalogue_keys():
    assert CAT.molecule.is_unique and (CAT.molecule == CAT.smiles).all()
    ex = CAT.exomol_name[CAT.exomol_name != '']
    assert ex.is_unique and len(ex) == 188
    assert (CAT.label == CAT.exomol_name.where(CAT.exomol_name != '', CAT.formula)).all()


# ---------------------------------------------------------------------------------------------- units
def test_um_to_cm():
    assert SP.um_to_cm(2, 5) == (2000.0, 5000.0)
    assert SP.um_to_cm(5, 2) == (2000.0, 5000.0)
    assert SP.cm_to_um(2000, 5000) == (2.0, 5.0)


# ---------------------------------------------------------------------------------------------- search
def test_find_molecules_against_the_index():
    idx = SI.load_index()
    lo, hi = 3500.0, 3800.0
    res = SI.find_molecules(lo, hi)
    expected = set(idx[(idx.scaled_centre_cm >= lo) & (idx.scaled_centre_cm <= hi)].molecule)
    assert set(res.molecule) == expected and len(expected) > 0
    for name in ('OH', 'H2O'):
        if K(name) in set(idx[(idx.molecule == K(name)) & (idx.scaled_centre_cm.between(lo, hi))].molecule):
            assert K(name) in set(res.molecule)
    assert SI.find_molecules(hi, lo).molecule.tolist() == res.molecule.tolist()      # order of the bounds is irrelevant


def test_element_filter_requires_all_elements():
    res = SI.find_molecules(2000, 4000, elements_required=('C', 'H'))
    assert len(res) > 0
    assert all({'C', 'H'} <= set(e.split(';')) for e in res.elements)


def test_atom_count_filter_and_class():
    res = SI.find_molecules(1500, 4000, n_atoms_range=(3, 3))
    assert len(res) > 0 and (res.n_atoms == 3).all()
    dia = SI.find_molecules(1500, 4000, mol_class='diatomic')
    assert (dia.mol_class == 'diatomic').all() and (dia.n_atoms == 2).all()


def test_sorting_is_by_strongest_band_then_name():
    res = SI.find_molecules(1500, 4000)
    assert list(res.max_intensity) == sorted(res.max_intensity, reverse=True)
    ties = res.groupby('max_intensity').molecule.apply(list)
    assert all(v == sorted(v) for v in ties)


def test_index_centres_match_model_band_centres():
    idx = SI.load_index()
    for mol in (K('CO'), K('H2O'), K('NH3'), K('CH4'), K('HNO3'), 'CO', 'c1ccccc1'):
        _, _, bands = SP.compute_spectrum(mol, 300)
        centres = bands['Centre (cm-1)'].values
        for c in idx[idx.molecule == mol].scaled_centre_cm:
            assert np.isclose(centres, c, atol=1e-6).any()


# ---------------------------------------------------------------------------------------------- spectra
def test_compute_spectrum_equals_model_cK():
    x, y, bands = SP.compute_spectrum(K('CO'), 300)
    cfg = model_cK.Config(MOLECULES_CSV=SP.MOLECULES_CSV, WN_LOW=SP.MODEL_GRID_CM[0], WN_HIGH=SP.MODEL_GRID_CM[1])
    db = model_cK.load_molecules(SP.MOLECULES_CSV)
    x2, y2, info = model_cK.build_spectrum(db[K('CO')], 300.0, cfg)
    assert np.array_equal(x, x2) and np.array_equal(y, y2)
    assert len(bands) == len(info) == 1
    assert x[0] == SP.MODEL_GRID_CM[0] and x[-1] == SP.MODEL_GRID_CM[1]


def test_app_grid_matches_full_model_grid_in_validated_window():
    """The app's 1000-4500 cm-1 grid gives the same spectrum inside 1500-4000 cm-1 as the research model's
    100-10000 cm-1 grid (bands centred outside the app grid only add far, negligible wings)."""
    db = model_cK.load_molecules(SP.MOLECULES_CSV)
    full = model_cK.Config(MOLECULES_CSV=SP.MOLECULES_CSV)
    for mol, T in ((K('NH3'), 2300), (K('CH4'), 2300), (K('HNO3'), 300), ('c1ccccc1', 1000)):
        x, y, _ = SP.compute_spectrum(mol, T, db)
        xf, yf, _ = model_cK.build_spectrum(db[mol], float(T), full)
        a, b = SP.clip_to_validated(x, y), SP.clip_to_validated(xf, yf)
        assert np.array_equal(a[0], b[0])
        assert np.abs(a[1] - b[1]).max() <= 1e-3 * b[1].max(), mol


def test_cached_get_spectrum_matches_plain_build():
    x, y, _ = SP.get_spectrum(K('H2O'), 500)
    x2, y2, _ = SP.compute_spectrum(K('H2O'), 500)
    assert np.array_equal(y, y2)


def test_xsec_bytes_equal_save_xsec(tmp_path):
    x, y, _ = SP.compute_spectrum(K('CO'), 300)
    path = tmp_path / 'ref.xsec'
    model_cK.save_xsec(x, y, str(path))
    assert SP.xsec_bytes(x, y) == path.read_bytes()
    data = np.loadtxt(path)
    assert data.shape == (len(x), 2)
    assert SP.xsec_filename(K('CO'), 300) == 'CO_300K_modelCK.xsec'
    assert SP.xsec_filename('CO', 300) == 'CH4O_CO_300K_modelCK.xsec'          # methanol: formula + SMILES
    assert SP.xsec_filename('Br/C=C/Br', 300) == 'C2H2Br2_Br_C=C_Br_300K_modelCK.xsec'


def test_units_integrated_cross_section_equals_intensity():
    """y is in cm^2 molecule^-1: sum(y) * grid = intensity [km/mol] * 1.6605e-19 cm molecule^-1."""
    x, y, bands = SP.compute_spectrum(K('CO'), 300)       # one band, wholly on the app's grid
    grid = x[1] - x[0]
    assert np.isclose(y.sum() * grid, bands['Intensity (km/mol)'].sum() * 1.6605e-19, rtol=1e-3)


def test_default_view_is_clipped_and_padded():
    x, y, bands = SP.compute_spectrum(K('NH3'), 300)
    lo, hi = SP.default_view(bands)
    assert lo == bands['Centre (cm-1)'].min() - 300 and hi == bands['Centre (cm-1)'].max() + 300
    assert SP.default_view(bands.iloc[:0]) == SP.MODEL_GRID_CM


# ---------------------------------------------------------------------------------------------- integrity
def _sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def test_copied_files_are_unchanged():
    orig_model = os.path.join(APP, '..', 'model_cK.py')
    orig_data = os.path.join(APP, '..', 'data', 'molecules_master.parquet')
    if not (os.path.exists(orig_model) and os.path.exists(orig_data)):
        pytest.skip('originals not present (app folder was moved)')
    assert _sha(os.path.join(APP, 'core', 'model_cK.py')) == _sha(orig_model)
    assert _sha(os.path.join(APP, 'data', 'molecules_master.parquet')) == _sha(orig_data), \
        'app/data is out of date: run python tools/build_index.py'


def test_clip_to_validated_range():
    x, y = SP.get_spectrum(K('CO'), 300)[:2]
    xc, yc = SP.clip_to_validated(x, y)
    assert len(xc) and xc.min() >= 1500 and xc.max() <= 4000 and len(xc) == len(yc)


# ---------------------------------------------------------------------------------------------- previews
def _sis(a, b):
    a = np.maximum(a / a.sum(), 1e-10); b = np.maximum(b / b.sum(), 1e-10)
    return 1.0 / (1.0 + np.sum(a * np.log(a / b) + b * np.log(b / a)))


@pytest.mark.parametrize('mol,T', [('c1ccccc1', 300), ('C=C(C)N=C=O', 300), ('O=[N+]([O-])O', 2300)])
def test_preview_has_the_same_shape_and_area_as_the_exact_spectrum(mol, T):
    x, y, _ = SP.compute_spectrum(mol, T)
    xp, yp = SP.compute_preview(mol, T)
    assert np.array_equal(x, xp)
    assert _sis(yp, y) > 0.999
    assert np.abs(yp - y).max() < 0.03 * y.max()
    assert np.isclose(yp.sum(), y.sum(), rtol=1e-6)            # band areas are normalised after broadening


def test_preview_does_not_touch_the_exact_model():
    import preview
    assert model_cK.apply_gaussian_broadening_vec is not preview.binned_broadening
    assert preview.model_preview is not model_cK
    x, y, _ = SP.compute_spectrum(K('NH3'), 300)                 # exact build still identical after the preview loaded
    x2, y2, _ = model_cK.build_spectrum(SP.load_db()[K('NH3')], 300.0, SP.make_config())
    assert np.array_equal(y, y2)


def test_deferred_download_is_the_exact_spectrum():
    x, y, _ = SP.compute_spectrum('c1ccccc1', 500)
    assert SP.exact_xsec_bytes('c1ccccc1', 500) == SP.xsec_bytes(*SP.clip_to_validated(x, y))


# ---------------------------------------------------------------------------------------------- search options
def test_only_elements_and_max_atoms():
    res = SI.find_molecules(2000, 4000, only_elements=('C', 'H', 'N', 'O', 'P', 'S'), max_atoms=5)
    assert len(res) > 0
    assert all(set(e.split(';')) <= set('CHNOPS') for e in res.elements)
    assert (res.n_atoms <= 5).all()
    everything = SI.find_molecules(2000, 4000)
    assert len(res) < len(everything)


def test_time_estimate():
    import timing
    rec = SP.load_db()['c1ccccc1']
    assert timing.molecule_cost(rec, 2300) > timing.molecule_cost(rec, 300) > 0
    res = SI.find_molecules(2000, 4000)
    first, total = SI.estimate_seconds(list(res.molecule[:20]), 1650)     # a temperature no other test builds
    assert 0 < first <= total


def test_preview_store_and_prefetch():
    m, T = 'C=C(C)N=C=O', 700
    SP.prefetch_previews([m], T)
    x, y = SP.get_preview(m, T)                     # waits for the background build if it is still running
    assert SP.has_preview(m, T)
    x2, y2 = SP.compute_preview(m, T)
    assert np.array_equal(y, y2)
    first, total = SI.estimate_seconds([m], T)      # a stored preview costs nothing to show again
    assert first == total == 0.0


def test_lean_database_gives_the_same_records_as_the_model_loader():
    full = model_cK.load_molecules(SP.MOLECULES_CSV)
    lean = SP.load_db()
    assert isinstance(lean, SP.LeanDB) and set(lean) == set(full) and len(lean) == len(full)
    for m in list(full):                                         # every molecule, every field, same types
        a, b = full[m], lean[m]
        assert a == b, m
        assert [type(v) for v in a['modes'][0].values()] == [type(v) for v in b['modes'][0].values()]
