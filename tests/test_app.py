"""Smoke tests with streamlit.testing.v1.AppTest (runs the real pages without a browser)."""
import os
import sys

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (APP, os.path.join(APP, 'core')):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(APP)

from streamlit.testing.v1 import AppTest   # noqa: E402


def fresh():
    return AppTest.from_file(os.path.join(APP, 'app.py'), default_timeout=300).run()


def click(at, label):
    [b for b in at.button if b.label == label][0].click()
    return at.run()


def test_start_page_loads():
    at = fresh()
    assert not at.exception
    assert any('ATSEA-60' in m.value for m in at.markdown)
    assert [b.label for b in at.button] == ['Generate cross section', 'Search']
    assert any('molecules</b></div>' in m.value for m in at.markdown)                 # live count
    assert not any('first page' in m.value for m in at.markdown)                     # time estimate switched off
    assert any('Advanced filtering' in m.value for m in at.markdown)
    assert [s.value for s in at.subheader] == ['Look up a molecule', 'Search for a signal']
    assert at.checkbox(key='chnops_only').value is False
    assert any('[PROTOTYPE]' in m.value for m in at.markdown)
    assert not any('ExoMol reference' in m.value for m in at.markdown)
    assert at.text_input(key='formula_text').value == ''
    assert at.text_input(key='formula_text').label == 'Molecule (formula or SMILES)'


def test_formula_leads_to_cross_section_page():
    at = fresh()
    at.text_input(key='formula_text').set_value('NH3')
    at = click(at, 'Generate cross section')
    assert not at.exception
    assert at.session_state['molecule'] == 'N'                     # key = SMILES
    assert any(t.value == 'NH3' for t in at.title)                 # shown by its ExoMol name
    assert any('`N`' in m.value for m in at.markdown)              # SMILES shown
    assert len(at.get('plotly_chart')) == 1
    assert len(at.get('download_button')) == 1
    assert at.number_input(key='T_cross_section').value == 300


def test_alternative_formula_finds_the_molecule():
    at = fresh()
    at.text_input(key='formula_text').set_value('CH2O')
    at = click(at, 'Generate cross section')
    assert not at.exception and at.session_state['molecule'] == 'C=O'


def test_ambiguous_text_offers_a_choice():
    """'CO' is carbon monoxide (formula / ExoMol name) and methanol (SMILES): the user chooses."""
    at = fresh()
    at.text_input(key='formula_text').set_value('CO')
    at = click(at, 'Generate cross section')
    assert not at.exception and 'molecule' not in at.session_state
    sb = at.selectbox(key='lookup_pick')
    assert list(sb.options)[:2] == ['CO  ·  [C-]#[O+]', 'CH4O  ·  CO']
    sb.set_value('CO')                                             # methanol
    at = click(at.run(), 'Continue')
    assert not at.exception and at.session_state['molecule'] == 'CO'
    assert any(t.value == 'CH4O' for t in at.title)
    assert not any('ExoMol reference' in m.value for m in at.markdown)
    assert any('[PROTOTYPE]' in m.value for m in at.markdown)                 # on every page


def test_smiles_lookup():
    at = fresh()
    at.text_input(key='formula_text').set_value('c1ccccc1')
    at = click(at, 'Generate cross section')
    assert not at.exception and at.session_state['molecule'] == 'c1ccccc1'
    assert any(t.value == 'C6H6' for t in at.title)


def test_temperature_change_regenerates():
    at = fresh()
    at.text_input(key='formula_text').set_value('H2O')
    at = click(at, 'Generate cross section')
    at.number_input(key='T_cross_section').set_value(1000).run()
    assert not at.exception and len(at.get('plotly_chart')) == 1
    # outside the validated range a plain note is shown
    at.number_input(key='T_cross_section').set_value(2800).run()
    assert any('Outside the validated range' in m.value for m in at.markdown)


def test_range_in_um_leads_to_search_page():
    at = fresh()
    at = at.radio(key='range_unit').set_value('µm').run()
    at.number_input(key='range_from_um').set_value(2.5)
    at.number_input(key='range_to_um').set_value(5.0)
    at = click(at, 'Search')
    assert not at.exception
    lo, hi = at.session_state['range_cm']
    assert (round(lo), round(hi)) == (2000, 4000)
    assert 0 < len(at.get('plotly_chart')) <= 5
    labels = [b.label for b in at.button]
    assert '‹ Previous' in labels and 'Next ›' in labels
    assert len(at.get('download_button')) == len(at.get('plotly_chart'))
    assert any('quick previews' in m.value for m in at.markdown)
    assert any(t.value == 'Search results' for t in at.title)
    assert any('Adjust filters' in m.value for m in at.markdown)
    assert len(at.get('page_link')) == 2                           # back to start: top and bottom


def test_search_paging_and_filters():
    at = fresh()
    at.number_input(key='range_from').set_value(1500)
    at.number_input(key='range_to').set_value(4000)
    at = click(at, 'Search')
    first = [h.value for h in at.markdown if h.value.startswith('### ')]
    assert len(first) == 5
    at = click(at, 'Next ›')
    second = [h.value for h in at.markdown if h.value.startswith('### ')]
    assert len(second) <= 5 and set(first).isdisjoint(second)
    # filter: diatomic only -> back to page 1, only diatomic molecules
    at.selectbox(key='f_class').set_value('diatomic').run()
    assert at.session_state['search_page'] == 0
    assert not at.exception


def test_unknown_formula_shows_not_found_message():
    at = fresh()
    at.text_input(key='formula_text').set_value('Zz')
    at = click(at, 'Generate cross section')
    assert not at.exception
    assert any('is not in the database' in m.value for m in at.markdown)
    assert 'molecule' not in at.session_state


def test_unknown_element_gives_plain_error_and_suggestions_for_lowercase():
    at = fresh()
    at.text_input(key='formula_text').set_value('co')
    at = click(at, 'Generate cross section')
    assert not at.exception
    assert any('capital letter' in e.value for e in at.error)
    assert any(b.label == 'CO  ·  [C-]#[O+]' for b in at.button)       # clickable suggestion


def test_invalid_range_is_rejected():
    at = fresh()
    at.number_input(key='range_from').set_value(3000)
    at.number_input(key='range_to').set_value(3000)
    at = click(at, 'Search')
    assert any('different' in e.value for e in at.error)
    assert 'range_cm' not in at.session_state


def test_unit_switch_converts_values_and_range_is_limited():
    at = fresh()
    assert at.number_input(key='range_from').value == 2000          # whole numbers in cm⁻¹
    assert (at.number_input(key='range_from').min, at.number_input(key='range_to').max) == (1500, 4000)
    at = at.radio(key='range_unit').set_value('µm').run()
    assert (at.number_input(key='range_from_um').value, at.number_input(key='range_to_um').value) == (4.55, 5.0)
    at.number_input(key='range_from_um').set_value(3.0)
    at = at.radio(key='range_unit').set_value('cm⁻¹').run()
    assert (at.number_input(key='range_from').value, at.number_input(key='range_to').value) == (2000, 3333)
    assert any('1500 and 4000' in m.value and 'R = 60' in m.value for m in at.markdown)


def test_temperature_chosen_on_start_page_is_used():
    at = fresh()
    at.text_input(key='formula_text').set_value('H2O')
    at.number_input(key='T_lookup').set_value(1000)
    at = click(at, 'Generate cross section')
    assert not at.exception
    assert at.number_input(key='T_cross_section').value == 1000
    at = fresh()
    at.number_input(key='T_range').set_value(1500)
    at = click(at, 'Search')
    assert not at.exception
    assert at.number_input(key='T_search').value == 1500


def test_start_page_filters_reach_the_search_page():
    at = fresh()
    at.checkbox(key='chnops_only').check()
    at.number_input(key='max_atoms').set_value(4)
    at = at.run()
    est = [m.value for m in at.markdown if 'class="estimate"' in m.value][0]
    at = click(at, 'Search')
    assert not at.exception
    assert at.session_state['f_max_atoms'] == 4 and at.session_state['f_only'] == ('C', 'H', 'N', 'O', 'P', 'S')
    summary = [m.value for m in at.markdown if 'Stretch bands between' in m.value][0]
    assert 'at most 4 atoms' in summary and 'only C, H, N, O, P, S' in summary
    assert not any('ExoMol reference' in m.value for m in at.markdown)
    n_est = int(est.split('<b>')[1].split(' ')[0])
    count = [m.value for m in at.markdown if 'class="count-box"' in m.value][0]
    assert f'<b>{n_est} molecule' in count                     # the start page counted the same molecules


def test_back_to_start_keeps_the_last_search():
    at = fresh()
    at.number_input(key='range_from').set_value(2100)
    at.number_input(key='range_to').set_value(2400)
    at.number_input(key='max_atoms').set_value(6)
    at.checkbox(key='chnops_only').check()
    at = click(at, 'Search')
    assert not at.exception and at.session_state['range_cm'] == (2100, 2400)
    at = at.run()          # a second run on the search page: Streamlit would normally drop the start page's values here
    assert not at.exception                     # (the start page itself was checked in the browser: AppTest cannot switch
    ss = at.session_state                       #  back to a page defined by a function)
    assert (ss['range_from'], ss['range_to'], ss['max_atoms'], ss['chnops_only']) == (2100, 2400, 6, True)
