"""ATSEA-60 (Model 1.0): entry point (navigation + start page). Run with:  streamlit run app.py"""
import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (APP_DIR, os.path.join(APP_DIR, 'core')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st

st.set_page_config(page_title="ATSEA-60", page_icon="🌊", layout="centered", initial_sidebar_state="collapsed")

import formula        # noqa: E402
import search_index   # noqa: E402
import spectra        # noqa: E402
import style          # noqa: E402


def go(page_key, T=None, **state):
    """Store values in session state, then switch page. T (K), if given, becomes the temperature the next page uses."""
    for k, v in state.items():
        st.session_state[k] = v
    if T is not None:
        st.session_state['T_value'] = int(T)
        for k in ('T_cross_section', 'T_search'):     # let the next page's temperature box start from T_value
            st.session_state.pop(k, None)
    st.switch_page(st.session_state['_pages'][page_key])


def temperature_box(container, key):
    """Temperature (K) input for the start page; starts from the last temperature used anywhere in the app."""
    return container.number_input("Temperature (K)", min_value=100, max_value=3000, step=50,
                                  value=int(st.session_state.get('T_value', 300)), key=key,
                                  help=f"The model has been validated between {spectra.VALIDATED_T[0]} and "
                                       f"{spectra.VALIDATED_T[1]} K.")


MAX_ATOMS = int(search_index.load_index().n_atoms.max())   # largest molecule in the index
# Time estimate of the search results (first page / all pages) under the molecule count. Switched off for now:
# set to True to bring it back (search_index.estimate_seconds and core/timing.py are kept and tested).
SHOW_TIME_ESTIMATE = False
VALID_CM = spectra.VALIDATED_CM                # validated wavenumber range (cm⁻¹); searches are limited to it
UM_MIN, UM_MAX = 2.5, 6.67                      # the same range in µm, to 2 decimal places


def _convert_range_unit():
    """Unit switched: convert the values in the From/To boxes into the new unit (From stays the lower value)."""
    ss = st.session_state
    if ss['range_unit'] == "µm":
        lo, hi = ss.get('range_from', 2000), ss.get('range_to', 4000)
        a, b = spectra.cm_to_um(lo, hi) if lo != hi else (1e4 / lo, 1e4 / lo)
        ss['range_from_um'] = min(max(round(a, 2), UM_MIN), UM_MAX)
        ss['range_to_um'] = min(max(round(b, 2), UM_MIN), UM_MAX)
    else:
        lo, hi = ss.get('range_from_um', 2.5), ss.get('range_to_um', 5.0)
        a, b = spectra.um_to_cm(lo, hi) if lo != hi else (1e4 / lo, 1e4 / lo)
        ss['range_from'] = min(max(round(a), VALID_CM[0]), VALID_CM[1])
        ss['range_to'] = min(max(round(b), VALID_CM[0]), VALID_CM[1])


CHNOPS = ['C', 'H', 'N', 'O', 'P', 'S']

# Start-page boxes and their first-visit values. Streamlit forgets a widget's value once a page without that widget
# is shown, so keep_start_page_values() re-stores them on every run: '← Back to start' shows the last search.
# (The temperature boxes are not listed: they always start from the last temperature used anywhere, T_value.)
START_DEFAULTS = {
    'formula_text': "",
    'range_unit': "cm⁻¹",
    'range_from': 2000, 'range_to': 2200,
    'range_from_um': 4.55, 'range_to_um': 5.0,
    'max_atoms': MAX_ATOMS,
    'chnops_only': False,
}


def keep_start_page_values():
    ss = st.session_state
    for k, v in START_DEFAULTS.items():
        ss[k] = ss[k] if k in ss else v


def _duration(sec):
    """Plain-language duration: 'under a second', '12 s', '3 min', '1.5 h'."""
    if sec < 1:
        return 'under a second'
    if sec < 90:
        return f'about {sec:.0f} s'
    if sec < 5400:
        return f'about {sec / 60:.0f} min'
    return f'about {sec / 3600:.1f} h'


def start_page():
    style.show_hero()
    st.markdown('<style>.block-container {max-width: 1250px; padding-top: 0; padding-bottom: 0.5rem;} '
                'h3 {font-size: 1.5rem !important;} [data-testid="stForm"], .st-key-search_box {height: 20rem !important; min-height: 20rem; flex-shrink: 0;} .footer {margin-top: 0.6rem;} '
                '.or {text-align: center; font-size: 1.4rem; font-style: italic; padding-top: 8.5rem;} '
                '.adv {font-weight: 600; margin: 0.3rem 0 -0.2rem 0;} .elements-label {font-size: 0.875rem; margin-bottom: 0.55rem;} .estimate {display: inline-block; background: #EEF5FA; border-radius: 0.4rem; padding: 0.45rem 0.7rem; margin: 0.2rem 0 0.6rem 0;}</style>',
                unsafe_allow_html=True)
    left, mid, right = st.columns([7, 1, 15], gap="small")
    mid.markdown('<div class="or">or</div>', unsafe_allow_html=True)

    # ---- 1. molecule lookup ----------------------------------------------------------------------------------
    with left:
        st.subheader("Look up a molecule")
        with st.form("lookup_form", clear_on_submit=False):
            text = st.text_input("Molecule (formula or SMILES)", placeholder="e.g. CO, H2O, NH3, C=O",
                                 key="formula_text",
                                 help="A formula is matched by its element counts in any order (CH2O, H2CO and OCH2 "
                                      "all find formaldehyde, and any other molecule with that formula). "
                                      "A SMILES is matched to the same structure (OC and CO both find methanol).")
            t1, _ = st.columns(2)
            temperature_box(t1, "T_lookup")
            submitted = st.form_submit_button("Generate cross section")
        if submitted:
            st.session_state['lookup'] = None
            matches, suggestions, error = formula.lookup(text, spectra.load_catalogue())
            if len(matches) == 1:
                go('cross_section', T=st.session_state['T_lookup'], molecule=matches[0])
            elif len(matches) > 1:
                st.session_state['lookup'] = {'kind': 'choose', 'matches': matches}
            else:
                st.session_state['lookup'] = {'kind': 'none', 'text': text.strip(), 'suggestions': suggestions,
                                              'error': error}
        lk = st.session_state.get('lookup')
        if lk and lk['kind'] == 'choose':
            st.write(f"{len(lk['matches'])} molecules match. Choose one:")
            pick = st.selectbox("Matching molecules", lk['matches'], format_func=spectra.choice_text,
                                key="lookup_pick", label_visibility="collapsed")
            if st.button("Continue", key="lookup_continue"):
                go('cross_section', T=st.session_state['T_lookup'], molecule=pick)
        elif lk and lk['kind'] == 'none':
            if lk.get('error'):
                st.error(lk['error'])
            st.write(f'"{lk["text"]}" is not in the database.')
            if lk['suggestions']:
                st.write("Did you mean:")
                for i, key in enumerate(lk['suggestions']):
                    if st.button(spectra.choice_text(key), key=f"sugg_{i}"):
                        go('cross_section', T=st.session_state['T_lookup'], molecule=key)

    # ---- 2. frequency-range search ---------------------------------------------------------------------------
    # Not a form, so that switching the unit can convert the values already in the boxes straight away.
    with right:
        st.subheader("Search for a signal")
        with st.container(border=True, key="search_box"):
            um = st.session_state.get('range_unit') == "µm"      # the radio is drawn below, but its value is known
            c1, c2, cu, c3 = st.columns([1, 1, 0.9, 1.1])
            if um:
                lo = c1.number_input("From", min_value=UM_MIN, max_value=UM_MAX, step=0.1, format="%.2f",
                                     key="range_from_um")       # values come from START_DEFAULTS / the last search
                hi = c2.number_input("To", min_value=UM_MIN, max_value=UM_MAX, step=0.1, format="%.2f",
                                     key="range_to_um")
            else:
                lo = c1.number_input("From", min_value=VALID_CM[0], max_value=VALID_CM[1], step=100,
                                     key="range_from")
                hi = c2.number_input("To", min_value=VALID_CM[0], max_value=VALID_CM[1], step=100,
                                     key="range_to")
            cu.radio("Unit", ["cm⁻¹", "µm"], horizontal=True, key="range_unit", on_change=_convert_range_unit)
            T_range = temperature_box(c3, "T_range")
            st.markdown('<div class="adv">Advanced filtering</div>', unsafe_allow_html=True)
            c4, c5 = st.columns([1, 1.6])
            max_atoms = c4.number_input("Max. number of atoms", min_value=2, max_value=MAX_ATOMS,
                                        step=1, key="max_atoms")
            c5.markdown('<div class="elements-label">Only these elements</div>', unsafe_allow_html=True)
            chnops = c5.checkbox("C, H, N, O, P, S only", key="chnops_only",
                                 help="List only molecules made entirely of carbon, hydrogen, nitrogen, oxygen, "
                                      "phosphorus and sulfur.")
            only = [e for e in CHNOPS if e in search_index.all_elements()] if chnops else []
            # live count of the molecules that will be listed (and, if SHOW_TIME_ESTIMATE, how long their spectra take)
            if lo != hi:
                lo_e, hi_e = spectra.um_to_cm(lo, hi) if um else (min(lo, hi), max(lo, hi))
                lo_e, hi_e = max(lo_e, VALID_CM[0]), min(hi_e, VALID_CM[1])
                with st.spinner("Loading the molecule database…"):     # only visible on the app's first load
                    found = search_index.find_molecules(lo_e, hi_e, only_elements=tuple(only) or None,
                                                        max_atoms=max_atoms if max_atoms < MAX_ATOMS else None)
                n = len(found)
                if n:
                    text = f'<b>{n} molecule{"s" if n != 1 else ""}</b>'
                    if SHOW_TIME_ESTIMATE:
                        first, total = search_index.estimate_seconds(list(found.molecule), T_range)
                        pages = -(-n // 5)
                        text += (f' · first page: {_duration(first)} · all {pages} page{"s" if pages != 1 else ""}: '
                                 f'{_duration(total)}')
                    st.markdown(f'<div class="estimate">{text}</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="estimate">No molecules match: widen the range or the filters.</div>',
                                unsafe_allow_html=True)
            go_search = st.button("Search", key="range_search")
        if go_search:
            if lo == hi:
                st.error("The two values must be different.")
            else:
                lo_cm, hi_cm = spectra.um_to_cm(lo, hi) if um else (min(lo, hi), max(lo, hi))
                lo_cm, hi_cm = max(lo_cm, VALID_CM[0]), min(hi_cm, VALID_CM[1])   # 6.67 µm is 1499.25 cm⁻¹
                go('search', T=T_range, range_cm=(lo_cm, hi_cm), search_page=0,
                   f_only=tuple(only), f_max_atoms=int(max_atoms) if max_atoms < MAX_ATOMS else None)

    st.markdown(f'<div class="footer">The model has been validated between {VALID_CM[0]} and {VALID_CM[1]} cm⁻¹ '
                f'({UM_MIN:g}–{UM_MAX:g} µm) only.<br/>It has been validated at a resolution of R = 60<span style="color: #8B0000;">, hence the -60 in the name</span>.</div>',
                unsafe_allow_html=True)


style.apply_style()
_pages = {
    'start': st.Page(start_page, title="Start", url_path="start", default=True),
    'cross_section': st.Page("pages_src/cross_section.py", title="Cross section", url_path="cross-section"),
    'search': st.Page("pages_src/search.py", title="Search", url_path="search"),
}
st.session_state['_pages'] = _pages
keep_start_page_values()
st.navigation(list(_pages.values()), position="hidden").run()
# Start loading the full molecule database in the background only now, after the page has been drawn: started
# earlier, it competes with the start page for the CPU and holds back its molecule count and Search button.
spectra.preload_db()
