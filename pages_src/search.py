"""Search page: stretch fundamentals inside a frequency range, 5 results per page, filters, compact plots."""
import math

import streamlit as st

import search_index
import spectra
import style

PER_PAGE = 5
SHOW_TIME_ESTIMATE = False      # time estimate in the loading bar (switched off for now, like the start page's)
MARGIN = 300.0
VALID_LO, VALID_HI = spectra.VALIDATED_T


def back_link():
    st.page_link(st.session_state["_pages"]["start"], label="← Back to start")


def temperature_input(label, key):
    default = int(st.session_state.get('T_value', 300))
    T = st.number_input(label, min_value=100, max_value=3000, value=default, step=50, key=key)
    st.session_state['T_value'] = int(T)
    return int(T)


style.show_banner()
rng = st.session_state.get('range_cm')
if not rng:
    st.write("Choose a frequency range on the start page.")
    back_link()
    st.stop()
lo_cm, hi_cm = rng
lo_um, hi_um = spectra.cm_to_um(lo_cm, hi_cm)

only = tuple(st.session_state.get('f_only') or ())            # filters chosen on the start page
max_atoms = st.session_state.get('f_max_atoms')
all_matches = search_index.find_molecules(lo_cm, hi_cm, only_elements=only or None, max_atoms=max_atoms)
back_link()
st.title("Search results")
summary = st.empty()
st.markdown('<div class="adjust">Adjust filters</div>', unsafe_allow_html=True)

# ---- controls ----------------------------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns([1.1, 1.5, 1.5, 1.1])
with c1:
    T = temperature_input("Temperature (K)", key="T_search")
with c2:
    elem_options = sorted({e for s in all_matches.elements for e in s.split(';')}) if len(all_matches) else []
    elements = st.multiselect("Contains elements", elem_options, key="f_elements")
with c3:
    if len(all_matches) and all_matches.n_atoms.min() < all_matches.n_atoms.max():
        a_lo, a_hi = int(all_matches.n_atoms.min()), int(all_matches.n_atoms.max())
        atoms = st.slider("Number of atoms", a_lo, a_hi, (a_lo, a_hi), key="f_atoms")
    else:
        atoms = None
        st.write("Number of atoms")
        st.markdown(f'<div class="small">{int(all_matches.n_atoms.iloc[0]) if len(all_matches) else "-"} (only value)</div>',
                    unsafe_allow_html=True)
with c4:
    mol_class = st.selectbox("Class", ["all", "diatomic", "polyatomic"], key="f_class")

results = search_index.find_molecules(lo_cm, hi_cm, tuple(elements) or None, atoms, mol_class,
                                      only_elements=only or None, max_atoms=max_atoms)
n = len(results)
limits = ([f"at most {max_atoms} atoms"] if max_atoms else []) + ([f"only {', '.join(only)}"] if only else [])
with summary.container():
    st.markdown(f"Stretch bands between **{lo_cm:.0f} and {hi_cm:.0f} cm⁻¹** "
                f"(**{lo_um:.2f}–{hi_um:.2f} µm**)" + (f", {'; '.join(limits)}" if limits else "") + ":")
    st.markdown(f'<div class="count-box"><b>{n} molecule{"s" if n != 1 else ""}</b></div>', unsafe_allow_html=True)

# reset to page 1 whenever a filter or the range changes
sig = (round(lo_cm, 6), round(hi_cm, 6), tuple(elements), atoms, mol_class, only, max_atoms)
if st.session_state.get('search_sig') != sig:
    st.session_state['search_sig'] = sig
    st.session_state['search_page'] = 0

if n == 0:
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.write("No molecules have a stretching fundamental in this range with these filters. "
             "Try widening the range or clearing a filter.")
    back_link()
    st.stop()

n_pages = math.ceil(n / PER_PAGE)
page = min(max(int(st.session_state.get('search_page', 0)), 0), n_pages - 1)
st.session_state['search_page'] = page


def _turn_page(new_page):
    """Button callback: runs before the page is redrawn, so the page is drawn once, already on the new page."""
    st.session_state['search_page'] = new_page
    st.session_state['scroll_to_top'] = True


def pager(where):
    p1, p2, p3 = st.columns([1, 2, 1])
    p1.button("‹ Previous", disabled=page == 0, key=f"prev_{where}", on_click=_turn_page, args=(page - 1,))
    p2.markdown(f'<div style="text-align:center; padding-top:0.4rem">Page {page + 1} of {n_pages}</div>',
                unsafe_allow_html=True)
    p3.button("Next ›", disabled=page >= n_pages - 1, key=f"next_{where}", on_click=_turn_page, args=(page + 1,))


PAGE_TURN_JS = """<script>
if (!window._atseaPager) {
  window._atseaPager = true;
  document.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b && /^(‹ Previous|Next ›)$/.test(b.innerText.trim()) && !b.disabled) {
      const m = document.querySelector('[data-testid="stMain"]');
      if (m) m.scrollTo({top: 0});
      window.scrollTo({top: 0});
    }
  }, true);
}
</script>"""


def page_turn_helpers():
    """Turning the page: scroll to the top the moment '‹ Previous' / 'Next ›' is clicked (before the server answers),
    and don't fade the old page out while the new one is drawn (Streamlit's default), so the change is one clean step.
    Called at the very end of the page, so these invisible elements add no gap above the content."""
    st.markdown('<style>[data-stale="true"] {opacity: 1 !important; transition: none !important;}</style>',
                unsafe_allow_html=True)
    st.html(PAGE_TURN_JS, unsafe_allow_javascript=True)
    if st.session_state.pop('scroll_to_top', False):     # and again once the new page is drawn, in case it moved
        st.html(f'<script>/* page {page} */ (document.querySelector(\'[data-testid="stMain"]\') || window)'
                f'.scrollTo({{top: 0}}); window.scrollTo({{top: 0}});</script>', unsafe_allow_javascript=True)


def exact_download(molecule, T):
    """Deferred download: the exact spectrum is built only when the button is clicked."""
    return lambda: spectra.exact_xsec_bytes(molecule, T)


pager("top")
st.markdown('<div class="small">Plots are quick previews: each rotational line is placed on the 5 cm⁻¹ grid before '
            'broadening (peak heights within about 2% of the full calculation). <b>Download .xsec</b> and <b>Open</b> '
            'use the full calculation.</div>', unsafe_allow_html=True)
st.markdown("<hr/>", unsafe_allow_html=True)

view = (max(spectra.VALIDATED_CM[0], lo_cm - MARGIN), min(spectra.VALIDATED_CM[1], hi_cm + MARGIN))
rows = results.iloc[page * PER_PAGE:(page + 1) * PER_PAGE]

# ---- build this page's previews behind a loading bar, then show the page all at once ---------------------------
previews = {}
todo = [m for m in rows.molecule if not spectra.has_preview(m, T)]
if todo:
    text = "Generating spectra for this page…"
    if SHOW_TIME_ESTIMATE:
        _, est = search_index.estimate_seconds(todo, T, per_page=len(todo))
        text = f"Generating spectra for this page (about {est:.0f} s)…"
    bar = st.progress(0.0, text=text)
    for i, m in enumerate(rows.molecule):
        previews[m] = spectra.get_preview(m, T)
        bar.progress((i + 1) / len(rows), text=f"Generating spectra for this page: {i + 1} of {len(rows)} done…")
    bar.empty()
previews = {m: spectra.get_preview(m, T) for m in rows.molecule}
# build the next page in the background, so 'Next ›' is usually instant ('‹ Previous' always is: pages already
# built stay stored)
spectra.prefetch_previews(list(results.molecule[(page + 1) * PER_PAGE:(page + 2) * PER_PAGE]), T)

for r in rows.itertuples():
    st.markdown(f"### {r.label}  `{r.smiles}`")
    x, y = spectra.clip_to_validated(*previews[r.molecule])   # binned preview; the download is the exact spectrum
    fig = style.cross_section_figure(x, y, view, shade=(lo_cm, hi_cm), height=300)
    st.plotly_chart(fig, theme=None, config=style.PLOT_CONFIG, width="stretch", key=f"plot_{r.molecule}_{T}")
    with st.container(horizontal=True):          # buttons at their natural width, side by side
        st.download_button("Download .xsec", data=exact_download(r.molecule, T),
                           file_name=spectra.xsec_filename(r.molecule, T), mime="text/plain",
                           key=f"dl_{r.molecule}_{T}", on_click="ignore")
        open_clicked = st.button("Open", key=f"open_{r.molecule}")
    if open_clicked:
        st.session_state['molecule'] = r.molecule
        st.session_state['T_value'] = T
        st.switch_page(st.session_state['_pages']['cross_section'])
    st.markdown("<hr/>", unsafe_allow_html=True)

pager("bottom")
st.markdown("<hr/>", unsafe_allow_html=True)
back_link()
page_turn_helpers()
