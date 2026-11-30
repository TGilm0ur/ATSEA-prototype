"""Cross-section page: temperature input, interactive plot, band table, .xsec download."""
import streamlit as st

import spectra
import style

VALID_LO, VALID_HI = spectra.VALIDATED_T


def back_link():
    st.page_link(st.session_state["_pages"]["start"], label="← Back to start")


def temperature_input(label, key):
    """Number box, 100-3000 K in steps of 50, remembered across pages."""
    default = int(st.session_state.get('T_value', 300))
    T = st.number_input(label, min_value=100, max_value=3000, value=default, step=50, key=key)
    st.session_state['T_value'] = int(T)
    if not (VALID_LO <= T <= VALID_HI):
        st.markdown(f'<div class="note">Outside the validated range ({VALID_LO}–{VALID_HI} K).</div>',
                    unsafe_allow_html=True)
    return int(T)


style.show_banner()
molecule = st.session_state.get('molecule')
if not molecule:
    st.write("Choose a molecule on the start page.")
    back_link()
    st.stop()

info = spectra.molecule_row(molecule)
back_link()
st.title(info['label'])
st.markdown(f"SMILES `{info['smiles']}`")
st.markdown(f'<div class="small">Formula {info["formula"]} · {info["mol_class"]} molecule, {info["n_atoms"]} atoms · '
            f'{info["method"]}</div>', unsafe_allow_html=True)

T = temperature_input("Temperature (K)", key="T_cross_section")
with st.spinner("Generating cross section…"):
    x, y, bands = spectra.get_spectrum(molecule, T)
x, y = spectra.clip_to_validated(x, y)              # only the validated range is shown and downloaded
cm_lo, cm_hi = spectra.VALIDATED_CM

fig = style.cross_section_figure(x, y, (cm_lo, cm_hi), height=440)
st.plotly_chart(fig, theme=None, config=style.PLOT_CONFIG, width="stretch", key="cs_plot")

st.markdown(f'<div class="small">Shown between {cm_lo} and {cm_hi} cm⁻¹ ({1e4 / cm_hi:g}–{1e4 / cm_lo:.2f} µm), '
            'the range the model has been validated for.</div>', unsafe_allow_html=True)

st.subheader("Fundamental bands")
in_range = bands['Centre (cm-1)'].between(cm_lo, cm_hi)
n_out = int((~in_range).sum())
table = bands[in_range].copy()
table['Centre (cm-1)'] = table['Centre (cm-1)'].map('{:.1f}'.format)
table['Centre (um)'] = table['Centre (um)'].map('{:.3f}'.format)
table['Intensity (km/mol)'] = table['Intensity (km/mol)'].map('{:.3g}'.format)
if len(table):
    st.dataframe(table, hide_index=True, width="stretch")
else:
    st.write(f"{info['label']} has no fundamental bands between {cm_lo} and {cm_hi} cm⁻¹.")
if n_out:
    st.markdown(f'<div class="small">{n_out} band{"s" if n_out > 1 else ""} outside the validated range '
                f'{"are" if n_out > 1 else "is"} not listed.</div>', unsafe_allow_html=True)

st.download_button("Download .xsec", data=spectra.xsec_bytes(x, y), file_name=spectra.xsec_filename(molecule, T),
                   mime="text/plain", key="dl_cs")
st.markdown('<div class="small">Two columns: wavenumber (cm⁻¹) and cross section (cm² molecule⁻¹), '
            'no header.</div>', unsafe_allow_html=True)
st.markdown("<hr/>", unsafe_allow_html=True)
back_link()
