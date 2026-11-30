# ATSEA-60 (Model 1.0)

A local Streamlit app that generates approximate infrared cross sections of the **fundamental bands** of the molecules in
the project master table (`data/molecules_master.parquet`, about 14,600 molecules) with `model_cK` (semi-empirical
rovibrational model, default settings), in two ways:

* **Look up a molecule** by its formula (by element counts, any order: `CH2O` finds formaldehyde) or its SMILES (`OC` finds
  methanol). Text that can mean several molecules (`CO` is carbon monoxide's formula and methanol's SMILES; `C5H8O` has 75
  isomers) gives a list to choose from, molecules with an ExoMol reference first. Choose a temperature, get an
  interactive plot, a table of the fundamental bands and a download of the two-column `.xsec` file
  (wavenumber in cm-1, cross section in cm^2 molecule^-1, no header).
* **Search for a signal**: give a frequency range (cm-1 or micrometres) to find molecules with stretching fundamentals in it,
  optionally only C, H, N, O, P, S molecules and/or at most a given number of atoms, and page through the results five at a time. Spectra are generated only for the molecules on screen.
  The plots in the search list are quick **previews** (`core/preview.py`: each rotational line is placed on the 5 cm-1 grid
  before broadening; peak heights within about 2% of the full calculation). **Download .xsec** (built only when clicked)
  and **Open** always use the full calculation.
  Before searching, the list can be narrowed to a **maximum number of atoms** and to molecules made **only of chosen
  elements** (one click for C, H, N, O, P, S); the box shows how many molecules match and an **estimated build time**
  (`core/timing.py`, calibrated by `tools/calibrate_timing.py`: a rough guide, typically within a factor of 2 per
  molecule and ~20% for a whole list). Each page is built behind a loading bar; the next page is built in the background,
  and every preview built is kept while the app runs (up to 3000), so going back a page is instant.

## Run

```bash
cd app
python3 -m venv .venv                 # first time only
source .venv/bin/activate
pip install -r requirements.txt       # first time only
streamlit run app.py
```

Then open the URL it prints (normally http://localhost:8501). The app is self-contained: nothing outside this folder is
used, so the folder can be copied to another computer.

## Tests

```bash
cd app && source .venv/bin/activate && pytest tests
```

`tests/test_core.py` checks formulas, units, the search index, the spectra and the `.xsec` bytes; `tests/test_app.py` runs the
real pages with Streamlit's `AppTest`. Optional screenshots: `pip install -r requirements-dev.txt`, start the app on port 8599
and run `python tests/take_screenshots.py` (uses Google Chrome).

## Updating the data

After `../tools/update_molecules.py` has changed the master, run `python tools/build_index.py` from `app/`: it copies
`../data/molecules_master.parquet` into `data/` and rebuilds the search index (see `data/README.md`).

## Scope and limitations

* Fundamentals only: no overtones, combination bands or hot bands.
* Validated against ExoMol cross sections at **300-2300 K**, for stretching bands in 1500-4000 cm-1, and only for the
  188 molecules with an ExoMol reference (not labelled in the app). The other molecules are model predictions only.
  Other temperatures are allowed (100-3000 K) with a note.
* Output is at the model's fixed resolution (25 cm-1 Gaussian broadening, de-resolved to R = 60 above 1500 cm-1, 5 cm-1 grid).
  The app runs the model on a 500-5000 cm-1 grid (the research model's default is 100-10000 cm-1): bands centred outside it are skipped (saving build time), and the spectrum inside 1500-4000 cm-1 is unchanged (checked for CO, H2O, NH3, CH4, HCN and HNO3 at 300 and 2300 K; `tests/test_core.py` checks it too). A band partly off the grid keeps its full-grid values: `model_cK.normalise_band_area` scales each band by its total line intensity.
* Asymmetric tops use the near-symmetric-top approximation; no Coriolis coupling or nuclear-spin weights (these did not improve
  the comparison with ExoMol).
* Zero-intensity (IR-inactive) stretches are not searchable.
* Building the K-resolved spectrum of a heavy molecule at high temperature can take several seconds; results are cached per
  (molecule, temperature).
