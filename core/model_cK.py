"""
Model C + K (Stage 3): Model C with symmetric-top K structure for non-linear polyatomics.

THIS IS A COPY OF model_c.py. Every original function keeps its behaviour; with
``STAGE2_STEPS`` (calc_Beff on, add_K_QN off) it reproduces model_c.py exactly. The additions are:
rotor classification (``classify_rotor``), the effective-B path as its own step (``calc_Beff``),
and the K-resolved path (``add_K_QN`` with ``calc_symtop_constants``, ``calc_symtop_energy``,
``generate_symtop_transitions``, ``add_symtop_HL_factors``, ``apply_gaussian_broadening_vec``).

K-structure physics (Herzberg, Molecular Spectra and Molecular Structure II, ch. IV; Bunker &
Jensen, Molecular Symmetry and Spectroscopy, ch. 14-15):
    F_v(J,K) = B_v J(J+1) + (X_v - B_v) K^2 - D_J J^2(J+1)^2 - D_JK J(J+1)K^2 - D_K K^4
with X = A (prolate) or C (oblate), and B_v = B_bar - alpha_e (v+1/2), X_v = X * B_v / B_bar.
Signed K = -J..+J with weight 1 each (equivalent to g_K = 2 for |K|>0, 1 for K=0).

Rotor types (``classify_rotor``; kappa = (2B-A-C)/(A-C)):
    linear / spherical        no K term; B_bar = B                       (K-free path)
    prolate  (sym. top A>B~C) K = K_a, X = A, B_bar = (B+C)/2
    oblate   (sym. top A~B>C) K = K_c, X = C, B_bar = (A+B)/2
    near_prolate (asym, kappa<0) treated as prolate;  near_oblate (kappa>=0) treated as oblate

Band type (parser label) -> selection rule, from ORCA_Gaussian_Parser.ipynb's labels:
    symmetric tops : 'A-type' = parallel to the symmetry axis (dK=0);  'E-type' = perpendicular (dK=+-1)
    near_prolate   : 'A-type' (along a) parallel;  'B-type', 'C-type' perpendicular
    near_oblate    : 'C-type' (along c) parallel;  'A-type', 'B-type' perpendicular
Under add_K_QN the Q branch comes from the selection rules (parallel: K != 0 only; perpendicular:
always), NOT from the CSV's has_Q; the add_Q_branch switch can still turn Q lines off.

Documented limitations: no Coriolis zeta, no nuclear-spin statistical weights, D_JK = D_K = 0,
near-symmetric-top approximation for asymmetric tops. Q_rot only multiplies every line of a band
by a constant, which the band-area normalisation removes, so use_explicit_partition_sum has no
effect on the normalised spectrum.

--- original model_c.py docstring follows ---

Model C: approximate rovibrational spectrum of the FUNDAMENTAL bands of a molecule.

Given a molecule name and a temperature, the model looks the molecule up in
``data/molecules.csv`` (built by ``tools/prepare_data.py``), works out whether it is
diatomic or polyatomic, and builds a broadened, area-normalised sum of its
fundamental (v=0 -> v=1) bands. Overtones, combinations and hot bands are NOT modelled.

This module contains the model only: no ExoMol, SIS, plotting or parser code.

Physics summary (per rotational line J_lower -> J_upper, branch P / Q / R)
--------------------------------------------------------------------------
                    stretch (Pekeris)                     bend (SHO-RR, harmonic)
band centre         3-region scaled raw frequency         same
wexe                raw_freq*(1-lam)/2, lam by mu         0 (not used)
alpha_e             (6*sqrt(wexe*Be^3) - 6*Be^2)/we       0
D                   4*Be^3/we^2                           0
B per level         B_v = Be - alpha_e*(v+1/2)            Be for both levels
Rot. energy         B*J(J+1) - D*[J(J+1)]^2               Be*J(J+1)
Partition function  explicit sum_J (2J+1)exp(-E/kT)       classical kT/Be
Population          (2J+1)exp(-E_L/kT)/Q_rot              same
Honl-London         diatomic only: S_J/(2J+1)             none
Stimulated emission x (1 - exp(-nu/kT))                   none
Q branch            only if the parser says has_Q         same

Each band is Gaussian broadened (FWHM 25 cm-1), rescaled so its area is
``intensity * 1.6605e-19``, and the bands are summed. The overall line-intensity scale
cancels in the area normalisation, so only RELATIVE line intensities matter. The total is
then de-resolved above 1500 cm-1 to a resolving power of 60.

wexe note: in a fundamentals-only model wexe affects the spectrum ONLY through alpha_e.
The band centre comes from frequency scaling, not from we - 2*wexe. So switching
``add_wexe`` off means "use alpha_e from the harmonic Pekeris term only".
"""
import copy
import difflib
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# =====================================================================
#  MODEL STEP SWITCHES
#  Each non-essential physical step can be turned off here (False) to
#  test whether it improves the model. A single True/False applies the
#  setting to every band category; a dict sets it per category.
#  The defaults below reproduce the original Model C notebooks exactly.
# =====================================================================
MODEL_STEPS = {
    #  step                          diatomic_stretch  polyatomic_stretch  polyatomic_bend
    'scale_frequency'           : {'diatomic_stretch': True,  'polyatomic_stretch': True,  'polyatomic_bend': True },
    'add_wexe'                  : {'diatomic_stretch': True,  'polyatomic_stretch': True,  'polyatomic_bend': False},
    'add_vib_rot_coupling'      : {'diatomic_stretch': True,  'polyatomic_stretch': True,  'polyatomic_bend': False},  # alpha_e
    'add_centrifugal_distortion': {'diatomic_stretch': True,  'polyatomic_stretch': True,  'polyatomic_bend': False},  # D
    'use_explicit_partition_sum': {'diatomic_stretch': True,  'polyatomic_stretch': True,  'polyatomic_bend': False},  # False -> classical kT/B
    'add_HL_factors'            : {'diatomic_stretch': True,  'polyatomic_stretch': False, 'polyatomic_bend': False},
    'add_stim_emission'         : {'diatomic_stretch': True,  'polyatomic_stretch': True,  'polyatomic_bend': False},
    'add_Q_branch'              : {'diatomic_stretch': False, 'polyatomic_stretch': True,  'polyatomic_bend': True },  # True -> use parser has_Q
    # ---- Stage 3 (K quantum number); n/a rows for diatomics are False and ignored ----
    'calc_Beff'                 : {'diatomic_stretch': False, 'polyatomic_stretch': False, 'polyatomic_bend': False},  # CSV B_eff, K-free (Stage 1/2.1 method)
    'add_K_QN'                  : {'diatomic_stretch': False, 'polyatomic_stretch': True,  'polyatomic_bend': True },  # symmetric-top K structure
    'add_symtop_HL_factors'     : {'diatomic_stretch': False, 'polyatomic_stretch': True,  'polyatomic_bend': True },  # only used with add_K_QN
    'add_DJK'                   : {'diatomic_stretch': False, 'polyatomic_stretch': False, 'polyatomic_bend': False},  # reserved: raises if True
    'add_DK'                    : {'diatomic_stretch': False, 'polyatomic_stretch': False, 'polyatomic_bend': False},  # reserved: raises if True
    'deresolve'                 : True,   # whole-spectrum step
}

# Switches that reproduce model_c.py exactly (K off, effective-B path on)
STAGE2_STEPS = copy.deepcopy(MODEL_STEPS)
STAGE2_STEPS['calc_Beff'] = {'diatomic_stretch': False, 'polyatomic_stretch': True, 'polyatomic_bend': True}
STAGE2_STEPS['add_K_QN'] = {'diatomic_stretch': False, 'polyatomic_stretch': False, 'polyatomic_bend': False}
# Essential steps (always run, no switch): J cutoff, rotational energy levels, line
# positions, Boltzmann population, Gaussian broadening, band-area normalisation.

CATEGORIES = ('diatomic_stretch', 'polyatomic_stretch', 'polyatomic_bend')
_WHOLE_SPECTRUM_STEPS = ('deresolve',)

DEFAULT_MOLECULES_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     'data', 'molecules.csv')


# =====================================================================
#  CONFIG
# =====================================================================
def validate_steps(steps):
    """Reject unknown step names / category keys and non-bool values."""
    for name, val in steps.items():
        if name not in MODEL_STEPS:
            raise ValueError(f'Unknown model step {name!r}. Known steps: {sorted(MODEL_STEPS)}')
        if isinstance(val, dict):
            if name in _WHOLE_SPECTRUM_STEPS:
                raise ValueError(f'Step {name!r} is whole-spectrum: use a single True/False')
            bad = set(val) - set(CATEGORIES)
            missing = set(CATEGORIES) - set(val)
            if bad or missing:
                raise ValueError(f'Step {name!r}: unknown categories {sorted(bad)}, '
                                 f'missing {sorted(missing)}. Valid: {CATEGORIES}')
            vals = val.values()
        else:
            vals = [val]
        if not all(isinstance(v, (bool, np.bool_)) for v in vals):
            raise ValueError(f'Step {name!r} must be bool or a dict of bools, got {val!r}')
    missing = set(MODEL_STEPS) - set(steps)
    if missing:
        raise ValueError(f'Missing model steps: {sorted(missing)}')
    # exactly one of calc_Beff / add_K_QN per polyatomic category
    for cat in ('polyatomic_stretch', 'polyatomic_bend'):
        vals = []
        for st in ('calc_Beff', 'add_K_QN'):
            v = steps[st]
            vals.append(bool(v[cat] if isinstance(v, dict) else v))
        if vals[0] == vals[1]:
            raise ValueError(f'{cat}: exactly one of calc_Beff / add_K_QN must be on, got calc_Beff={vals[0]}, add_K_QN={vals[1]}')


@dataclass
class Config:
    """Numeric settings, the switch table (own deep copy) and the data path."""
    FWHM: float = 25.0                    # cm-1  Gaussian line broadening
    GRID: float = 5.0                     # cm-1  frequency grid spacing
    WN_LOW: float = 100.0                 # cm-1
    WN_HIGH: float = 10000.0              # cm-1
    DERESOLVE_R: float = 60.0             # target resolving power above the threshold
    DERESOLVE_THRESHOLD_WN: float = 1500.0
    J_POP_TARGET: float = 1e-6            # J cutoff: stop when pop < this fraction
    SF_LOW_CUTOFF: float = 1000.0
    SF_HIGH_CUTOFF: float = 2000.0
    SF_LOW: float = 0.987                 # < 1000 cm-1
    SF_MED: float = 0.9727                # 1000-2000 cm-1
    SF_HIGH: float = 0.9564               # > 2000 cm-1
    WEXE_SF_HYDRIDE: float = 0.960635     # mu < HYDRIDE_MU_CUTOFF
    WEXE_SF_NON_HYDRIDE: float = 0.988480
    HYDRIDE_MU_CUTOFF: float = 1.0078     # Da
    ROT_CONST_REL_TOL: float = 0.01       # rotational constants 'equal' within this fraction (parser value)
    K_B: float = 0.6950347                # cm-1 K-1
    MOLECULES_CSV: str = DEFAULT_MOLECULES_CSV
    steps: dict = field(default_factory=lambda: copy.deepcopy(MODEL_STEPS))

    def __post_init__(self):
        self.steps = copy.deepcopy(self.steps)
        validate_steps(self.steps)


def step_on(cfg, step, category=None):
    """The ONE place a switch is resolved. Returns True if `step` is on for `category`."""
    if step not in cfg.steps:
        raise KeyError(f'Unknown model step {step!r}')
    val = cfg.steps[step]
    if isinstance(val, dict):
        if category not in val:
            raise KeyError(f'Step {step!r} needs a category in {CATEGORIES}, got {category!r}')
        return bool(val[category])
    return bool(val)


def resolved_steps(cfg, category):
    """Switch values for one band category (stored in band_info['steps_used'])."""
    return {s: step_on(cfg, s, category) for s in cfg.steps if s not in _WHOLE_SPECTRUM_STEPS}


# =====================================================================
#  STEP 1: mode-level constants
# =====================================================================
def scale_frequency(raw_freq, cfg, category):
    """Band centre from the raw harmonic frequency (cm-1), 3-region scaling factors
    (Irikura et al. 2022): <1000 -> SF_LOW, 1000-2000 -> SF_MED, >2000 -> SF_HIGH.
    Switch `scale_frequency` off -> the unscaled raw harmonic frequency."""
    if not step_on(cfg, 'scale_frequency', category):
        return raw_freq
    if raw_freq < cfg.SF_LOW_CUTOFF:
        return raw_freq * cfg.SF_LOW
    elif raw_freq <= cfg.SF_HIGH_CUTOFF:
        return raw_freq * cfg.SF_MED
    else:
        return raw_freq * cfg.SF_HIGH


def add_wexe(raw_freq, mu, cfg, category):
    """Anharmonic constant wexe (cm-1) = raw_freq*(1-lam)/2, with lam =
    WEXE_SF_HYDRIDE if mu < HYDRIDE_MU_CUTOFF (Da) else WEXE_SF_NON_HYDRIDE.
    In this fundamentals-only model wexe affects the spectrum ONLY via alpha_e.
    Switch `add_wexe` off -> 0.0, i.e. alpha_e comes from the harmonic Pekeris term only."""
    if not step_on(cfg, 'add_wexe', category):
        return 0.0
    lam = cfg.WEXE_SF_HYDRIDE if mu < cfg.HYDRIDE_MU_CUTOFF else cfg.WEXE_SF_NON_HYDRIDE
    return raw_freq * (1 - lam) / 2.0


def add_vib_rot_coupling(w_e, wexe, B_e, cfg, category):
    """Vibration-rotation coupling alpha_e (cm-1), Pekeris:
    alpha_e = (6*sqrt(wexe*Be^3) - 6*Be^2)/we.
    Switch `add_vib_rot_coupling` off -> 0.0 (B is the same in both vibrational levels)."""
    if not step_on(cfg, 'add_vib_rot_coupling', category):
        return 0.0
    return (6.0 * math.sqrt(wexe * B_e**3) - 6.0 * B_e**2) / w_e


def add_centrifugal_distortion(w_e, B_e, cfg, category):
    """Centrifugal distortion D (cm-1), Pekeris: D = 4*Be^3/we^2.
    Switch `add_centrifugal_distortion` off -> 0.0."""
    if not step_on(cfg, 'add_centrifugal_distortion', category):
        return 0.0
    return 4.0 * B_e**3 / w_e**2


def calc_level_B(B_e, alpha_e, v):
    """Rotational constant of vibrational level v: max(Be - alpha_e*(v+1/2), 1e-6) (cm-1).
    With alpha_e = 0 this is exactly Be. Essential (no switch)."""
    return max(B_e - alpha_e * (v + 0.5), 1e-6)


# =====================================================================
#  STEP 2: rotational structure (essential)
# =====================================================================
def calc_J_cutoff(T, B_lower, cfg):
    """Smallest J (>=1) after the population peak where the rigid-rotor Boltzmann
    population (2J+1)exp(-B J(J+1)/kT)/(kT/B) falls to J_POP_TARGET; capped at 600."""
    J = 0
    prev = -1
    peak_passed = False
    Q_rot = (cfg.K_B * T) / B_lower
    while True:
        E_J = B_lower * J * (J + 1)
        g_J = 2 * J + 1
        curr = g_J * math.exp(-E_J / (cfg.K_B * T)) / Q_rot
        if curr < prev:
            peak_passed = True
        if peak_passed and curr <= cfg.J_POP_TARGET:
            return max(J - 1, 1)
        prev = curr
        J += 1
        if J > 600:
            return 600


def calc_rot_energy(J, B, D):
    """Rotational energy B*J(J+1) - D*[J(J+1)]^2 (cm-1)."""
    return B * J * (J + 1) - D * (J * (J + 1))**2


def calc_partition_function(T, B_lower, D, J_max, cfg, explicit):
    """Rotational partition function of the lower vibrational level.
    explicit=True : sum_{J=0..J_max} (2J+1) exp(-E_J/kT) with E_J from calc_rot_energy.
    explicit=False: classical kT/B_lower."""
    if not explicit:
        return (cfg.K_B * T) / B_lower
    Q_rot = 0.0
    for j in range(J_max + 1):
        E_rot = calc_rot_energy(j, B_lower, D)
        Q_rot += (2 * j + 1) * math.exp(-E_rot / (cfg.K_B * T))
    return Q_rot


def generate_transitions(J_max, has_Q, branch_order=('P', 'R', 'Q')):
    """List of (J_lower, J_upper, branch).
    P: J_lower=1..J_max (J_upper=J_lower-1); R: J_lower=0..J_max-1 (J_upper=J_lower+1);
    Q: J_lower=1..J_max (J_upper=J_lower), only if has_Q.
    `branch_order` exists because the originals emit lines in a category-dependent order
    (stretches P,R,Q; bends R,P,Q). The order only changes floating-point summation order
    during broadening, but keeping it makes the new results match the originals bit-for-bit."""
    out = []
    for br in branch_order:
        if br == 'P':
            out += [(J, J - 1, 'P') for J in range(1, J_max + 1)]
        elif br == 'R':
            out += [(J, J + 1, 'R') for J in range(0, J_max)]
        elif br == 'Q' and has_Q:
            out += [(J, J, 'Q') for J in range(1, J_max + 1)]
    return out


def calc_line_position(nu_0, E_rot_upper, E_rot_lower):
    """Line position nu = nu_0 + E_U - E_L (cm-1). Callers drop lines with nu <= 0."""
    return nu_0 + (E_rot_upper - E_rot_lower)


# =====================================================================
#  STEP 3: line intensity
# =====================================================================
def calc_boltz_pop(J_lower, E_rot_lower, Q_rot, T, cfg):
    """Fractional lower-state population (2J+1)exp(-E_L/kT)/Q_rot. Essential."""
    return (2 * J_lower + 1) * math.exp(-E_rot_lower / (cfg.K_B * T)) / Q_rot


def add_HL_factors(J_lower, branch, cfg, category):
    """Honl-London-type weight S_J/(2J+1), with S_J = J (P) or J+1 (R) (original diatomic
    expression). Switch off -> 1.0. P and R only: raises ValueError for a Q line when the
    switch is on (diatomics never have Q; this could only happen if the switch were turned
    on for a polyatomic band that has a Q branch)."""
    if not step_on(cfg, 'add_HL_factors', category):
        return 1.0
    if branch == 'P':
        S_J = float(J_lower)
    elif branch == 'R':
        S_J = float(J_lower + 1)
    else:
        raise ValueError(f'add_HL_factors has no Q-branch factor (branch={branch!r}, '
                         f'category={category!r}); turn add_HL_factors off for this category '
                         f'or turn add_Q_branch off')
    return S_J / (2 * J_lower + 1)


def add_stim_emission(nu, T, cfg, category):
    """Stimulated-emission correction 1 - exp(-nu/kT). Switch off -> 1.0."""
    if not step_on(cfg, 'add_stim_emission', category):
        return 1.0
    return 1 - math.exp(-nu / (cfg.K_B * T))


# =====================================================================
#  STEP 4: band assembly
# =====================================================================
def build_stick_spectrum(nu_0, B_e, w_e, wexe, T, intensity_scale, has_Q, label,
                         cfg, category):
    """Stick spectrum of one fundamental band. Replaces both the original
    build_rovib_lines (stretches) and get_full_harmonic_band (bends): the bend treatment is
    the same pipeline with alpha_e, D, the explicit partition sum, stimulated emission (and
    wexe) switched off.

    Returns a DataFrame: Frequency, Relative_Intensity, Type, Branch, J_lower, J_upper,
    Population, HL_factor, Stim_factor.
    """
    alpha_e = add_vib_rot_coupling(w_e, wexe, B_e, cfg, category)
    D = add_centrifugal_distortion(w_e, B_e, cfg, category)

    B_lower = calc_level_B(B_e, alpha_e, 0)
    B_upper = calc_level_B(B_e, alpha_e, 1)

    J_max = calc_J_cutoff(T, B_lower, cfg)
    Q_rot = calc_partition_function(T, B_lower, D, J_max, cfg,
                                    step_on(cfg, 'use_explicit_partition_sum', category))
    order = ('R', 'P', 'Q') if category == 'polyatomic_bend' else ('P', 'R', 'Q')
    use_Q = bool(has_Q) and step_on(cfg, 'add_Q_branch', category)

    rows = []
    for J_lower, J_upper, branch in generate_transitions(J_max, use_Q, order):
        E_L = calc_rot_energy(J_lower, B_lower, D)
        E_U = calc_rot_energy(J_upper, B_upper, D)
        freq = calc_line_position(nu_0, E_U, E_L)
        if freq <= 0:
            continue
        pop = calc_boltz_pop(J_lower, E_L, Q_rot, T, cfg)
        hl = add_HL_factors(J_lower, branch, cfg, category)
        stim = add_stim_emission(freq, T, cfg, category)
        line_int = (pop * intensity_scale * hl) * stim
        rows.append({'Frequency': freq, 'Relative_Intensity': max(line_int, 0),
                     'Type': label, 'Branch': branch, 'J_lower': J_lower,
                     'J_upper': J_upper, 'Population': pop, 'HL_factor': hl,
                     'Stim_factor': stim})
    return pd.DataFrame(rows)


def apply_gaussian_broadening(df_lines, fwhm, wn_low, wn_high, grid):
    """
    Broaden stick spectrum onto a fixed wavenumber grid.
    Area-normalised Gaussian profile per line. Essential.
    """
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    x_grid = np.arange(wn_low, wn_high + grid, grid)
    total_intensity = np.zeros(len(x_grid))

    for _, line in df_lines.iterrows():
        contribution = (line['Relative_Intensity']
                        * (1.0 / (sigma * math.sqrt(2.0 * math.pi)))
                        * np.exp(-0.5 * ((x_grid - line['Frequency']) / sigma)**2))
        total_intensity += contribution

    return x_grid, total_intensity


def normalise_band_area(y_band, intensity, grid, line_total=None):
    """Rescale a broadened band so its area is intensity (km/mol) * 1.6605e-19. A band
    whose integral is 0 is returned unchanged. Essential.

    `line_total`: the sum of the band's line intensities. Each line is an area-normalised
    Gaussian (sigma > 2 grid steps), so the band's area over an UNLIMITED grid is exactly
    line_total (to rounding). Passing it makes the result independent of where the grid ends:
    a band partly off the grid keeps the values it would have on a wider grid, instead of the
    part still on the grid being scaled up to make up the missing area. When the whole band
    is on the grid this is the same as np.sum(y_band) * grid (to ~1e-14)."""
    total_area = intensity * 1.6605e-19
    integral = line_total if line_total is not None else np.sum(y_band) * grid
    return y_band * (total_area / integral) if integral > 0 else y_band


def deresolve_spectrum(x_grid, y, grid, base_fwhm, R, threshold_wn):
    """
    Degrade a broadened spectrum's resolution above threshold_wn to an exact resolving
    power R (effective FWHM = x/R), on top of the base_fwhm Gaussian broadening already
    baked into y by apply_gaussian_broadening. Gaussian FWHMs combine in quadrature, so
    the extra kernel applied here has width sqrt((x/R)^2 - base_fwhm^2) - this makes the
    FINAL combined resolution exactly x/R, rather than x/R stacked on top of base_fwhm.
    Below threshold_wn (where x/R <= base_fwhm), y is left unchanged.
    Controlled by the whole-spectrum switch `deresolve`.
    """
    sigma_factor = 2.0 * math.sqrt(2.0 * math.log(2.0))
    y_out = y.copy()

    for i, x in enumerate(x_grid):
        if x <= threshold_wn:
            continue
        target_fwhm = x / R
        extra_fwhm_sq = target_fwhm**2 - base_fwhm**2
        if extra_fwhm_sq <= 0:
            continue
        extra_sigma = math.sqrt(extra_fwhm_sq) / sigma_factor
        if extra_sigma < grid:
            continue  # kernel narrower than the sampling grid - no resolvable change

        half_width = 6.0 * extra_sigma
        j_lo = max(0, int((x - half_width - x_grid[0]) / grid))
        j_hi = min(len(x_grid), int((x + half_width - x_grid[0]) / grid) + 1)

        xs = x_grid[j_lo:j_hi]
        ys = y[j_lo:j_hi]
        kernel = (np.exp(-0.5 * ((xs - x) / extra_sigma)**2)
                  / (extra_sigma * math.sqrt(2.0 * math.pi)))
        y_out[i] = np.sum(ys * kernel) * grid

    return y_out


# =====================================================================
#  STAGE 3: ROTOR CLASSIFICATION, EFFECTIVE-B PATH AND K STRUCTURE
# =====================================================================
KROTORS = ('prolate', 'oblate', 'near_prolate', 'near_oblate')
_BAND_CHAR = {
    'prolate'     : {'A-type': 'parallel', 'E-type': 'perpendicular'},
    'oblate'      : {'A-type': 'parallel', 'E-type': 'perpendicular'},
    'near_prolate': {'A-type': 'parallel', 'B-type': 'perpendicular', 'C-type': 'perpendicular'},
    'near_oblate' : {'C-type': 'parallel', 'A-type': 'perpendicular', 'B-type': 'perpendicular'},
}


def classify_rotor(A, B, C, mol_type, tol=0.01):
    """Refine the parser's mol_type into the rotor types the model needs. Returns (rotor, kappa),
    kappa = (2B - A - C)/(A - C) (Ray's asymmetry parameter; nan if A == C).
    rotor in {linear, spherical, prolate, oblate, near_prolate, near_oblate}.
    Symmetric tops: prolate if B~C (and not A~B), oblate if A~B (and not B~C), where '~' is a
    relative tolerance `tol` (parser ROT_CONST_REL_TOL); if both or neither hold, the closer
    adjacent pair decides. Raises ValueError if a symmetric top's kappa disagrees (prolate needs
    kappa < -0.9, oblate kappa > 0.9). Asymmetric tops: kappa < 0 -> near_prolate, else near_oblate
    (near-symmetric-top approximation). Reference: Herzberg II, ch. IV."""
    kappa = (2 * B - A - C) / (A - C) if A != C else float('nan')
    if mol_type == 'linear':
        return 'linear', kappa
    if mol_type == 'spherical_top':
        return 'spherical', float('nan')
    close = lambda x, y: abs(x - y) <= tol * max(x, y)
    if mol_type == 'symmetric_top':
        bc, ab = close(B, C), close(A, B)
        if bc and not ab:
            rotor = 'prolate'
        elif ab and not bc:
            rotor = 'oblate'
        else:
            rotor = 'prolate' if (B - C) < (A - B) else 'oblate'
        if (rotor == 'prolate' and not kappa < -0.9) or (rotor == 'oblate' and not kappa > 0.9):
            raise ValueError(f'symmetric top classified {rotor} but kappa = {kappa:.3f} (A={A}, B={B}, C={C})')
        return rotor, kappa
    if mol_type == 'asymmetric_top':
        return ('near_prolate' if kappa < 0 else 'near_oblate'), kappa
    raise ValueError(f'cannot classify rotor: mol_type={mol_type!r}')


def rotor_of(rec):
    """(rotor, kappa) of a molecule record; 'diatomic' for diatomics."""
    if rec['mol_class'] == 'diatomic':
        return 'diatomic', float('nan')
    A, B, C = rec['rot_constants']
    return classify_rotor(A, B, C, rec['mol_type'])


def band_character(rotor, band_type):
    """'parallel' (dK=0) or 'perpendicular' (dK=+-1) from the parser's band_type label and the
    rotor type (see module docstring). Raises ValueError for an unmapped label."""
    try:
        return _BAND_CHAR[rotor][band_type]
    except KeyError:
        raise ValueError(f'no parallel/perpendicular mapping for band_type={band_type!r} on a {rotor} rotor')


def calc_Beff(rec, cfg, category):
    """The effective rotational constant used by the Stage 1/2.1 K-free path: the CSV's B_eff.
    Switch `calc_Beff` selects this path for non-linear polyatomics (it is always the path for
    diatomics, linear and spherical molecules, for which B_eff = B)."""
    return rec['B_eff']


def add_DJK(cfg, category):
    """Reserved for D_JK. Returns 0.0 when the switch is off; no source for D_JK exists yet."""
    if step_on(cfg, 'add_DJK', category):
        raise NotImplementedError('no source for D_JK/D_K yet')
    return 0.0


def add_DK(cfg, category):
    """Reserved for D_K. Returns 0.0 when the switch is off; no source for D_K exists yet."""
    if step_on(cfg, 'add_DK', category):
        raise NotImplementedError('no source for D_JK/D_K yet')
    return 0.0


def calc_symtop_constants(rec, rotor, mode, cfg, category):
    """Constants for the K-resolved path. prolate/near_prolate: B_bar = (B+C)/2, X = A;
    oblate/near_oblate: B_bar = (A+B)/2, X = C. alpha_e = add_vib_rot_coupling(w_e, wexe, B_bar);
    B_v = B_bar - alpha_e (v + 1/2) (calc_level_B) and X_v = X * B_v / B_bar (X changes by the same
    fraction as B). D_J = add_centrifugal_distortion(w_e, B_bar); D_JK = D_K = 0 (switches reserved).
    Returns a dict with Bbar, X, wexe, alpha_e, B0, B1, X0, X1, D_J, D_JK, D_K (cm-1)."""
    A, B, C = rec['rot_constants']
    if rotor in ('prolate', 'near_prolate'):
        Bbar, X = (B + C) / 2.0, A
    elif rotor in ('oblate', 'near_oblate'):
        Bbar, X = (A + B) / 2.0, C
    else:
        raise ValueError(f'calc_symtop_constants needs a K rotor, got {rotor!r}')
    w_e = mode['raw_freq']
    wexe = add_wexe(w_e, mode['mu'], cfg, category)
    alpha_e = add_vib_rot_coupling(w_e, wexe, Bbar, cfg, category)
    D_J = add_centrifugal_distortion(w_e, Bbar, cfg, category)
    B0, B1 = calc_level_B(Bbar, alpha_e, 0), calc_level_B(Bbar, alpha_e, 1)
    return {'Bbar': Bbar, 'X': X, 'wexe': wexe, 'alpha_e': alpha_e, 'B0': B0, 'B1': B1,
            'X0': X * B0 / Bbar, 'X1': X * B1 / Bbar, 'D_J': D_J,
            'D_JK': add_DJK(cfg, category), 'D_K': add_DK(cfg, category)}


def calc_symtop_energy(J, K, B_v, X_v, D_J, D_JK, D_K):
    """Symmetric-top term value (cm-1), Herzberg II ch. IV:
    F(J,K) = B_v J(J+1) + (X_v - B_v) K^2 - D_J [J(J+1)]^2 - D_JK J(J+1) K^2 - D_K K^4,
    X = A (prolate) or C (oblate). Works on numpy arrays."""
    JJ = J * (J + 1)
    return B_v * JJ + (X_v - B_v) * K**2 - D_J * JJ**2 - D_JK * JJ * K**2 - D_K * K**4


def generate_symtop_transitions(J_max, band_char, use_Q=True):
    """All allowed (J'', K'', J', K', branch, dK) of a parallel (dK=0) or perpendicular (dK=+-1)
    band, as arrays, with signed K = -J..J for every J = 0..J_max (weight 1 each). Branches:
    R (J'=J+1), Q (J'=J), P (J'=J-1); requires |K'| <= J'. Parallel Q needs K != 0 (its intensity is
    proportional to K^2); perpendicular Q exists for all K. Q lines are omitted if use_Q is False."""
    J = np.concatenate([np.full(2 * j + 1, j) for j in range(J_max + 1)])
    K = np.concatenate([np.arange(-j, j + 1) for j in range(J_max + 1)])
    dKs = (0,) if band_char == 'parallel' else (1, -1)
    out = {k: [] for k in ('Jl', 'Kl', 'Ju', 'Ku', 'branch', 'dK')}
    for br, dJ in (('R', 1), ('Q', 0), ('P', -1)):
        if br == 'Q' and not use_Q:
            continue
        for dK in dKs:
            Ju, Ku = J + dJ, K + dK
            ok = (Ju >= 0) & (np.abs(Ku) <= Ju)
            if br == 'Q':
                ok &= (J >= 1)
                if band_char == 'parallel':
                    ok &= (K != 0)
            out['Jl'].append(J[ok]); out['Kl'].append(K[ok]); out['Ju'].append(Ju[ok]); out['Ku'].append(Ku[ok])
            out['branch'].append(np.full(ok.sum(), br)); out['dK'].append(np.full(ok.sum(), dK))
    return {k: np.concatenate(v) for k, v in out.items()}


def add_symtop_HL_factors(J, K, dJ, dK):
    """Symmetric-top Honl-London factors for lower state (J, K) (Herzberg II normalisation;
    verified in validation/test_symtop.py). Arrays in, array out.
    Parallel (dK=0):  R ((J+1)^2-K^2)/((J+1)(2J+1));  Q K^2/(J(J+1));  P (J^2-K^2)/(J(2J+1)).
    Perpendicular (dK=+-1; upper sign for dK=+1, lower for dK=-1):
        R (J+2+-K)(J+1+-K)/(4(J+1)(2J+1));  Q (J+1+-K)(J-+K)/(4J(J+1));  P (J-1-+K)(J-+K)/(4J(2J+1))
    Non-allowed entries are returned as 0. The switch `add_symtop_HL_factors` is applied by the
    caller (off -> factor 1)."""
    J, K, dJ, dK = np.broadcast_arrays(np.asarray(J, dtype=float), np.asarray(K, dtype=float),
                                       np.asarray(dJ), np.asarray(dK))
    out = np.zeros(J.shape)
    with np.errstate(divide='ignore', invalid='ignore'):
        par = dK == 0
        out = np.where(par & (dJ == 1), ((J + 1)**2 - K**2) / ((J + 1) * (2 * J + 1)), out)
        out = np.where(par & (dJ == 0), K**2 / (J * (J + 1)), out)
        out = np.where(par & (dJ == -1), (J**2 - K**2) / (J * (2 * J + 1)), out)
        s = np.where(dK == 1, 1.0, -1.0)         # +K for dK=+1, -K for dK=-1
        perp = dK != 0
        out = np.where(perp & (dJ == 1), (J + 2 + s * K) * (J + 1 + s * K) / (4 * (J + 1) * (2 * J + 1)), out)
        out = np.where(perp & (dJ == 0), (J + 1 + s * K) * (J - s * K) / (4 * J * (J + 1)), out)
        out = np.where(perp & (dJ == -1), (J - 1 - s * K) * (J - s * K) / (4 * J * (2 * J + 1)), out)
    return np.where(np.isfinite(out), out, 0.0)


def calc_partition_function_K(T, B_lower, X_lower, D_J, D_JK, D_K, J_max, cfg, explicit):
    """Rotational partition function over (J, signed K): sum (2J+1) exp(-F0(J,K)/kT), J <= J_max;
    or the classical kT/B_lower if explicit is False. It only scales every line of a band by a
    constant, so the normalised band shape does not depend on it."""
    if not explicit:
        return (cfg.K_B * T) / B_lower
    J = np.concatenate([np.full(2 * j + 1, j) for j in range(J_max + 1)])
    K = np.concatenate([np.arange(-j, j + 1) for j in range(J_max + 1)])
    E = calc_symtop_energy(J, K, B_lower, X_lower, D_J, D_JK, D_K)
    return float(np.sum((2 * J + 1) * np.exp(-E / (cfg.K_B * T))))


def add_K_QN(nu_0, consts, band_char, T, intensity_scale, label, cfg, category):
    """K-resolved stick spectrum of one fundamental band (v=0 -> v=1). Pipeline: J cutoff from
    calc_J_cutoff(T, B0); transitions from generate_symtop_transitions; energies from
    calc_symtop_energy for lower (B0, X0) and upper (B1, X1) levels; nu = nu_0 + F1 - F0;
    population (2J''+1) exp(-F0/kT)/Q_rot; lines with population below J_POP_TARGET x the band's
    maximum population are dropped (keeps the line count manageable); intensity =
    population x symmetric-top HL x stimulated emission (each factor 1 if its switch is off).
    Returns a DataFrame: Frequency, Relative_Intensity, Type, Branch, J_lower, J_upper, K_lower,
    K_upper, Population, HL_factor, Stim_factor."""
    B0, B1, X0, X1 = consts['B0'], consts['B1'], consts['X0'], consts['X1']
    D_J, D_JK, D_K = consts['D_J'], consts['D_JK'], consts['D_K']
    J_max = calc_J_cutoff(T, B0, cfg)
    use_Q = step_on(cfg, 'add_Q_branch', category)
    tr = generate_symtop_transitions(J_max, band_char, use_Q)
    Jl, Kl, Ju, Ku, dK = tr['Jl'], tr['Kl'], tr['Ju'], tr['Ku'], tr['dK']
    E_L = calc_symtop_energy(Jl, Kl, B0, X0, D_J, D_JK, D_K)
    E_U = calc_symtop_energy(Ju, Ku, B1, X1, D_J, D_JK, D_K)
    freq = calc_line_position(nu_0, E_U, E_L)
    Q_rot = calc_partition_function_K(T, B0, X0, D_J, D_JK, D_K, J_max, cfg,
                                      step_on(cfg, 'use_explicit_partition_sum', category))
    pop = (2 * Jl + 1) * np.exp(-E_L / (cfg.K_B * T)) / Q_rot
    keep = freq > 0
    if keep.any():
        keep &= pop >= cfg.J_POP_TARGET * pop[keep].max()
    if step_on(cfg, 'add_symtop_HL_factors', category):
        hl_all = add_symtop_HL_factors(Jl, Kl, Ju - Jl, dK)
        keep &= hl_all > 0
    else:
        hl_all = np.ones(len(Jl))
    if step_on(cfg, 'add_stim_emission', category):
        stim_all = 1 - np.exp(-freq / (cfg.K_B * T))
    else:
        stim_all = np.ones(len(Jl))
    inten = np.maximum((pop * intensity_scale * hl_all) * stim_all, 0)
    return pd.DataFrame({'Frequency': freq[keep], 'Relative_Intensity': inten[keep], 'Type': label,
                         'Branch': tr['branch'][keep], 'J_lower': Jl[keep], 'J_upper': Ju[keep],
                         'K_lower': Kl[keep], 'K_upper': Ku[keep], 'Population': pop[keep],
                         'HL_factor': hl_all[keep], 'Stim_factor': stim_all[keep]})


TRUNC_SIGMA = 8.0   # each line's Gaussian is evaluated within +/- TRUNC_SIGMA sigma of it (exp(-32) ~ 1e-14 dropped)


def apply_gaussian_broadening_vec(freqs, weights, fwhm, wn_low, wn_high, grid, chunk=100000,
                                  n_sigma=TRUNC_SIGMA):
    """Vectorised equivalent of apply_gaussian_broadening on arrays of line positions and intensities
    (same area-normalised Gaussian profile, same formula for every term).

    Truncated: each line is evaluated only on the grid points within at least +/- n_sigma sigma of it
    (the grid point nearest the line +/- ceil(n_sigma*sigma/grid)+1 points) and added with np.bincount.
    The terms left out are below exp(-n_sigma^2/2) of the line's peak (about 1e-14 for n_sigma = 8), so
    the result equals the full (untruncated) sum to rounding error; only the order of summation differs.
    Evaluating every line on the whole 100-10000 cm-1 grid made heavy asymmetric tops (millions of
    K-resolved lines) take ~30 s; truncated, the cost scales with lines x window, not lines x grid."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    x_grid = np.arange(wn_low, wn_high + grid, grid)
    n = len(x_grid)
    y = np.zeros(n)
    half = int(math.ceil(n_sigma * sigma / grid)) + 1
    offsets = np.arange(-half, half + 1)
    freqs = np.asarray(freqs, dtype=float); weights = np.asarray(weights, dtype=float)
    for i in range(0, len(freqs), chunk):
        f, w = freqs[i:i + chunk], weights[i:i + chunk]
        idx = np.rint((f - wn_low) / grid).astype(np.int64)[:, None] + offsets[None, :]
        inside = (idx >= 0) & (idx < n)
        idx = np.clip(idx, 0, n - 1)
        val = w[:, None] * np.exp(-0.5 * ((x_grid[idx] - f[:, None]) / sigma)**2)
        val[~inside] = 0.0                                  # window points off the grid
        y += np.bincount(idx.ravel(), weights=val.ravel(), minlength=n)
    return x_grid, y * (1.0 / (sigma * math.sqrt(2.0 * math.pi)))


# =====================================================================
#  BAND AND MOLECULE BUILDERS
# =====================================================================
def band_category(rec, mode):
    """Band category of one mode of a molecule record."""
    if rec['mol_class'] == 'diatomic':
        if mode['mode_type'] != 'stretch':
            raise ValueError('A diatomic must have a single stretch mode')
        return 'diatomic_stretch'
    return 'polyatomic_stretch' if mode['mode_type'] == 'stretch' else 'polyatomic_bend'


def build_fundamental_band(mode, rec, T, cfg):
    """Build one fundamental band. Returns (y_contribution, band_info_entry), or
    (None, None) if the scaled centre lies outside [WN_LOW, WN_HIGH] or no lines result.
    Linear / spherical molecules, diatomics, and any band with calc_Beff on take the K-free path
    (B = calc_Beff); non-linear polyatomics with add_K_QN on take the K-resolved path."""
    if rec['mol_class'] == 'diatomic':
        assert len(rec['modes']) == 1, 'A diatomic must have exactly one mode'
    category = band_category(rec, mode)
    raw_freq = mode['raw_freq']
    intensity = mode['intensity']

    centre = scale_frequency(raw_freq, cfg, category)
    if not (cfg.WN_LOW <= centre <= cfg.WN_HIGH):
        return None, None
    k_wanted = category != 'diatomic_stretch' and step_on(cfg, 'add_K_QN', category)
    try:
        rotor, kappa = rotor_of(rec)
    except ValueError:
        if k_wanted:
            raise                        # K structure needs a trustworthy rotor type
        rotor, kappa = 'unclassified', float('nan')   # K-free path never needs it (e.g. stale v1 labels)
    use_K = k_wanted and rotor in KROTORS

    label = 'Fund' if rec['mol_class'] == 'diatomic' else f'Fund_{mode["idx"]}'
    if use_K:
        band_char = band_character(rotor, mode['band_type'])
        consts = calc_symtop_constants(rec, rotor, mode, cfg, category)
        wexe = consts['wexe']
        df = add_K_QN(centre, consts, band_char, T, intensity, label, cfg, category)
        if df.empty:
            return None, None
        _, y_band = apply_gaussian_broadening_vec(df['Frequency'].values, df['Relative_Intensity'].values,
                                                  cfg.FWHM, cfg.WN_LOW, cfg.WN_HIGH, cfg.GRID)
        treatment = 'K'
    else:
        wexe = add_wexe(raw_freq, mode['mu'], cfg, category)
        df = build_stick_spectrum(centre, calc_Beff(rec, cfg, category), raw_freq, wexe, T, intensity,
                                  mode['has_Q'], label, cfg, category)
        if df.empty:
            return None, None
        _, y_band = apply_gaussian_broadening(df, cfg.FWHM, cfg.WN_LOW, cfg.WN_HIGH, cfg.GRID)
        band_char, treatment = 'n/a', 'Beff'
    y_band = normalise_band_area(y_band, intensity, cfg.GRID, line_total=float(df['Relative_Intensity'].sum()))

    info = {
        'label': ('Fundamental (sigma)' if rec['mol_class'] == 'diatomic'
                  else f'Fundamental (mode {mode["idx"]})'),
        'mode_idx': mode['idx'],
        'mode_type': mode['mode_type'],
        'centre_model': centre,
        'intensity_kmmol': intensity,
        'wexe': wexe,
        'kind': 'fundamental',
        'category': category,
        'rotor': rotor,
        'kappa': kappa,
        'band_char': band_char,
        'rot_treatment': treatment,
        'steps_used': resolved_steps(cfg, category),
        'y_contribution': y_band.copy(),
    }
    return y_band, info


def build_spectrum(rec, T, cfg=None, verbose=False):
    """Sum the fundamental bands of one molecule record at temperature T (K).
    Returns x_grid, y_total, band_info. No intensity gate: every mode is modelled."""
    cfg = cfg or Config()
    x_grid = np.arange(cfg.WN_LOW, cfg.WN_HIGH + cfg.GRID, cfg.GRID)
    y_total = np.zeros(len(x_grid))
    band_info = []

    for mode in rec['modes']:
        y_band, info = build_fundamental_band(mode, rec, T, cfg)
        if verbose:
            print(f"  Mode {mode['idx']:2d}: raw {mode['raw_freq']:.1f} cm-1 "
                  f"| type {mode['mode_type']} | I {mode['intensity']:.2f} km/mol"
                  + ('' if info is None else f" | centre {info['centre_model']:.1f}"))
        if info is None:
            continue
        y_total += y_band
        band_info.append(info)

    if step_on(cfg, 'deresolve'):
        y_total = deresolve_spectrum(x_grid, y_total, cfg.GRID, cfg.FWHM,
                                     cfg.DERESOLVE_R, cfg.DERESOLVE_THRESHOLD_WN)
    return x_grid, y_total, band_info


# =====================================================================
#  DATA ACCESS
# =====================================================================
def load_molecules(csv=DEFAULT_MOLECULES_CSV):
    """Read molecules.csv (or a .parquet master table with the same columns, e.g.
    data/molecules_master.parquet from tools/update_molecules.py) -> {name: {mol_class,
    point_group, mol_type, rot_constants, B_eff, modes: [...]}} for every molecule."""
    if not os.path.exists(csv):
        raise FileNotFoundError(f'Molecule data file not found: {csv}. '
                                f'Run `python tools/prepare_data.py` to build it.')
    df = pd.read_parquet(csv) if str(csv).lower().endswith('.parquet') else pd.read_csv(csv)
    db = {}
    for name, group in df.groupby('molecule', sort=True):
        first = group.iloc[0]
        modes = [{
            'idx': int(r['mode_idx']),
            'raw_freq': float(r['raw_freq']),
            'intensity': float(r['intensity']),
            'TX': float(r['TX']), 'TY': float(r['TY']), 'TZ': float(r['TZ']),
            'mode_type': r['mode_type'],
            'band_type': r['band_type'],
            'has_Q': bool(r['has_Q']),
            'degeneracy': int(r['degeneracy']),
            'mu': float(r['mu']),
        } for _, r in group.iterrows()]
        db[name] = {
            'mol_class': first['mol_class'],
            'point_group': first['point_group'],
            'mol_type': first['mol_type'],
            'rot_constants': [float(first['rot_A']), float(first['rot_B']), float(first['rot_C'])],
            'B_eff': float(first['B_eff']),
            'modes': modes,
        }
    return db


def get_molecule(db, name):
    """Exact name lookup; KeyError listing close matches if absent. This is the ONLY
    identifier-to-record step: a later stage will extend it to accept SMILES."""
    if name not in db:
        close = difflib.get_close_matches(name, list(db), n=5)
        raise KeyError(f'Molecule {name!r} not found. Close matches: {close}')
    return db[name]


# =====================================================================
#  CONVENIENCE
# =====================================================================
_DB_CACHE = {}


def model_spectrum(name, T, cfg=None):
    """Spectrum of molecule `name` at T (K). Returns x_grid, y_total, band_info."""
    cfg = cfg or Config()
    key = (cfg.MOLECULES_CSV, os.path.getmtime(cfg.MOLECULES_CSV)
           if os.path.exists(cfg.MOLECULES_CSV) else None)
    if key not in _DB_CACHE:
        _DB_CACHE[key] = load_molecules(cfg.MOLECULES_CSV)
    return build_spectrum(get_molecule(_DB_CACHE[key], name), T, cfg)


def save_xsec(x, y, path):
    """Write a two-column spectrum in the ExoMol-style .xsec format."""
    np.savetxt(path, np.column_stack((x, y)), fmt='%.8e')
