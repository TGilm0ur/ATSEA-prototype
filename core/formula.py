"""Formula parsing and molecule matching (no Streamlit imports, so it can be tested on its own)."""
import difflib
import re
from collections import Counter

ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir
Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts
Og""".split())

_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')


class FormulaError(ValueError):
    """Raised for a string that is not a valid chemical formula."""


def parse_formula(s):
    """'H2CO' -> {'H': 2, 'C': 1, 'O': 1}. Element symbols are case-sensitive ('Co' is cobalt, 'CO' is carbon
    monoxide) and whitespace is ignored. Raises FormulaError with a plain message for anything else."""
    text = ''.join(str(s).split())
    if not text:
        raise FormulaError('Please type a formula.')
    counts, pos = Counter(), 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise FormulaError(f'"{text}" is not a valid formula: element symbols start with a capital letter '
                               f'(unexpected "{text[pos]}").')
        sym, n = m.group(1), m.group(2)
        if sym not in ELEMENTS:
            # a capital + lowercase pair may be two one-letter elements written without a count, e.g. "Hf" is
            # fine but "Cx" is not; try the one-letter reading before giving up
            if sym[0] in ELEMENTS and len(sym) == 2 and n == '':
                counts[sym[0]] += 1
                pos += 1
                continue
            raise FormulaError(f'Unknown element symbol "{sym}" in "{text}".')
        counts[sym] += int(n) if n else 1
        pos = m.end()
    if any(v == 0 for v in counts.values()):
        raise FormulaError('Element counts must be at least 1.')
    return dict(counts)


def n_atoms(formula):
    return sum(parse_formula(formula).values())


def elements_of(formula):
    return sorted(parse_formula(formula))


def hill_formula(counts):
    """{'C': 1, 'H': 4, 'O': 1} -> 'CH4O' (Hill order: C, then H, then the rest alphabetically; without C, all
    alphabetical). The same convention as the `formula` column of the master table."""
    first = [x for x in ('C', 'H') if x in counts] if 'C' in counts else []
    keys = first + sorted(k for k in counts if k not in first)
    return ''.join(k + (str(counts[k]) if counts[k] > 1 else '') for k in keys)


def canonical_smiles(text):
    """Canonical SMILES of a typed SMILES string (RDKit), or None if it is not valid SMILES.
    The master's SMILES were made with the same RDKit version (2025.09.1), so the strings compare directly."""
    text = ''.join(str(text).split())
    if not text:
        return None
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        m = Chem.MolFromSmiles(text)
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        return None


def lookup(user_text, catalogue):
    """Find molecules for a typed formula or SMILES.

    `catalogue`: one row per molecule with columns molecule (key = SMILES), exomol_name, formula.
    Returns (matches, suggestions, error): lists of molecule keys and a plain error message (or None).
    Matches, in this order (no repeats):
      1. ExoMol name typed exactly ('CO' -> carbon monoxide);
      2. same element counts as a typed formula, in any order ('CH2O' -> formaldehyde, 'OH2' -> water);
         ExoMol-referenced molecules first;
      3. same molecule as a typed SMILES ('CO' -> methanol, 'OC' -> methanol).
    So text that is both a formula and a SMILES ('CO') returns every molecule it can mean.
    If nothing matches: up to 5 suggestions (case-insensitive / close ExoMol names, then molecules with the same
    set of elements), and the formula error if the text is neither a formula nor a SMILES."""
    text = ''.join(str(user_text).split())
    cat = catalogue
    matches = list(cat.molecule[cat.exomol_name == text]) if text else []
    error = None
    try:
        want = parse_formula(text)
        f = cat[cat.formula == hill_formula(want)]
        matches += list(f.sort_values(['exomol_name', 'molecule'], key=lambda c: c if c.name == 'molecule'
                                      else (c == '')).molecule)
    except FormulaError as e:
        want, error = None, str(e)
    smi = canonical_smiles(text)
    if smi is not None:
        matches += list(cat.molecule[cat.molecule == smi])
    seen, out = set(), []
    for m in matches:
        if m not in seen:
            seen.add(m); out.append(m)
    if out:
        return out, [], None
    if smi is not None:
        error = None                                   # valid SMILES, just not in the database
    ex = cat[cat.exomol_name != '']
    names = list(ex.exomol_name)
    by_name = dict(zip(ex.exomol_name, ex.molecule))
    sugg = [by_name[n] for n in names if n.lower() == text.lower()]
    sugg += [by_name[n] for n in difflib.get_close_matches(text, names, n=5, cutoff=0.5)]
    if want:
        same = cat[cat.formula.map(lambda fm: set(parse_formula(fm)) == set(want))]
        sugg += list(same.sort_values('exomol_name', key=lambda c: c == '').molecule[:5])
    seen, res = set(), []
    for m in sugg:
        if m not in seen:
            seen.add(m); res.append(m)
    return [], res[:5], error
