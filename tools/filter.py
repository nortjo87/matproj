from tqdm import tqdm
from pymatgen.core import Composition, Element
from pymatgen.symmetry.groups import SpaceGroup
from pymatgen.analysis.local_env import CrystalNN

X_SITE_ALLOWED = {
    "O", "F", "Cl", "Br", "I",
    "S", "Se", "Te",
    "N"  
}
BAD_B_SITE = {}
RADIOACTIVE_ELEMENTS = {
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra"
}
SMALL_CATIONS = {"Be"}
WEIRD_COMBO = {"Ag"}

ALLOWED_SG_NUMBERS = {
    # Cubic (ideal + related)
    221, 225, 227,

    # Tetragonal (distorted perovskite)
    140, 141, 139,

    # Orthorhombic (sangat umum)
    62, 63, 64,

    # Trigonal / Rhombohedral
    167, 166, 160, 161,

    # Monoclinic (hasil relax sering jatuh sini)
    14, 15,

    # Triclinic (fallback, paling longgar)
    2
}

HALIDE = {"F", "Cl", "Br", "I"}
OXIDE_BAD_B = {"Si", "Ge", "As", "Sb", "Te"}
ANIONS = {"O", "F", "Cl", "Br", "I", "S", "Se", "Te"}
MAX_OX = {
    "Cu": 2,
    "Cr": 4,
    "Mn": 4,
    "Fe": 3,
    "Co": 3,
    "Ni": 3,
    "Mo": 4,
    "V": 4,
}


def _get_formula_from_row(row):
    formula = row.get("formula", None)
    if formula and isinstance(formula, str):
        return formula
    return row.get("Full_Formula", "")


def step1_filter_abx3(df):
    selected = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Step 1: ABX3"):
        try:
            comp = Composition(_get_formula_from_row(row)).reduced_composition
            el_amt = {str(el): amt for el, amt in comp.get_el_amt_dict().items()}
            vals = sorted(el_amt.values())

            if len(vals) == 3 and round(vals[0]) == 1 and round(vals[1]) == 1 and round(vals[2]) == 3:
                selected.append(idx)
        except Exception:
            continue

    return df.loc[selected].copy()


def step2_filter_anion(df):
    selected = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Step 2: Looser Filter"):
        try:
            comp = Composition(_get_formula_from_row(row)).reduced_composition
            el_amt = {str(el): amt for el, amt in comp.get_el_amt_dict().items()}

            # ===== MINIMAL 3 UNSUR =====
            if len(el_amt) < 3:
                continue

            # ===== SORT BERDASARKAN JUMLAH =====
            sorted_el = sorted(el_amt.items(), key=lambda x: x[1], reverse=True)

            # Ambil X = jumlah terbesar
            x_element = sorted_el[0][0]

            # Ambil 2 berikutnya sebagai A dan B
            other_elements = [el for el, _ in sorted_el[1:3]]

            if len(other_elements) != 2:
                continue

            # ===== FILTER ANION =====
            if x_element not in X_SITE_ALLOWED:
                continue

            # ===== BAD B SITE (minimal restriction) =====
            if any(el in BAD_B_SITE for el in other_elements):
                continue

            # ===== RADIOAKTIF =====
            if any(el in RADIOACTIVE_ELEMENTS for el in el_amt.keys()):
                continue

            # ===== SMALL CATION =====
            if any(el in SMALL_CATIONS for el in other_elements):
                continue

            selected.append(idx)

        except Exception:
            continue

    return df.loc[selected].copy()


def step3_filter_charge_neutral(df):
    selected = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Step 3: Charge neutrality"):
        try:
            comp = Composition(_get_formula_from_row(row))
            guesses = comp.oxi_state_guesses()

            if not guesses:
                continue

            el_amt = {str(el): amt for el, amt in comp.get_el_amt_dict().items()}

            for guess in guesses:
                guess = {str(el): oxi for el, oxi in guess.items()}

                total = sum(guess[el] * el_amt[el] for el in el_amt)

                if abs(total) > 1e-6:
                    continue

                x_el = [el for el, amt in el_amt.items() if abs(amt - 3) < 1e-6]
                if len(x_el) != 1:
                    continue
                x_el = x_el[0]

                ab_el = [el for el in el_amt if el != x_el]

                if guess.get(x_el, 0) >= 0:
                    continue

                if not all(guess.get(el, 0) > 0 for el in ab_el):
                    continue

                if any(abs(oxi) > 5 for oxi in guess.values()):
                    continue

                selected.append(idx)
                break
        except Exception:
            continue

    return df.loc[selected].copy()


def step4_filter_spacegroup(df):
    selected = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Step 4: Space Group"):
        try:
            sg_symbol = row.get("space_group", "")
            if not sg_symbol:
                continue

            sg = SpaceGroup(sg_symbol)
            if sg.int_number in ALLOWED_SG_NUBMERS:
                selected.append(idx)
        except Exception:
            print(f"Error processing row {idx}: {sg.int_number}-{type(sg.int_number)}")
            continue

    return df.loc[selected].copy()


def step5_adaptive_perovskite_filter(df):
    selected = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Step 5: Adaptive filter"):
        try:
            comp = Composition(_get_formula_from_row(row)).reduced_composition
            el_amt = {str(el): amt for el, amt in comp.get_el_amt_dict().items()}

            x_element = None
            other_elements = []

            for el, amt in el_amt.items():
                if round(amt) == 3:
                    x_element = el
                elif round(amt) == 1:
                    other_elements.append(el)

            if x_element is None or len(other_elements) != 2:
                continue

            if x_element == "O":
                if any(el in OXIDE_BAD_B for el in other_elements):
                    continue
                if not any(Element(el).is_transition_metal for el in other_elements):
                    continue
            elif x_element in HALIDE:
                if any(not Element(el).is_metal for el in other_elements):
                    continue
            else:
                continue

            selected.append(idx)
        except Exception:
            continue

    return df.loc[selected].copy()


def step6_filter_oxidation(df):
    selected = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Step 6: Oxidation + A/B sanity"):
        try:
            comp = Composition(_get_formula_from_row(row)).reduced_composition
            guesses = comp.oxi_state_guesses()

            if not guesses:
                continue

            keep = False

            for guess in guesses:
                guess = {str(el): oxi for el, oxi in guess.items()}
                valid = True

                cations = []
                radii = []

                for el_str, oxi in guess.items():
                    if el_str in ANIONS:
                        if oxi >= 0:
                            valid = False
                            break
                    else:
                        if oxi <= 0:
                            valid = False
                            break

                        cations.append(el_str)

                        r = Element(el_str).atomic_radius
                        if r is None:
                            valid = False
                            break
                        radii.append(r)

                        if el_str in MAX_OX and oxi > MAX_OX[el_str]:
                            valid = False
                            break

                if not valid:
                    continue

                if len(cations) != 2:
                    continue

                rA, rB = sorted(radii, reverse=True)
                if abs(rA - rB) < 0.2:
                    continue

                keep = True
                break

            if keep:
                selected.append(idx)
        except Exception:
            continue

    return df.loc[selected].copy()
from pymatgen.core.periodic_table import Element
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core.composition import Composition
import numpy as np
from tqdm import tqdm


def _resolve_B_site(row, el_amt, X):
    """
    Resolve which element occupies the B site for this compound.

    Preference order:
    1. If your dataframe already has a 'B_site' column from the
       Goldschmidt t-factor labeling step (Section 3.1), USE THAT.
       This keeps B-site identity consistent with the rA/rB you
       already used to compute t — don't let this function silently
       re-derive a different B assignment than what your t-factor
       labels are based on.
    2. Otherwise, fall back to average ionic radius: the smaller of
       the two non-X elements is treated as B.

       NOTE: pymatgen's average_ionic_radius can be 0/None for some
       elements (H included, depending on the data table version) —
       this fallback intentionally SKIPS (returns None) rather than
       guessing when radius data is missing, so you don't get a
       silently wrong B assignment.
    """
    if "B_site" in row and isinstance(row["B_site"], str) and row["B_site"]:
        return row["B_site"]

    candidates = [el for el in el_amt if el != X]
    if len(candidates) != 2:
        return None

    try:
        r0 = Element(candidates[0]).average_ionic_radius
        r1 = Element(candidates[1]).average_ionic_radius
    except Exception:
        return None

    if not r0 or not r1:
        return None

    return candidates[1] if r0 >= r1 else candidates[0]


def step7_filter_octahedral(df, bond_length_cv_threshold=None):
    """
    Screen ABX3 compounds containing a genuine BX6 octahedral
    environment AT THE B-SITE SPECIFICALLY (fixes the previous
    version, which accepted a match if EITHER A or B looked
    octahedral, since both were lumped into the same `AB` check).

    Criteria:
    - Reduced composition must be ABX3
    - The site identified as B (see _resolve_B_site) must have
      CN between 5 and 7 (CrystalNN may not always return exactly 6)
    - At least 5 of those neighbors must be X
    - (optional) bond-length coefficient of variation (CV) below
      `bond_length_cv_threshold`. A genuine BX6 octahedron has
      fairly uniform B-X bond lengths; an off-centered/artefactual
      site (typical failure mode for small atoms like H, which can
      register CN=6 via one short covalent-like bond + five long,
      essentially non-bonding contacts) shows a large CV. Leave as
      None to only compute/report CV without filtering on it.

    Returns
    -------
    pd.DataFrame with two extra diagnostic columns:
    - 'B_site_element'        : element actually checked as B
    - 'B_site_bond_length_cv' : bond-length CV for that B site
                                  (NaN if not computed)
    """

    cnn = CrystalNN()
    selected = []
    b_elements = {}
    bond_cvs = {}

    for idx, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Step 7: BX6 Octahedral (B-site specific)"
    ):
        try:
            comp = Composition(
                _get_formula_from_row(row)
            ).reduced_composition

            el_amt = comp.get_el_amt_dict()

            if len(el_amt) != 3:
                continue

            amounts = sorted(round(v) for v in el_amt.values())
            if amounts != [1, 1, 3]:
                continue

            X = None
            for el, amt in el_amt.items():
                if round(amt) == 3:
                    X = el
                    break

            if X is None:
                continue

            # --- FIX: explicitly resolve which element is B,
            #          instead of accepting a match on A OR B ---
            B_site = _resolve_B_site(row, el_amt, X)
            if B_site is None:
                continue

            structure = row["structure"]
            found_bx6 = False
            best_cv = np.nan

            for i, site in enumerate(structure):

                # Only inspect sites actually occupied by the
                # B-site element (also skip disordered/partial-
                # occupancy sites, which specie.symbol can misread)
                if not site.is_ordered or site.specie.symbol != B_site:
                    continue

                try:
                    nn = cnn.get_nn_info(structure, i)
                except Exception:
                    continue

                cn = len(nn)
                if not (5 <= cn <= 7):
                    continue

                x_neighbors = [
                    n for n in nn
                    if n["site"].specie.symbol == X
                ]
                if len(x_neighbors) < 5:
                    continue

                # Diagnostic: bond-length coefficient of variation.
                dists = np.array([
                    site.distance(n["site"]) for n in x_neighbors
                ])
                cv = dists.std() / dists.mean() if dists.mean() > 0 else np.nan

                if bond_length_cv_threshold is not None and (
                    np.isnan(cv) or cv > bond_length_cv_threshold
                ):
                    continue

                found_bx6 = True
                best_cv = cv
                break

            if found_bx6:
                selected.append(idx)
                b_elements[idx] = B_site
                bond_cvs[idx] = best_cv

        except Exception:
            continue

    out = df.loc[selected].copy()
    out["B_site_element"] = out.index.map(b_elements)
    out["B_site_bond_length_cv"] = out.index.map(bond_cvs)
    return out


import re
from tqdm import tqdm

def step8_filter_abx3_roles(df):
    """
    Keep only formulas written as:

        A1 B1 X3

    Example accepted:
        Ba1 Ti1 O3
        Cs1 Pb1 Br3

    Example rejected:
        Al1 Fe3 B1
        O3 Ba1 Ti1
        Ti1 O3 Ba1
    """

    selected = []

    pattern = re.compile(r'([A-Z][a-z]*)(\d+)')

    for idx, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Step 8: ABX3 Formula Order"
    ):
        try:
            formula = str(row["Full_Formula"]).strip()

            matches = pattern.findall(formula)

            if len(matches) != 3:
                continue

            amounts = [int(n) for _, n in matches]

            if amounts == [1, 1, 3]:
                selected.append(idx)

        except Exception:
            continue

    return df.loc[selected].copy()


def filter_all(df):
    """Apply all filtering steps sequentially."""
    df = step1_filter_abx3(df)
    # df = step2_filter_anion(df)
    # df = step3_filter_charge_neutral(df)
    df = step4_filter_spacegroup(df)
    # df = step5_adaptive_perovskite_filter(df)
    # df = step6_filter_oxidation(df)
    return df


