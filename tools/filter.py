from tqdm import tqdm
from pymatgen.core import Composition, Element
from pymatgen.symmetry.groups import SpaceGroup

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


def filter_all(df):
    """Apply all filtering steps sequentially."""
    df = step1_filter_abx3(df)
    # df = step2_filter_anion(df)
    # df = step3_filter_charge_neutral(df)
    df = step4_filter_spacegroup(df)
    # df = step5_adaptive_perovskite_filter(df)
    # df = step6_filter_oxidation(df)
    return df


