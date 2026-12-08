"""Project configuration, paths, constants, and validation schemas."""

from __future__ import annotations

from pathlib import Path

PROJECT_TITLE = "Residual Regression for Superconductor Temperatures"
DEFAULT_SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
TRAIN_CSV_PATH = DATASET_DIR / "train.csv"
UNIQUE_M_CSV_PATH = DATASET_DIR / "unique_m.csv"

EXPECTED_SHA256 = {
    "train.csv": "4dfb6e3a1f6ffd969e5a5e42f093c4800d1e2a6c8b1e309f8fcd9f23d86952f3",
    "unique_m.csv": "b68ae6b55ea8581eff8b1ffba073a899db7e2d2f7f3b781bb0802f643f51e5f7",
}

TARGET_COL = "critical_temp"
MATERIAL_COL = "material"

# 86 chemical element columns in unique_m.csv (H through Rn)
ELEMENT_COLS = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
]

# Standard atomic masses (IUPAC) for aggregate feature consistency check
ATOMIC_MASSES = {
    "H": 1.00794, "He": 4.002602, "Li": 6.941, "Be": 9.012182, "B": 10.811,
    "C": 12.0107, "N": 14.0067, "O": 15.9994, "F": 18.9984032, "Ne": 20.1797,
    "Na": 22.98976928, "Mg": 24.305, "Al": 26.9815386, "Si": 28.0855, "P": 30.973762,
    "S": 32.065, "Cl": 35.453, "Ar": 39.948, "K": 39.0983, "Ca": 40.078,
    "Sc": 44.955912, "Ti": 47.867, "V": 50.9415, "Cr": 51.9961, "Mn": 54.938045,
    "Fe": 55.845, "Co": 58.933195, "Ni": 58.6934, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.64, "As": 74.9216, "Se": 78.96, "Br": 79.904,
    "Kr": 83.798, "Rb": 85.4678, "Sr": 87.62, "Y": 88.90585, "Zr": 91.224,
    "Nb": 92.90638, "Mo": 95.96, "Tc": 98.0, "Ru": 101.07, "Rh": 102.9055,
    "Pd": 106.42, "Ag": 107.8682, "Cd": 112.411, "In": 114.818, "Sn": 118.71,
    "Sb": 121.76, "Te": 127.6, "I": 126.90447, "Xe": 131.293, "Cs": 132.9054519,
    "Ba": 137.327, "La": 138.90547, "Ce": 140.116, "Pr": 140.90765, "Nd": 144.242,
    "Pm": 145.0, "Sm": 150.36, "Eu": 151.964, "Gd": 157.25, "Tb": 158.92535,
    "Dy": 162.5, "Ho": 164.93032, "Er": 167.259, "Tm": 168.93421, "Yb": 173.054,
    "Lu": 174.9668, "Hf": 178.49, "Ta": 180.94788, "W": 183.84, "Re": 186.207,
    "Os": 190.23, "Ir": 192.217, "Pt": 195.084, "Au": 196.966569, "Hg": 200.59,
    "Tl": 204.3833, "Pb": 207.2, "Bi": 208.9804, "Po": 209.0, "At": 210.0,
    "Rn": 222.0,
}

TEMP_REGIME_BINS = [
    ("< 10 K (Low-Tc)", 0.0, 10.0),
    ("10–30 K (Conventional)", 10.0, 30.0),
    ("30–77 K (Intermediate)", 30.0, 77.0),
    (">= 77 K (High-Tc / LN2)", 77.0, float("inf")),
]

GROUP_SUPPORT_BINS = [
    ("Singleton (1)", 1, 1),
    ("Small (2–5)", 2, 5),
    ("Medium (6–20)", 6, 20),
    ("Large (> 20)", 21, 10**9),
]


def get_artifacts_dir(smoke: bool = False) -> Path:
    """Return root artifacts directory (separated for smoke runs)."""
    base = ROOT_DIR / "artifacts"
    return base / "smoke" if smoke else base
