"""Prespecified noiseless regression designs. Sampling starts uniform."""

from __future__ import annotations

from experiments.study3_regression.stage2.trees import ATOMS as FOUR_ATOMS
from experiments.study3_regression.stage2.trees import RESPONSE as FOUR_RESPONSE


def binary_atoms(n_features):
    """Atoms in lexicographic order, with the last feature changing fastest."""
    atoms = []
    for index in range(1 << n_features):
        bits = []
        for feature in range(n_features - 1, -1, -1):
            bits.append((index >> feature) & 1)
        atoms.append(tuple(bits))
    return tuple(atoms)


def _response_a(atom):
    x1, x2, _x3 = atom
    if x1 == 0:
        return -2.0
    if x2 == 0:
        return 1.0
    return 3.0


def _response_b(atom):
    x1, x2, x3 = atom
    if x1 == 0 and x2 == 0:
        return -3.0
    if x1 == 0 and x2 == 1:
        return -1.0
    if x1 == 1 and x3 == 0:
        return 1.0
    if x1 == 1 and x3 == 1:
        return 4.0
    raise ValueError(atom)


def make_design(name):
    if name == "four":
        atoms = FOUR_ATOMS
        response = FOUR_RESPONSE
    elif name == "design_a":
        atoms = binary_atoms(3)
        response = tuple(_response_a(atom) for atom in atoms)
    elif name == "design_b":
        atoms = binary_atoms(3)
        response = tuple(_response_b(atom) for atom in atoms)
    else:
        raise ValueError(name)
    uniform = tuple(1.0 / len(atoms) for _ in atoms)
    return {
        "name": name,
        "atoms": atoms,
        "response": response,
        "uniform": uniform,
        "n_features": len(atoms[0]),
    }


FOUR_POPULATIONS = {
    "uniform": (0.25, 0.25, 0.25, 0.25),
    "mass_on_00": (0.7, 0.1, 0.1, 0.1),
    "mass_on_11": (0.1, 0.1, 0.1, 0.7),
    "mass_on_x1_0": (0.4, 0.4, 0.1, 0.1),
    "mass_on_x1_1": (0.15, 0.15, 0.35, 0.35),
}

EPSILONS = (0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.00)
