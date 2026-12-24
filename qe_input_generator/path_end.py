"""The ends of a reaction path (neb.x), read from structure files.

The start is the structure of the dialog, or a file of its own (:func:`start_cell`).
The end is a CIF, a POSCAR / CONTCAR or an XYZ file with the same atoms. What the neb.x input needs is the displacement of each
atom, taken through its nearest periodic image, so that the straight path neb.x
starts from is the short one.

An XYZ file has no cell. It is laid over a drawn molecule by the rotation and
translation that bring the two closest, which leaves the internal motion only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .cell_model import (
    Cell,
    CellAtom,
    cell_from_molecule,
    lattice_parameters,
    normalize_element,
    parse_cif_file,
    sorted_by_species,
)

#: Cells that differ by more than this (A, any vector component) are different cells.
CELL_TOLERANCE = 0.01
#: No two atoms come this close (A) on a sensible path.
MIN_DISTANCE = 0.5
#: Structures closer than this (A, largest atom) are the same one.
MIN_DISPLACEMENT = 0.01


@dataclass(frozen=True)
class EndStructure:
    species: Tuple[str, ...]  # one per atom, file order
    coords: np.ndarray  # (n, 3): fractional with a lattice, Cartesian (A) without
    lattice: Optional[np.ndarray] = None


def _numbers(line: str, count: int = 3) -> List[float]:
    values = [float(v) for v in line.split()[:count]]
    if len(values) < count or not np.isfinite(values).all():
        raise ValueError(line)
    return values


def _read_poscar(lines: Sequence[str], name: str) -> EndStructure:
    """A VASP 5+ POSCAR or CONTCAR (species names on line 6)."""
    try:
        scale = np.array([float(v) for v in lines[1].split()[:1]])
        try:
            scale = np.array(_numbers(lines[1]))  # one factor for each of x, y, z
        except ValueError:
            pass
        lattice = np.array([_numbers(lines[2 + i]) for i in range(3)])
        volume = abs(float(np.linalg.det(lattice)))
        if not len(scale) or volume < 1e-9 or (len(scale) == 3 and scale.min() <= 0):
            raise ValueError("lattice")
        if scale[0] < 0:  # a single negative scale is the cell volume
            scale = (-scale / volume) ** (1.0 / 3.0)
        lattice = lattice * scale
        names = lines[5].split()
        if not names or not names[0][0].isalpha():
            raise ValueError("species")
        counts = [int(v) for v in lines[6].split()[: len(names)]]
        row = 8 if lines[7].strip()[:1] in ("s", "S") else 7
        cartesian = lines[row].strip()[:1] in ("c", "C", "k", "K")
        coords = np.array([_numbers(lines[row + 1 + i]) for i in range(sum(counts))])
    except (ValueError, IndexError):
        raise ValueError(
            f"{name} is not a CIF, XYZ or POSCAR file (a POSCAR needs its species line)."
        ) from None
    if cartesian:
        coords = coords * scale @ np.linalg.inv(lattice)
    species = tuple(
        normalize_element(name.split("/")[0].split("_")[0])
        for name, count in zip(names, counts)
        for _ in range(count)
    )
    return EndStructure(species, coords, lattice)


def _read_xyz(lines: Sequence[str], name: str) -> EndStructure:
    try:
        count = int(lines[0].split()[0])
        rows = [line.split() for line in lines[2 : 2 + count]]
        coords = np.array([_numbers(" ".join(row[1:4])) for row in rows])
        if count < 1 or len(rows) < count:
            raise ValueError("count")
        species = tuple(normalize_element(row[0]) for row in rows)
    except (ValueError, IndexError):
        raise ValueError(f"{name} is not a readable XYZ file.") from None
    return EndStructure(species, coords)


def _read_lines(path: str, which: str) -> List[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read().splitlines()
    except OSError as exc:
        raise ValueError(f"The {which} structure cannot be read: {exc}") from None


def start_cell(path: str, padding: Union[float, Sequence[float]] = 6.0, cubic: bool = False) -> Cell:
    """The first structure of the path from a file. An XYZ molecule gets a vacuum box."""
    name = os.path.basename(path)
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".cif":
        try:
            return parse_cif_file(path)
        except OSError as exc:
            raise ValueError(f"The start structure cannot be read: {exc}") from None
    lines = _read_lines(path, "start")
    if suffix == ".xyz":
        start = _read_xyz(lines, name)
        return cell_from_molecule(start.species, start.coords, padding=padding, cubic=cubic, name=name)
    start = _read_poscar(lines, name)
    lengths, angles = lattice_parameters(start.lattice)
    atoms = tuple(
        CellAtom(f"{element}{index + 1}", element, fract, fract @ start.lattice)
        for index, (element, fract) in enumerate(zip(start.species, start.coords))
    )
    return Cell(name, lengths, angles, start.lattice, atoms)


def read_end_structure(path: str) -> EndStructure:
    name = os.path.basename(path)
    suffix = os.path.splitext(path)[1].lower()
    try:
        if suffix == ".cif":
            cell = parse_cif_file(path)
            return EndStructure(
                tuple(atom.element for atom in cell.atoms),
                np.array([np.asarray(atom.fract, dtype=float) for atom in cell.atoms]),
                np.asarray(cell.lattice, dtype=float),
            )
    except OSError as exc:
        raise ValueError(f"The end structure cannot be read: {exc}") from None
    lines = _read_lines(path, "end")
    return _read_xyz(lines, name) if suffix == ".xyz" else _read_poscar(lines, name)


def _standard(lattice: np.ndarray) -> np.ndarray:
    """The lattice turned so that a lies along x and b in the xy plane."""
    return np.linalg.cholesky(lattice @ lattice.T)


def _check_same_cell(here: np.ndarray, there: np.ndarray) -> None:
    """Fractional coordinates mean the same positions in the same cell only, however turned."""
    if np.abs(here - there).max() <= CELL_TOLERANCE:
        return
    if np.abs(_standard(here) - _standard(there)).max() <= CELL_TOLERANCE:
        return
    lengths = [
        " ".join(f"{value:.3f}" for value in np.linalg.norm(lattice, axis=1))
        for lattice in (there, here)
    ]
    raise ValueError(
        f"The end structure has another cell (a, b, c = {lengths[0]} A) than the start "
        f"({lengths[1]} A). neb.x keeps one cell for the whole path: use the same cell for both, "
        "or an XYZ file for a molecule."
    )


_NEIGHBOURS = np.array(
    # the unshifted image first, so that it wins a tie
    sorted(np.ndindex(3, 3, 3), key=lambda n: n != (1, 1, 1)), dtype=float
) - 1.0


def _nearest_image(delta: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Each fractional displacement through its shortest periodic image, in a skewed cell too."""
    delta = delta - np.round(delta)
    choices = delta[:, None, :] + _NEIGHBOURS[None, :, :]
    lengths = np.linalg.norm(choices @ lattice, axis=2)
    lengths[:, 0] -= 1e-6
    return choices[np.arange(len(delta)), np.argmin(lengths, axis=1)]


def _superposed(moving: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``moving`` rotated and translated as closely as possible onto ``target``."""
    centre, goal = moving.mean(axis=0), target.mean(axis=0)
    u, _s, vt = np.linalg.svd((moving - centre).T @ (target - goal))
    flip = np.diag([1.0, 1.0, -1.0 if np.linalg.det(u @ vt) < 0 else 1.0])  # no mirror image
    return (moving - centre) @ (u @ flip @ vt) + goal


def _order(cell: Cell, end: EndStructure) -> List[int]:
    """Rows of ``end`` in the order the input lists the atoms (sorted by species)."""
    atoms, _ = sorted_by_species(cell)
    if end.species == tuple(atom.element for atom in atoms):
        return list(range(len(atoms)))
    if end.species == tuple(atom.element for atom in cell.atoms):
        position = {id(atom): index for index, atom in enumerate(cell.atoms)}
        return [position[id(atom)] for atom in atoms]
    raise ValueError(
        "The end structure does not have the same atoms in the same order as the start "
        f"({len(end.species)} atoms there, {len(atoms)} in the start)."
    )


def displacement(cell: Cell, end: EndStructure) -> np.ndarray:
    """Fractional displacement start -> end per atom, in the order of the pw.x input."""
    order = _order(cell, end)
    lattice = np.asarray(cell.lattice, dtype=float)
    atoms, _ = sorted_by_species(cell)
    fract = np.array([np.asarray(atom.fract, dtype=float) for atom in atoms])
    coords = np.asarray(end.coords, dtype=float)[order]
    if end.lattice is not None:
        _check_same_cell(lattice, np.asarray(end.lattice, dtype=float))
        delta = _nearest_image(coords - fract, lattice)
    elif cell.source != "molecule":
        raise ValueError(
            "An XYZ file has no cell, so it can only end the path of a molecule in a "
            "vacuum box, drawn or from an XYZ file. Choose a CIF or a POSCAR for this start."
        )
    else:
        start = fract @ lattice
        delta = (_superposed(coords, start) - start) @ np.linalg.inv(lattice)
    if np.linalg.norm(delta @ lattice, axis=1).max() < MIN_DISPLACEMENT:
        raise ValueError("The end structure is the same as the start; there is no path between them.")
    return delta


def check_path(cell: Cell, delta: np.ndarray, count: int) -> None:
    """Refuse a straight path of ``count`` images on which two atoms run into each other."""
    atoms, _ = sorted_by_species(cell)
    lattice = np.asarray(cell.lattice, dtype=float)
    fract = np.array([np.asarray(atom.fract, dtype=float) for atom in atoms])
    first, second = np.triu_indices(len(atoms), k=1)
    if not len(first):
        return

    def distances(step):
        moved = fract + delta * step
        gap = moved[first] - moved[second]
        return np.linalg.norm((gap - np.round(gap)) @ lattice, axis=1)

    apart = distances(0.0) >= MIN_DISTANCE  # overlaps of the start have their own warning
    for step in [index / (count - 1) for index in range(1, count)] + [0.5]:
        gaps = np.where(apart, distances(step), np.inf)
        pair = int(np.argmin(gaps))
        if gaps[pair] < MIN_DISTANCE:
            i, j = int(first[pair]), int(second[pair])
            raise ValueError(
                f"On the straight path atoms {i + 1} ({atoms[i].element}) and {j + 1} "
                f"({atoms[j].element}) come within {gaps[pair]:.2f} A of each other. Atoms of the "
                "same element may be in another order in the two structures: list them in the "
                "same order."
            )
