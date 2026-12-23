import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qe_input_generator import cell_model as cm  # noqa: E402
from qe_input_generator import writer  # noqa: E402


@pytest.fixture
def molecule_cell():
    return cm.cell_from_molecule(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        padding=6.0,
    )


@pytest.fixture
def bulk_cell():
    lengths, angles = (4.0, 4.0, 4.0), (90.0, 90.0, 90.0)
    lattice = cm.cell_vectors(lengths, angles)
    atom = cm.CellAtom("Cu1", "Cu", np.zeros(3), np.zeros(3))
    return cm.Cell("sc", lengths, angles, lattice, (atom,), source="cif")


@pytest.fixture
def slab_cell():
    """A slab as it arrives from the Slab Builder: a CIF with a vacuum layer."""
    lengths, angles = (4.0, 4.0, 20.0), (90.0, 90.0, 90.0)
    lattice = cm.cell_vectors(lengths, angles)
    atoms = tuple(
        cm.CellAtom(
            f"Cu{index + 1}",
            "Cu",
            np.array([0.0, 0.0, height / 20.0]),
            np.array([0.0, 0.0, height]),
        )
        for index, height in enumerate((0.0, 2.0, 4.0))
    )
    return cm.Cell("slab", lengths, angles, lattice, atoms, source="cif")


def joined(messages):
    return " | ".join(messages)


# -- Quantum ESPRESSO -------------------------------------------------------


def test_no_warnings_for_a_sane_bulk_run(bulk_cell):
    assert writer.validate(bulk_cell, {"kmesh": [8, 8, 8]}) == []


def test_molecule_with_a_dense_mesh_is_flagged(molecule_cell):
    assert "gamma" in joined(writer.validate(molecule_cell, {"kmesh": [4, 4, 4]}))


def test_slab_sampled_through_the_vacuum(slab_cell):
    messages = writer.validate(
        slab_cell, {"kmesh": [6, 6, 6], "slab_kpoints_c1": False}
    )
    assert "vacuum direction" in joined(messages)


def test_slab_rule_silences_the_warning(slab_cell):
    messages = writer.validate(slab_cell, {"kmesh": [6, 6, 6], "slab_kpoints_c1": True})
    assert "vacuum direction" not in joined(messages)


def test_slab_kpoint_rule_reaches_the_input(slab_cell):
    text = writer.build_input(slab_cell, {"kmesh": [6, 6, 6]})
    assert "6 6 1" in text


def test_slab_kpoint_rule_zeroes_the_third_shift(slab_cell):
    text = writer.build_input(slab_cell, {"kmesh": [6, 6, 6], "kshift": [1, 1, 1]})
    assert "6 6 1  1 1 0" in text


def test_low_ecutrho_ratio(bulk_cell):
    messages = writer.validate(
        bulk_cell, {"kmesh": [8, 8, 8], "ecutrho_auto": False, "ecutrho": 100.0, "ecutwfc": 60.0}
    )
    assert "ecutrho" in joined(messages)


def test_low_ecutwfc(bulk_cell):
    assert "ecutwfc" in joined(writer.validate(bulk_cell, {"kmesh": [8, 8, 8], "ecutwfc": 20.0}))


def test_nscf_reminds_about_the_charge_density(bulk_cell):
    messages = writer.validate(bulk_cell, {"kmesh": [8, 8, 8], "calculation": "nscf"})
    assert "previous scf" in joined(messages)


def test_vc_relax_pulay(bulk_cell):
    messages = writer.validate(
        bulk_cell, {"kmesh": [8, 8, 8], "calculation": "vc-relax", "ecutwfc": 40.0}
    )
    assert "Pulay" in joined(messages)


def test_fixed_occupations_on_a_slab(slab_cell):
    messages = writer.validate(slab_cell, {"kmesh": [6, 6, 1], "occupations": "fixed"})
    assert "Fixed occupations" in joined(messages)


def test_tetrahedra_force_warning(bulk_cell):
    messages = writer.validate(bulk_cell, {"calculation": "relax", "kmesh": [8, 8, 8], "occupations": "tetrahedra"})
    assert "Tetrahedron occupations" in joined(messages)


def test_charged_molecule_suggests_an_isolated_correction(molecule_cell):
    messages = writer.validate(
        molecule_cell, {"kpoint_mode": "Gamma point only", "tot_charge": -1.0}
    )
    assert "makov-payne" in joined(messages)


def test_missing_pseudo_is_reported(bulk_cell):
    messages = writer.validate(
        bulk_cell, {"kmesh": [8, 8, 8], "pseudo_files": {"Fe": "Fe.UPF"}}
    )
    assert "No pseudopotential file" in joined(messages)


def test_resolved_pseudo_is_quiet(bulk_cell):
    messages = writer.validate(
        bulk_cell, {"kmesh": [8, 8, 8], "pseudo_files": {"Cu": "Cu.UPF"}}
    )
    assert "No pseudopotential file" not in joined(messages)


def test_nbnd_and_charge_reach_the_input(bulk_cell):
    text = writer.build_input(bulk_cell, {"nbnd": 40, "tot_charge": -1.0})
    assert "nbnd" in text
    assert "tot_charge" in text


def test_nbnd_zero_is_omitted(bulk_cell):
    assert "nbnd" not in writer.build_input(bulk_cell, {"nbnd": 0})


# -- structure faults reach the QE warnings ---------------------------------


def test_a_partially_occupied_cif_is_flagged(bulk_cell):
    disordered = cm.Cell(
        bulk_cell.name,
        bulk_cell.lengths,
        bulk_cell.angles,
        bulk_cell.lattice,
        (cm.CellAtom("Fe1", "Fe", np.zeros(3), np.zeros(3), 0.5),),
        source="cif",
    )
    assert "partially occupied" in joined(writer.validate(disordered, {"kmesh": [8, 8, 8]}))


def test_a_left_handed_lattice_is_flagged():
    lattice = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, -4.0]])
    cell = cm.Cell("lh", (4.0, 4.0, 4.0), (90.0, 90.0, 90.0), lattice, ())
    assert "left-handed" in joined(writer.validate(cell, {"kmesh": [8, 8, 8]}))


# -- assume_isolated --------------------------------------------------------


def test_a_charged_molecule_without_a_correction_is_flagged(molecule_cell):
    messages = joined(writer.validate(molecule_cell, {"tot_charge": -1.0, "kpoint_mode": "Gamma point only"}))
    assert "assume_isolated" in messages


def test_a_charged_molecule_with_a_correction_is_not_flagged(molecule_cell):
    messages = joined(
        writer.validate(
            molecule_cell,
            {
                "tot_charge": -1.0,
                "assume_isolated": "makov-payne",
                "kpoint_mode": "Gamma point only",
            },
        )
    )
    assert "assume_isolated" not in messages


def test_makov_payne_on_a_crystal_is_flagged(bulk_cell):
    messages = joined(
        writer.validate(bulk_cell, {"assume_isolated": "makov-payne", "kmesh": [8, 8, 8]})
    )
    assert "isolated cluster" in messages


def test_two_d_correction_without_a_slab_is_flagged(bulk_cell):
    messages = joined(writer.validate(bulk_cell, {"assume_isolated": "2D", "kmesh": [8, 8, 8]}))
    assert "expects a slab" in messages


def test_two_d_correction_on_a_slab_is_accepted(slab_cell):
    messages = joined(
        writer.validate(slab_cell, {"assume_isolated": "2D", "kmesh": [8, 8, 1]})
    )
    assert "expects a slab" not in messages


def test_martyna_tuckerman_reminds_about_the_box_size(molecule_cell):
    messages = joined(
        writer.validate(
            molecule_cell,
            {"assume_isolated": "martyna-tuckerman", "kpoint_mode": "Gamma point only"},
        )
    )
    assert "twice the size" in messages


def test_spin_polarisation_with_zero_moment_is_flagged(bulk_cell):
    messages = joined(
        writer.validate(bulk_cell, {"nspin": True, "starting_magnetization": 0.0, "kmesh": [8, 8, 8]})
    )
    assert "non-magnetic" in messages


def test_spin_polarisation_with_a_moment_is_not_flagged(bulk_cell):
    messages = joined(
        writer.validate(bulk_cell, {"nspin": True, "starting_magnetization": 0.5, "kmesh": [8, 8, 8]})
    )
    assert "non-magnetic" not in messages


def test_scan_warns_about_libxc(bulk_cell):
    assert "libxc" in joined(writer.validate(bulk_cell, {"functional": "SCAN", "kmesh": [8, 8, 8]}))


def test_esm_reports_the_shift_and_a_boundary_that_does_nothing(slab_cell):
    settings = {"assume_isolated": "esm", "kmesh": [8, 8, 1]}
    assert "middle of the slab at z = 0" in joined(writer.validate(slab_cell, settings))
    settings["extra_namelists"] = {"SYSTEM": "esm_bc = 'pbc'"}
    messages = joined(writer.validate(slab_cell, settings))
    assert "has no effect" in messages
    assert "z = 0" not in messages


def test_esm_reports_a_tilted_cell(slab_cell):
    from dataclasses import replace

    settings = {"assume_isolated": "esm", "kmesh": [8, 8, 1]}
    assert "tilted" not in joined(writer.validate(slab_cell, settings))
    tilted = replace(slab_cell, lattice=cm.cell_vectors((4.0, 4.0, 20.0), (80.0, 90.0, 90.0)))
    assert "tilted" in joined(writer.validate(tilted, settings))


def test_low_ecutrho_is_called_valid_for_no_pseudopotential(bulk_cell):
    settings = {"kmesh": [8, 8, 8], "ecutrho_auto": False, "ecutrho": 100.0}
    [message] = [m for m in writer.validate(bulk_cell, settings) if "ecutrho" in m]
    assert "too low for every" in message and "only valid" not in message


def test_a_variable_cell_run_of_a_molecule_is_advised_against(molecule_cell, bulk_cell):
    settings = {"calculation": "vc-relax", "kpoint_mode": "Gamma point only"}
    assert "Use relax" in joined(writer.validate(molecule_cell, settings))
    assert "Use md" in joined(writer.validate(molecule_cell, {**settings, "calculation": "vc-md"}))
    assert "Use relax" not in joined(writer.validate(molecule_cell, {**settings, "calculation": "relax"}))
    assert "Use relax" not in joined(writer.validate(bulk_cell, settings))


def test_a_variable_cell_run_of_a_slab_says_that_c_is_kept(slab_cell):
    settings = {"calculation": "vc-relax", "kmesh": [8, 8, 1]}
    assert "only a and b are optimised" in joined(writer.validate(slab_cell, settings))
    settings["extra_namelists"] = {"CELL": "cell_dofree = 'all'"}
    assert "only a and b" not in joined(writer.validate(slab_cell, settings))


def test_pw91_with_d3_is_flagged(bulk_cell):
    settings = {"kmesh": [8, 8, 8], "vdw": "grimme-d3", "functional": "PW91"}
    assert "no parameters for PW91" in joined(writer.validate(bulk_cell, settings))
    typed = {**settings, "functional": "PBE", "extra_namelists": {"SYSTEM": "input_dft = 'pw91'"}}
    assert "no parameters for PW91" in joined(writer.validate(bulk_cell, typed))
    for other in ({"functional": "PBE"}, {"vdw": "grimme-d2"}):
        assert "PW91" not in joined(writer.validate(bulk_cell, {**settings, **other}))


def _crystal(lengths, angles, sites):
    lattice = cm.cell_vectors(lengths, angles)
    atoms = tuple(
        cm.CellAtom(el, el, np.array(f, float), np.array(f, float) @ lattice) for el, f in sites
    )
    return cm.Cell("crystal", lengths, angles, lattice, atoms, source="cif")


def test_a_primitive_cell_turned_away_from_the_axes_loses_symmetry():
    side = 4.05 / 2**0.5
    turned = _crystal((side,) * 3, (60.0,) * 3, [("Al", (0, 0, 0))])
    # pw.x finds 12 operations in this cell and 48 in the standard one.
    assert writer.symmetry_lost_by_orientation(turned) == (36, 48)
    assert "only 12 of the 48" in joined(writer.validate(turned, {"kmesh": [8, 8, 8]}))
    own = {"kmesh": [8, 8, 8], "extra_cards": "CELL_PARAMETERS angstrom\n 1 0 0\n 0 1 0\n 0 0 1"}
    assert "only 12 of" not in joined(writer.validate(turned, own))
    conventional = _crystal(
        (4.05,) * 3,
        (90.0,) * 3,
        [("Al", p) for p in ((0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0))],
    )
    assert writer.symmetry_lost_by_orientation(cm.primitive_cell(conventional)) == (0, 48)


def test_symmetry_the_crystal_does_not_have_is_not_reported_as_lost():
    side = 4.05 / 2**0.5
    sites = [("Al", (0, 0, 0)), ("O", (0.13, 0.27, 0.41))]
    assert writer.symmetry_lost_by_orientation(_crystal((side,) * 3, (60.0,) * 3, sites))[0] == 0


@pytest.mark.parametrize(
    "lengths, angles",
    [
        ((3.2, 3.2, 5.2), (90, 90, 120)),
        ((3.2, 3.2, 5.2), (90, 90, 60)),
        ((4.0, 5.0, 6.0), (90, 90, 90)),
        ((5.0, 6.0, 7.0), (90, 103, 90)),
        ((5.0, 6.0, 7.0), (80, 103, 95)),
    ],
)
def test_ordinary_cells_lose_no_symmetry(lengths, angles):
    assert writer.symmetry_lost_by_orientation(_crystal(lengths, angles, [("Mg", (0, 0, 0))]))[0] == 0
