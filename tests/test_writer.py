import os
import re
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qe_input_generator import cell_model as cm  # noqa: E402
from qe_input_generator import writer  # noqa: E402


@pytest.fixture
def water_cell():
    return cm.cell_from_molecule(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        padding=5.0,
        name="water",
    )


def namelist(text, name):
    match = re.search(rf"&{name}\n(.*?)\n/", text, re.S)
    assert match, f"&{name} block missing"
    entries = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition("=")
        entries[key.strip()] = value.strip()
    return entries


def card(text, name):
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(name):
            body = []
            for following in lines[index + 1 :]:
                if not following.startswith("  "):
                    break
                body.append(following.strip())
            return line, body
    raise AssertionError(f"card {name} missing")


# -- &CONTROL --------------------------------------------------------------


def test_control_defaults(water_cell):
    entries = namelist(writer.build_input(water_cell), "CONTROL")
    assert entries["calculation"] == "'scf'"
    assert entries["prefix"] == "'pwscf'"
    assert entries["outdir"] == "'./out'"
    assert entries["pseudo_dir"] == "'./pseudo'"
    assert entries["tprnfor"] == ".true."
    assert "nstep" not in entries


def test_control_relax_adds_convergence(water_cell):
    entries = namelist(writer.build_input(water_cell, {"calculation": "relax"}), "CONTROL")
    assert entries["nstep"] == "100"
    assert entries["etot_conv_thr"] == "1.0000d-05"
    assert entries["forc_conv_thr"] == "1.0000d-04"


def test_control_md_adds_timestep(water_cell):
    entries = namelist(writer.build_input(water_cell, {"calculation": "md"}), "CONTROL")
    assert entries["dt"] == "20"


def test_control_title_is_flattened(water_cell):
    entries = namelist(writer.build_input(water_cell, {"title": "a\nb"}), "CONTROL")
    assert entries["title"] == "'a b'"


def test_control_flags_can_be_disabled(water_cell):
    entries = namelist(
        writer.build_input(water_cell, {"tprnfor": False, "tstress": False}), "CONTROL"
    )
    assert entries["tprnfor"] == ".false."
    assert entries["tstress"] == ".false."


# -- &SYSTEM ---------------------------------------------------------------


def test_system_counts_atoms_and_types(water_cell):
    entries = namelist(writer.build_input(water_cell), "SYSTEM")
    assert entries["ibrav"] == "0"
    assert entries["nat"] == "3"
    assert entries["ntyp"] == "2"


def test_system_ecutrho_follows_ecutwfc(water_cell):
    entries = namelist(writer.build_input(water_cell, {"ecutwfc": 50.0}), "SYSTEM")
    assert entries["ecutwfc"] == "50"
    assert entries["ecutrho"] == "400"


def test_system_ecutrho_manual(water_cell):
    entries = namelist(
        writer.build_input(water_cell, {"ecutrho_auto": False, "ecutrho": 300.0}), "SYSTEM"
    )
    assert entries["ecutrho"] == "300"


def test_system_smearing_keywords(water_cell):
    entries = namelist(writer.build_input(water_cell), "SYSTEM")
    assert entries["occupations"] == "'smearing'"
    assert entries["smearing"] == "'mv'"
    assert entries["degauss"] == "0.01"


def test_system_fixed_occupations_drop_smearing(water_cell):
    entries = namelist(writer.build_input(water_cell, {"occupations": "fixed"}), "SYSTEM")
    assert "smearing" not in entries
    assert "degauss" not in entries


def test_system_input_dft_only_when_overridden(water_cell):
    assert "input_dft" not in namelist(writer.build_input(water_cell), "SYSTEM")
    entries = namelist(writer.build_input(water_cell, {"functional": "PBEsol"}), "SYSTEM")
    assert entries["input_dft"] == "'PBEsol'"


def test_system_vdw_correction(water_cell):
    entries = namelist(writer.build_input(water_cell, {"vdw": "grimme-d3"}), "SYSTEM")
    assert entries["vdw_corr"] == "'grimme-d3'"


def test_system_spin_adds_one_magnetization_per_type(water_cell):
    entries = namelist(
        writer.build_input(water_cell, {"nspin": True, "starting_magnetization": 0.3}), "SYSTEM"
    )
    assert entries["nspin"] == "2"
    assert entries["starting_magnetization(1)"] == "0.3"
    assert entries["starting_magnetization(2)"] == "0.3"
    assert "starting_magnetization(3)" not in entries


def test_system_extra_keywords_are_appended(water_cell):
    entries = namelist(writer.build_input(water_cell, {"extra_system": "nbnd = 40"}), "SYSTEM")
    assert entries["nbnd"] == "40"


# -- &ELECTRONS / &IONS / &CELL -------------------------------------------


def test_electrons_defaults(water_cell):
    entries = namelist(writer.build_input(water_cell), "ELECTRONS")
    assert entries["conv_thr"] == "1.0000d-08"
    assert entries["mixing_beta"] == "0.7"
    assert entries["diagonalization"] == "'david'"


def test_ions_block_only_for_moving_atoms(water_cell):
    assert "&IONS" not in writer.build_input(water_cell)
    assert "&IONS" in writer.build_input(water_cell, {"calculation": "relax"})


def test_ions_uses_bfgs_for_relax(water_cell):
    entries = namelist(writer.build_input(water_cell, {"calculation": "relax"}), "IONS")
    assert entries["ion_dynamics"] == "'bfgs'"


def test_ions_uses_verlet_for_md(water_cell):
    entries = namelist(
        writer.build_input(water_cell, {"calculation": "md", "temperature": 450.0}), "IONS"
    )
    assert entries["ion_dynamics"] == "'verlet'"
    assert entries["tempw"] == "450"


def test_cell_block_only_for_variable_cell(water_cell):
    assert "&CELL" not in writer.build_input(water_cell, {"calculation": "relax"})
    entries = namelist(
        writer.build_input(water_cell, {"calculation": "vc-relax", "press": 10.0}), "CELL"
    )
    assert entries["cell_dynamics"] == "'bfgs'"
    assert entries["press"] == "10"


def test_vc_md_uses_parrinello_rahman(water_cell):
    entries = namelist(writer.build_input(water_cell, {"calculation": "vc-md"}), "CELL")
    assert entries["cell_dynamics"] == "'pr'"


# -- cards -----------------------------------------------------------------


def test_atomic_species_lists_mass_and_pseudo(water_cell):
    _, rows = card(writer.build_input(water_cell), "ATOMIC_SPECIES")
    assert len(rows) == 2
    assert rows[0].split() == ["O", "15.9990", "O.UPF"]
    assert rows[1].split()[0] == "H"


def test_atomic_species_honours_the_pattern(water_cell):
    _, rows = card(
        writer.build_input(water_cell, {"pseudo_pattern": "{el}_pbe_v1.4.uspp.F.UPF"}),
        "ATOMIC_SPECIES",
    )
    assert rows[0].split()[2] == "o_pbe_v1.4.uspp.F.UPF"


@pytest.mark.parametrize(
    "pattern,expected",
    [
        ("{El}.UPF", "Si.UPF"),
        ("{el}.upf", "si.upf"),
        ("{EL}.UPF", "SI.UPF"),
        ("{El}.pbe-n-kjpaw_psl.1.0.0.UPF", "Si.pbe-n-kjpaw_psl.1.0.0.UPF"),
    ],
)
def test_pseudo_filename(pattern, expected):
    assert writer.pseudo_filename("si", pattern) == expected


def test_cell_parameters_match_the_lattice(water_cell):
    header, rows = card(writer.build_input(water_cell), "CELL_PARAMETERS")
    assert header.endswith("angstrom")
    for index, row in enumerate(rows):
        assert [float(v) for v in row.split()] == pytest.approx(
            list(water_cell.lattice[index]), abs=1e-9
        )


def test_atomic_positions_crystal_by_default(water_cell):
    header, rows = card(writer.build_input(water_cell), "ATOMIC_POSITIONS")
    assert header.endswith("crystal")
    assert len(rows) == 3
    assert rows[0].split()[0] == "O"
    for row in rows:
        for value in [float(v) for v in row.split()[1:]]:
            assert 0.0 <= value <= 1.0


def test_atomic_positions_angstrom(water_cell):
    header, rows = card(
        writer.build_input(water_cell, {"position_units": "angstrom"}), "ATOMIC_POSITIONS"
    )
    assert header.endswith("angstrom")
    assert [float(v) for v in rows[0].split()[1:]] == pytest.approx(
        list(water_cell.atoms[0].cart), abs=1e-9
    )


def test_atomic_positions_are_species_grouped():
    cell = cm.cell_from_molecule(
        ["H", "O", "H"], [[0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]], padding=3.0
    )
    _, rows = card(writer.build_input(cell), "ATOMIC_POSITIONS")
    assert [row.split()[0] for row in rows] == ["H", "H", "O"]


def test_kpoints_gamma(water_cell):
    text = writer.build_input(water_cell, {"kpoint_mode": "Gamma point only"})
    assert "K_POINTS gamma" in text
    assert "K_POINTS automatic" not in text


def test_kpoints_automatic_mesh(water_cell):
    text = writer.build_input(
        water_cell, {"kmesh": [2, 3, 4], "kshift": [1, 0, 1]}
    )
    header, rows = card(text, "K_POINTS")
    assert header.endswith("automatic")
    assert rows[0].split() == ["2", "3", "4", "1", "0", "1"]


def test_kpoints_spacing_mode(water_cell):
    text = writer.build_input(
        water_cell, {"kpoint_mode": "Automatic (spacing)", "kspacing": 0.5}
    )
    _, rows = card(text, "K_POINTS")
    assert rows[0].split() == ["1", "1", "1", "0", "0", "0"]


# -- assembly --------------------------------------------------------------


def test_input_block_order(water_cell):
    text = writer.build_input(water_cell, {"calculation": "vc-relax"})
    order = [
        text.index(token)
        for token in (
            "&CONTROL",
            "&SYSTEM",
            "&ELECTRONS",
            "&IONS",
            "&CELL",
            "ATOMIC_SPECIES",
            "CELL_PARAMETERS",
            "ATOMIC_POSITIONS",
            "K_POINTS",
        )
    ]
    assert order == sorted(order)


def test_input_ends_with_newline(water_cell):
    assert writer.build_input(water_cell).endswith("\n")


def test_fortran_formatting():
    assert writer._fortran(True) == ".true."
    assert writer._fortran(1e-8) == "1.0000d-08"
    assert writer._fortran(0.7) == "0.7"
    assert writer._fortran(3) == "3"
    assert writer._fortran("scf") == "'scf'"


def test_suggested_filename():
    assert writer.suggested_filename({"prefix": "si", "calculation": "relax"}) == "si.relax.in"
    assert writer.suggested_filename({"prefix": ""}).startswith("pwscf")


def test_default_settings_are_independent_copies():
    first = writer.default_settings()
    first["ecutwfc"] = 1.0
    assert writer.default_settings()["ecutwfc"] == 60.0


# -- Fortran string quoting -------------------------------------------------


def test_a_title_with_an_apostrophe_stays_inside_its_string():
    """Fortran closes a quoted string on a bare ' — it must be doubled."""
    text = writer.build_input(
        cm.cell_from_molecule(["H"], [[0.0, 0.0, 0.0]]),
        {"title": "Hiro's cell", "prefix": "o'brien"},
    )
    control = namelist(text, "CONTROL")
    assert control["title"] == "'Hiro''s cell'"
    assert control["prefix"] == "'o''brien'"


# -- assume_isolated --------------------------------------------------------


def test_assume_isolated_is_absent_by_default(water_cell):
    assert "assume_isolated" not in writer.build_input(water_cell)


def test_assume_isolated_is_written_when_chosen(water_cell):
    text = writer.build_input(water_cell, {"assume_isolated": "martyna-tuckerman"})
    assert namelist(text, "SYSTEM")["assume_isolated"] == "'martyna-tuckerman'"


MAKOV_PAYNE = {"assume_isolated": "makov-payne"}


@pytest.fixture
def water_cube():
    return cm.cell_from_molecule(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.3]],
        padding=5.0,
        cubic=True,
    )


def _written_positions(text, side):
    """Cartesian positions (Angstrom) pw.x builds from the card with ibrav = 1."""
    header, rows = card(text, "ATOMIC_POSITIONS")
    scale = side if "crystal" in header else 1.0
    return np.array([[float(v) * scale for v in row.split()[1:4]] for row in rows])


@pytest.mark.parametrize("units", writer.POSITION_UNITS)
@pytest.mark.parametrize(
    "extra",
    [MAKOV_PAYNE, {"extra_namelists": {"SYSTEM": "assume_isolated = 'mp'"}}],
)
def test_makov_payne_writes_the_cube_as_ibrav_1(water_cube, units, extra):
    """pw.x: 'Makov-Payne correction defined only for cubic lattices' with ibrav = 0."""
    text = writer.build_input(water_cube, {**extra, "position_units": units})
    entries = namelist(text, "SYSTEM")
    side = water_cube.lengths[0]
    assert entries["ibrav"] == "1"
    assert float(entries["celldm(1)"]) * 0.529177210903 == pytest.approx(side)
    assert "CELL_PARAMETERS" not in text
    atoms, _ = writer.sorted_by_species(water_cube)
    assert _written_positions(text, side) == pytest.approx(
        np.array([atom.cart for atom in atoms]), abs=1e-8
    )


@pytest.mark.parametrize("units", writer.POSITION_UNITS)
def test_makov_payne_turns_the_atoms_with_the_cube(water_cube, units):
    c, s = np.cos(0.4), np.sin(0.4)
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
        [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]
    )
    turned = replace(
        water_cube,
        lattice=water_cube.lattice @ turn,
        atoms=tuple(replace(atom, cart=atom.cart @ turn) for atom in water_cube.atoms),
    )
    settings = {**MAKOV_PAYNE, "position_units": units}
    side = water_cube.lengths[0]
    assert _written_positions(writer.build_input(turned, settings), side) == pytest.approx(
        _written_positions(writer.build_input(water_cube, settings), side), abs=1e-8
    )


def test_makov_payne_is_refused_where_pw_x_would_stop(water_cell, water_cube):
    with pytest.raises(ValueError, match="needs a cubic cell"):
        writer.build_input(water_cell, MAKOV_PAYNE)
    with pytest.raises(ValueError, match="stays cubic"):
        writer.build_input(water_cube, {**MAKOV_PAYNE, "calculation": "vc-relax"})
    with pytest.raises(ValueError, match="Remove the card"):
        writer.build_input(
            water_cube, {**MAKOV_PAYNE, "extra_cards": "CELL_PARAMETERS angstrom\n9 0 0\n0 9 0\n0 0 9"}
        )


@pytest.mark.parametrize("typed", ["ibrav = 1\nA = 12.0", "celldm(1) = 20.0", "ibrav = 0"])
def test_makov_payne_refuses_a_typed_lattice(water_cube, typed):
    """pw.x stops on each: ibrav = 0, or another ibrav beside CELL_PARAMETERS."""
    settings = {**MAKOV_PAYNE, "extra_namelists": {"SYSTEM": typed}}
    with pytest.raises(ValueError, match="from Additional &SYSTEM"):
        writer.build_input(water_cube, settings)
    # Without makov-payne typed keywords are written as before.
    settings["assume_isolated"] = "martyna-tuckerman"
    assert "CELL_PARAMETERS" in writer.build_input(water_cube, settings)


def test_a_cubic_box_keeps_ibrav_0_without_makov_payne(water_cube):
    for choice in ("martyna-tuckerman", writer.ASSUME_ISOLATED[0]):
        text = writer.build_input(water_cube, {"assume_isolated": choice})
        assert namelist(text, "SYSTEM")["ibrav"] == "0"
        assert "CELL_PARAMETERS angstrom" in text


def test_assume_isolated_keyword_maps_the_none_label():
    assert writer.assume_isolated_keyword({"assume_isolated": writer.ASSUME_ISOLATED[0]}) == ""
    assert writer.assume_isolated_keyword({"assume_isolated": "2D"}) == "2D"


# -- cell block -------------------------------------------------------------


def test_cell_parameters_are_the_lattice_rows(water_cell):
    lines = writer.build_cell_parameters(water_cell).splitlines()
    assert lines[0] == "CELL_PARAMETERS angstrom"
    for index, row in enumerate(water_cell.lattice):
        assert [float(value) for value in lines[index + 1].split()] == pytest.approx(list(row))


def test_crystal_positions_round_trip_through_the_lattice(water_cell):
    """ATOMIC_POSITIONS crystal must be fractions of CELL_PARAMETERS."""
    text = writer.build_input(water_cell, {"position_units": "crystal (fractional)"})
    block = text.split("ATOMIC_POSITIONS crystal\n")[1].splitlines()[: len(water_cell.atoms)]
    atoms, _ = writer.sorted_by_species(water_cell)
    for line, atom in zip(block, atoms):
        fract = [float(value) for value in line.split()[1:4]]
        assert list(cm.fractional_to_cartesian(fract, water_cell.lattice)) == pytest.approx(
            list(atom.cart)
        )


def test_build_preview_matches_build_input(water_cell):
    assert writer.build_preview(water_cell) == writer.build_input(water_cell)


# -- checked against pw.x 7.4.1 ---------------------------------------------


@pytest.mark.parametrize("calculation", ["md", "vc-md"])
def test_dynamics_turns_symmetry_off(water_cell, calculation):
    """pw.x's random starting velocities break the symmetry; with it on, a
    crystal run stopped in checkallsym at the second step."""
    entries = namelist(writer.build_input(water_cell, {"calculation": calculation}), "SYSTEM")
    assert entries["nosym"] == ".true."


@pytest.mark.parametrize("calculation", ["scf", "relax", "vc-relax"])
def test_other_runs_keep_symmetry(water_cell, calculation):
    entries = namelist(writer.build_input(water_cell, {"calculation": calculation}), "SYSTEM")
    assert "nosym" not in entries


def test_a_typed_nosym_still_wins_in_dynamics(water_cell):
    text = writer.build_input(
        water_cell, {"calculation": "md", "extra_namelists": {"SYSTEM": "nosym = .false."}}
    )
    assert namelist(text, "SYSTEM")["nosym"] == ".false."


def test_fixed_occupations_with_spin_warns_without_tot_magnetization(water_cell):
    """pw.x stops at once: 'fixed occupations and lsda need tot_magnetization'."""
    settings = {"occupations": "fixed", "nspin": True}
    assert any("tot_magnetization" in m for m in writer.validate(water_cell, settings))
    settings["extra_namelists"] = {"SYSTEM": "tot_magnetization = 2"}
    assert not any("tot_magnetization" in m for m in writer.validate(water_cell, settings))
    assert not any(
        "tot_magnetization" in m
        for m in writer.validate(water_cell, {"occupations": "smearing", "nspin": True})
    )


def test_an_upper_case_band_path_is_recognised(water_cell):
    settings = {
        "calculation": "bands",
        "extra_cards": "K_POINTS CRYSTAL_B\n2\n0 0 0 10\n0.5 0 0 1\n",
    }
    assert not any("replace it with a path" in m for m in writer.validate(water_cell, settings))


# -- effective screening medium ---------------------------------------------


def _slab(heights=(0.0, 2.0, 4.0), angles=(90.0, 90.0, 90.0)):
    lattice = cm.cell_vectors((4.0, 4.0, 20.0), angles)
    atoms = tuple(
        cm.CellAtom(f"Cu{i + 1}", "Cu", [0.0, 0.0, z / 20.0], z / 20.0 * lattice[2])
        for i, z in enumerate(heights)
    )
    return cm.Cell("slab", (4.0, 4.0, 20.0), angles, lattice, atoms, source="cif")


ESM = {"assume_isolated": "esm", "kmesh": [8, 8, 1]}


def _heights(text):
    return [float(row.split()[3]) for row in card(text, "ATOMIC_POSITIONS")[1]]


def test_esm_names_its_boundary_because_the_default_is_no_esm():
    assert namelist(writer.build_input(_slab(), ESM), "SYSTEM")["esm_bc"] == "'bc1'"
    assert "esm_bc" not in writer.build_input(_slab(), {"assume_isolated": "2D"})


def test_a_typed_esm_boundary_is_kept():
    for typed in ("esm_bc = 'bc3'", "assume_isolated = 'esm'\nesm_bc = 'bc3'"):
        settings = {**ESM, "extra_namelists": {"SYSTEM": typed}}
        text = writer.build_input(_slab(), settings)
        assert namelist(text, "SYSTEM")["esm_bc"] == "'bc3'"
        assert text.count("esm_bc") == 1


@pytest.mark.parametrize("units", writer.POSITION_UNITS)
@pytest.mark.parametrize("heights", [(0.0, 2.0, 4.0), (19.0, 1.0, 3.0), (8.0, 10.0, 12.0)])
def test_the_slab_is_centred_at_zero_for_esm(units, heights):
    text = writer.build_input(_slab(heights), {**ESM, "position_units": units})
    scale = 20.0 if units.startswith("crystal") else 1.0
    assert [z * scale for z in _heights(text)] == pytest.approx([-2.0, 0.0, 2.0], abs=1e-6)


def test_positions_stay_without_esm():
    for settings in ({}, {**ESM, "extra_namelists": {"SYSTEM": "esm_bc = 'pbc'"}}):
        assert _heights(writer.build_input(_slab(), settings)) == pytest.approx([0.0, 0.1, 0.2])


def test_a_variable_cell_run_keeps_c_with_esm():
    text = writer.build_input(_slab(), {**ESM, "calculation": "vc-relax"})
    assert namelist(text, "CELL")["cell_dofree"] == "'2Dxy'"


@pytest.mark.parametrize("calculation", ["vc-relax", "vc-md"])
def test_a_variable_cell_run_keeps_the_vacuum_of_every_slab(calculation, water_cell):
    settings = {"calculation": calculation}
    assert namelist(writer.build_input(_slab(), settings), "CELL")["cell_dofree"] == "'2Dxy'"
    assert "cell_dofree" not in writer.build_input(water_cell, settings)
    typed = {**settings, "extra_namelists": {"CELL": "cell_dofree = 'all'"}}
    assert namelist(writer.build_input(_slab(), typed), "CELL")["cell_dofree"] == "'all'"


@pytest.mark.parametrize("value", ["1,0e-12", "1e-12 Ry", "", "nan", -1e-8])
@pytest.mark.parametrize("key", ["conv_thr", "etot_conv_thr", "forc_conv_thr"])
def test_an_unreadable_threshold_is_refused(water_cell, key, value):
    with pytest.raises(ValueError, match=f"^{key} = "):
        writer.build_input(water_cell, {"calculation": "relax", key: value})
