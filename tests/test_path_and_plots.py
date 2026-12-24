"""Workflow steps for pp.x, neb.x and typed programs."""

import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qe_input_generator import cell_model as cm  # noqa: E402
from qe_input_generator import extra_steps, path_end, workflow  # noqa: E402
from test_workflow import _bash, _cell, _files, _run_script, _si, _squash  # noqa: E402

NH3 = [[0.0, 0.0, 0.0], [0.94, 0.0, -0.38], [-0.47, 0.81406, -0.38], [-0.47, -0.81406, -0.38]]


def _ammonia():
    return cm.cell_from_molecule(["N", "H", "H", "H"], NH3, padding=4.0)


def _xyz(path, symbols, coords):
    rows = [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(symbols, coords)]
    path.write_text("\n".join([str(len(rows)), "", *rows]) + "\n", encoding="utf-8")
    return str(path)


def _inverted(tmp_path):
    return _xyz(tmp_path / "end.xyz", "NHHH", [(x + 3, y - 1, -z) for x, y, z in NH3])


def _neb(tmp_path, **more):
    return {"prefix": "nh3", "wf_neb": True, "wf_neb_end": _inverted(tmp_path), **more}


def _positions(card):
    return np.array([[float(v) for v in line.split()[1:4]] for line in card.splitlines()[1:]])


def _images(text):
    body = text[text.index("FIRST_IMAGE") : text.index("END_POSITIONS")]
    first, last = body.split("LAST_IMAGE")
    return first[first.index("ATOMIC") :].strip(), last.strip()


# -- pp.x ---------------------------------------------------------------------


def test_density_potential_and_orbitals():
    files, text = _files(
        {"prefix": "si", "wf_pp_density": True, "wf_pp_potential": True, "wf_pp_orbitals": True}
    )
    assert [item.name for item in files] == [
        "run_si.sh",
        "si.scf.in",
        "si.pp_rho.in",
        "si.pp_pot.in",
        "si.gnscf.in",
        "si.pp_homo.in",
        "si.pp_lumo.in",
    ]
    assert "plot_num = 0" in text["si.pp_rho.in"] and "fileout = 'si.rho.cube'" in text["si.pp_rho.in"]
    assert "plot_num = 11" in text["si.pp_pot.in"]
    assert "K_POINTS gamma" in text["si.gnscf.in"] and "calculation = 'nscf'" in text["si.gnscf.in"]
    assert "kband(1) = @HOMO@" in text["si.pp_homo.in"] and "lsign = .true." in text["si.pp_homo.in"]


def test_a_spin_polarised_run_plots_each_spin():
    _, text = _files({"prefix": "si", "nspin": True, "wf_pp_density": True, "wf_pp_orbitals": True})
    assert "plot_num = 6" in text["si.pp_spin.in"]
    assert "kpoint(1) = 1" in text["si.pp_homo_up.in"] and "kpoint(1) = 2" in text["si.pp_lumo_dn.in"]


def test_spinors_have_no_sign():
    extras = {"SYSTEM": "noncolin = .true."}
    _, text = _files({"prefix": "si", "extra_namelists": extras, "wf_pp_orbitals": True})
    assert "lsign" not in text["si.pp_homo.in"]
    assert "K_POINTS automatic\n1 1 1 0 0 0" in text["si.gnscf.in"]


@pytest.mark.parametrize(
    "settings, line, bands",
    [
        ({}, "number of electrons = 8.00", {"homo": 4, "lumo": 5}),
        ({}, "number of electrons = 9.00", {"homo": 5, "lumo": 6}),
        (
            {"nspin": True},
            "number of electrons = 6.00\ntotal magnetization = 2.00 Bohr mag/cell",
            {"homo_up": 4, "lumo_up": 5, "homo_dn": 2, "lumo_dn": 3},
        ),
        ({"nspin": True}, "number of electrons = 1.00\ntotal magnetization = 1.00", {"homo_up": 1, "lumo_dn": 1}),
        ({"extra_namelists": {"SYSTEM": "noncolin = .true."}}, "number of electrons = 8.00", {"homo": 8}),
    ],
)
def test_the_script_numbers_the_orbitals(tmp_path, settings, line, bands):
    bash = _bash()
    files = workflow.build_workflow(_si(), {"prefix": "si", "wf_pp_orbitals": True, **settings})
    for item in files:
        (tmp_path / item.name).write_text(item.content, encoding="utf-8", newline="\n")
    (tmp_path / "answer").write_text(f"{line}\nJOB DONE\n", encoding="utf-8", newline="\n")
    script = files[0].content.replace('"$@" -in "$input" > "$output"', 'cat answer > "$output"')
    (tmp_path / "run_si.sh").write_text(script, encoding="utf-8", newline="\n")
    result = subprocess.run([bash, "run_si.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    for name, band in bands.items():
        text = _squash((tmp_path / f"si.pp_{name}.in").read_text(encoding="utf-8"))
        assert f"kband(1) = {band}\n" in text, name
    # A fully polarised system has no occupied spin-down state to plot.
    if "homo_dn" not in bands and "nspin" in settings:
        assert not (tmp_path / "si.pp_homo_dn.out").exists()


# -- neb.x --------------------------------------------------------------------


def test_the_path_input(tmp_path):
    files, text = _files(_neb(tmp_path, wf_neb_images=6, wf_neb_climb=False, nstep=30), _ammonia())
    assert [item.name for item in files] == ["run_nh3.sh", "nh3.neb.in"]
    neb = text["nh3.neb.in"]
    assert neb.startswith("BEGIN\nBEGIN_PATH_INPUT\n&PATH") and neb.rstrip().endswith("END_ENGINE_INPUT\nEND")
    assert "num_of_images = 6" in neb and "CI_scheme = 'no-CI'" in neb and "nstep_path = 30" in neb
    assert neb.count("ATOMIC_POSITIONS") == 2 and neb.count("K_POINTS") == 1
    assert "neb: convergence achieved" in files[0].content


def test_an_xyz_end_is_laid_over_the_molecule(tmp_path):
    cell = _ammonia()
    _, text = _files(_neb(tmp_path), cell)
    first, last = (_positions(card) @ cell.lattice for card in _images(text["nh3.neb.in"]))
    moved = np.linalg.norm(last - first, axis=1)
    assert moved.max() < 1.0  # not the 3 A between the two files
    np.testing.assert_allclose(np.linalg.norm(last[1:] - last[0], axis=1), np.hypot(0.94, 0.38), atol=1e-3)
    np.testing.assert_allclose(first.mean(axis=0), last.mean(axis=0), atol=1e-6)


@pytest.mark.parametrize("units", ["crystal (fractional)", "angstrom"])
@pytest.mark.parametrize("isolated", ["none (fully periodic)", "makov-payne"])
def test_the_ends_differ_by_the_displacement_in_either_unit(tmp_path, units, isolated):
    cell = cm.cell_from_molecule(["N", "H", "H", "H"], NH3, padding=4.0, cubic=True)
    settings = _neb(tmp_path, position_units=units, assume_isolated=isolated)
    _, text = _files(settings, cell)
    first, last = (_positions(card) for card in _images(text["nh3.neb.in"]))
    if units == "angstrom":
        first, last = first / cell.lengths[0], last / cell.lengths[0]
    end = path_end.read_end_structure(settings["wf_neb_end"])
    np.testing.assert_allclose(last - first, path_end.displacement(cell, end), atol=1e-7)


def _poscar(path, lattice, symbols, counts, coords):
    rows = ["end", "1.0"] + [" ".join(map(str, row)) for row in lattice]
    rows += [symbols, counts, "Direct"] + [" ".join(map(str, row)) for row in coords]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


def test_a_periodic_end_moves_through_the_nearest_image(tmp_path):
    cell = _cell(np.eye(3) * 6.0, [("H", (0.95, 0, 0)), ("Pt", (0.5, 0.5, 0.5)), ("H", (0.2, 0.3, 0.1))])
    # Sorted by species, as this plugin and a POSCAR list them.
    end = _poscar(tmp_path / "POSCAR", np.eye(3) * 6.0, "H Pt", "2 1", [(0.05, 0, 0), (0.2, 0.3, 0.1), (0.5, 0.5, 0.5)])
    delta = path_end.displacement(cell, path_end.read_end_structure(end))
    np.testing.assert_allclose(delta, [[0.1, 0, 0], [0, 0, 0], [0, 0, 0]], atol=1e-9)


def test_ends_that_make_no_path_are_refused(tmp_path):
    def build(cell, **settings):
        return workflow.build_workflow(cell, {"prefix": "x", "wf_neb": True, **settings})

    cube = np.eye(3) * 6.0
    cell = _cell(cube, [("H", (0.1, 0, 0)), ("H", (0.4, 0, 0))])
    with pytest.raises(ValueError, match="needs its end"):
        build(cell)
    with pytest.raises(ValueError, match="cannot be read"):
        build(cell, wf_neb_end=str(tmp_path / "gone.cif"))
    swapped = _poscar(tmp_path / "a", cube, "H", "2", [(0.4, 0, 0), (0.1, 0, 0)])
    with pytest.raises(ValueError, match="another order"):
        build(cell, wf_neb_end=swapped)
    same = _poscar(tmp_path / "b", cube, "H", "2", [(0.1, 0, 0), (0.4, 0, 0)])
    with pytest.raises(ValueError, match="no path"):
        build(cell, wf_neb_end=same)
    other = _poscar(tmp_path / "c", np.eye(3) * 7.0, "H", "2", [(0.2, 0, 0), (0.4, 0, 0)])
    with pytest.raises(ValueError, match="another cell"):
        build(cell, wf_neb_end=other)
    more = _poscar(tmp_path / "d", cube, "H", "3", [(0.2, 0, 0), (0.4, 0, 0), (0.7, 0, 0)])
    with pytest.raises(ValueError, match="same atoms"):
        build(cell, wf_neb_end=more)
    with pytest.raises(ValueError, match="no cell"):
        build(cell, wf_neb_end=_xyz(tmp_path / "e.xyz", "HH", [(0, 0, 0), (1, 0, 0)]))
    moved = _poscar(tmp_path / "f", cube, "H", "2", [(0.2, 0, 0), (0.4, 0, 0)])
    with pytest.raises(ValueError, match="vc-relax"):
        build(cell, wf_neb_end=moved, wf_optimize="vc-relax")
    (tmp_path / "junk").write_text("not a structure\n", encoding="utf-8")
    with pytest.raises(ValueError, match="POSCAR"):
        build(cell, wf_neb_end=str(tmp_path / "junk"))


_RELAXED = """Begin final coordinates

ATOMIC_POSITIONS (crystal)
N 0.1 0.1 {z}
H 0.2 0.1 {z}
H 0.3 0.1 {z}
H 0.4 0.1 {z}   0   0   0
End final coordinates

JOB DONE.
"""


def test_the_script_copies_both_relaxed_ends_into_the_path(tmp_path):
    bash = _bash()
    files = workflow.build_workflow(_ammonia(), _neb(tmp_path, wf_optimize="relax"))
    assert [item.name for item in files] == ["run_nh3.sh", "nh3.first.in", "nh3.last.in", "nh3.neb.in"]
    for item in files:
        (tmp_path / item.name).write_text(item.content, encoding="utf-8", newline="\n")
    for name, z in (("first", 0.25), ("last", 0.75)):
        (tmp_path / f"nh3.{name}.in.ans").write_text(_RELAXED.format(z=z), encoding="utf-8", newline="\n")
    answer = tmp_path / "nh3.neb.in.ans"
    answer.write_text("neb: convergence achieved in 3 iterations\nJOB DONE.\n", encoding="utf-8", newline="\n")
    script = files[0].content.replace('"$@" -in "$input" > "$output"', 'cat "$input.ans" > "$output"')
    (tmp_path / "run_nh3.sh").write_text(script, encoding="utf-8", newline="\n")

    def run():
        return subprocess.run(
            [bash, "run_nh3.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False
        )

    result = run()
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "nh3.neb.in").read_text(encoding="utf-8")
    first, last = _images(text)
    assert set(_positions(first)[:, 2]) == {0.25} and set(_positions(last)[:, 2]) == {0.75}
    assert text.count("ATOMIC_POSITIONS") == 2 and "END_POSITIONS" in text and "K_POINTS" in text

    answer.write_text("neb: reached the maximum number of steps\nJOB DONE.\n", encoding="utf-8", newline="\n")
    result = run()
    assert result.returncode == 1 and "did not converge" in result.stderr


def test_typed_fixed_atoms_are_fixed_at_both_ends(tmp_path):
    cell = _ammonia()
    _, text = _files(_neb(tmp_path), cell)
    first, _last = _images(text["nh3.neb.in"])
    typed = "\n".join(line + (" 0 0 0" if line.startswith("N") else "") for line in first.splitlines())
    _, text = _files(_neb(tmp_path, wf_optimize="relax", extra_cards=typed), cell)
    for name in ("nh3.first.in", "nh3.last.in"):
        card = text[name][text[name].index("ATOMIC_POSITIONS") :]
        row = next(line for line in card.splitlines() if line.startswith("N "))
        assert row.endswith(" 0 0 0"), name


def test_path_notes(tmp_path):
    notes = " ".join(workflow.warnings(_ammonia(), _neb(tmp_path, wf_bands=True)))
    assert "optimised structures" in notes and "written alone" in notes
    notes = " ".join(workflow.warnings(_ammonia(), _neb(tmp_path, wf_optimize="relax")))
    assert "relaxed first" in notes


# -- typed steps ----------------------------------------------------------------


def test_typed_steps_run_last_with_the_prefix_filled_in():
    typed = "@ pp.x one\n# a note\n&INPUTPP\n  prefix = '{prefix}', outdir = '{outdir}'\n/\n\n@ average.x two serial\n1\n"
    files, text = _files({"prefix": "si", "outdir": "./tmp/", "wf_dos": True, "wf_extra": typed})
    assert [item.name for item in files][-2:] == ["si.one.in", "si.two.in"]
    assert text["si.one.in"] == "&INPUTPP\nprefix = 'si', outdir = './tmp'\n/"
    script = files[0].content
    assert "DONE= run si.one.in si.one.out $MPI pp.x" in script
    assert "DONE= run si.two.in si.two.out average.x" in script
    assert "run last" in " ".join(workflow.warnings(_si(), {"wf_dos": True, "wf_extra": typed}))


@pytest.mark.parametrize(
    "typed, message",
    [
        ("&INPUTPP\n/", "has to start"),
        ("@ pp elf\n1", "not a step header"),
        ("@ pp.x elf\n# only a note\n", "no input text"),
        ("@ pp.x a\n1\n@ pp.x A\n1", "used twice"),
        ("@ pp.x scf\n1", "used twice"),
    ],
)
def test_text_that_is_not_a_step_is_refused(typed, message):
    with pytest.raises(ValueError, match=message):
        workflow.build_workflow(_si(), {"wf_extra": typed})


def test_blank_text_is_no_workflow():
    assert not workflow.is_workflow({"wf_extra": " \n"})
    assert workflow.is_workflow({"wf_extra": "@ pp.x a\n1"})


def test_all_templates_together_make_one_workflow():
    typed = "\n".join(extra_steps.TEMPLATES.values())
    files, _ = _files({"prefix": "si", "wf_extra": typed})
    count = sum(line.startswith("@") for line in typed.splitlines())
    assert len(files) == count + 2  # the script and the scf
    for item in files[2:]:
        assert "{" not in item.content and "#" not in item.content, item.name
    for label, template in extra_steps.TEMPLATES.items():
        for step in extra_steps.parse(template):
            assert step.program in label


def test_a_typed_step_needs_no_job_done(tmp_path):
    result, work = _run_script(tmp_path, {"prefix": "si", "wf_extra": "@ quiet.x a\n1\n\n@ ph.x b\n2"})
    assert result.returncode == 1 and "quiet.x failed" in result.stderr  # no such program
    assert not (work / "si.b.out").exists()


def test_a_typed_program_that_prints_no_job_done_passes(tmp_path):
    bash = _bash()
    files = workflow.build_workflow(_si(), {"prefix": "si", "wf_extra": "@ quiet.x a serial\n1"})
    for item in files:
        (tmp_path / item.name).write_text(item.content, encoding="utf-8", newline="\n")
    script = files[0].content.replace('"$@" -in "$input" > "$output"', '{ [ $input = si.a.in ] || echo JOB DONE > "$output"; }')
    (tmp_path / "run_si.sh").write_text(script, encoding="utf-8", newline="\n")
    result = subprocess.run([bash, "run_si.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert "Workflow finished" in result.stdout


# -- the start from a file --------------------------------------------------------


def test_a_molecule_start_from_a_file_gets_the_box_of_the_dialog(tmp_path):
    start = path_end.start_cell(_xyz(tmp_path / "start.xyz", "NHHH", NH3), padding=4.0)
    drawn = _ammonia()
    np.testing.assert_allclose(start.lattice, drawn.lattice, atol=1e-6)
    _, from_file = _files(_neb(tmp_path), start)
    _, from_dialog = _files(_neb(tmp_path), drawn)
    for one, other in zip(_images(from_file["nh3.neb.in"]), _images(from_dialog["nh3.neb.in"])):
        np.testing.assert_allclose(_positions(one), _positions(other), atol=1e-6)
    assert path_end.start_cell(str(tmp_path / "start.xyz"), cubic=True).lengths[0] == pytest.approx(13.62812)


def test_a_periodic_start_from_a_file(tmp_path):
    lattice = [[6.0, 0, 0], [-3.0, 5.0, 0], [0, 0, 8.0]]
    rows = [(0.95, 0, 0), (0.5, 0.5, 0.5)]
    start = path_end.start_cell(_poscar(tmp_path / "POSCAR", lattice, "H Pt", "1 1", rows))
    np.testing.assert_allclose(start.lattice, lattice)
    np.testing.assert_allclose(start.atoms[1].cart, [1.5, 2.5, 4.0])
    assert start.angles[2] > 90 and start.elements == ("H", "Pt")
    cif = tmp_path / "start.cif"
    cif.write_text(cm.write_cif(start), encoding="utf-8")
    end = path_end.read_end_structure(
        _poscar(tmp_path / "CONTCAR", lattice, "H Pt", "1 1", [(0.05, 0, 0), (0.5, 0.5, 0.5)])
    )
    for cell in (start, path_end.start_cell(str(cif))):
        np.testing.assert_allclose(path_end.displacement(cell, end), [[0.1, 0, 0], [0, 0, 0]], atol=1e-6)


@pytest.mark.parametrize("name", ["gone.cif", "gone.xyz", "POSCAR"])
def test_a_start_that_is_not_there(tmp_path, name):
    with pytest.raises(ValueError, match="start structure cannot be read"):
        path_end.start_cell(str(tmp_path / name))
