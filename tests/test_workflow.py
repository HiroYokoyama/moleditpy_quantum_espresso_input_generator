"""Multi-step workflows: k paths, the step inputs, and the run script."""

import itertools
import os
import shutil
import stat
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qe_input_generator import cell_model as cm  # noqa: E402
from qe_input_generator import kpath, workflow, writer  # noqa: E402


def _cell(lattice, atoms, source="cif"):
    lattice = np.asarray(lattice, dtype=float)
    lengths = np.linalg.norm(lattice, axis=1)
    angles = [
        float(np.degrees(np.arccos(lattice[i] @ lattice[j] / lengths[i] / lengths[j])))
        for i, j in ((1, 2), (0, 2), (0, 1))
    ]
    sites = tuple(
        cm.CellAtom(el, el, np.asarray(f, float), np.asarray(f, float) @ lattice) for el, f in atoms
    )
    return cm.Cell("test", tuple(lengths), tuple(angles), lattice, sites, source=source)


def _si():
    a = 5.431
    return _cell(
        np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * a / 2,
        [("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    )


def _distances(cell):
    path = kpath.path_for(cell)
    recip = 2 * np.pi * np.linalg.inv(cell.lattice).T
    return path.lattice, {
        label: round(float(np.linalg.norm(np.asarray(point) @ recip)), 6)
        for label, point in path.points.items()
    }


# -- k paths ----------------------------------------------------------------


def test_fcc_points_sit_where_they_belong():
    a = 5.431
    lattice, d = _distances(_si())
    t = 2 * np.pi / a
    assert lattice == "fcc"
    assert d["X"] == pytest.approx(t, abs=1e-5)
    assert d["L"] == pytest.approx(t * np.sqrt(3) / 2, abs=1e-5)
    assert d["W"] == pytest.approx(t * np.sqrt(1.25), abs=1e-5)
    assert d["K"] == pytest.approx(t * 0.75 * np.sqrt(2), abs=1e-5)


@pytest.mark.parametrize(
    "base, name",
    [
        (np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 1.8, "fcc"),
        (np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * 1.435, "bcc"),
    ],
)
def test_cubic_primitive_cells_in_any_vector_order_and_sign(base, name):
    reference = _distances(_cell(base, [("Fe", (0, 0, 0))]))
    assert reference[0] == name
    for signs in itertools.product((1, -1), repeat=3):
        for order in itertools.permutations(range(3)):
            lattice = (base * np.asarray(signs)[:, None])[list(order)]
            assert _distances(_cell(lattice, [("Fe", (0, 0, 0))])) == reference


def test_bcc_from_the_plugins_own_primitive_cell():
    iron = _cell(np.eye(3) * 2.87, [("Fe", (0, 0, 0)), ("Fe", (0.5, 0.5, 0.5))])
    assert kpath.path_for(cm.primitive_cell(iron)).lattice == "bcc"


@pytest.mark.parametrize("gamma", [120, 60])
def test_hexagonal_k_is_the_zone_corner(gamma):
    atoms = [("Mg", (0, 0, 0)), ("Mg", (1 / 3, 2 / 3, 0.5)), ("Mg", (0, 0, 0.5))]
    cell = _cell(cm.cell_vectors((3.2, 3.2, 3.2), (90, 90, gamma)), atoms)
    lattice, d = _distances(cell)
    assert lattice == "hexagonal"
    assert d["K"] == pytest.approx(4 * np.pi / 3 / 3.2, abs=1e-5)
    assert d["M"] == pytest.approx(2 * np.pi / 3.2 / np.sqrt(3), abs=1e-5)


def test_tetragonal_orthorhombic_slab_and_generic():
    tet = _cell(np.diag([4.0, 6.0, 4.0]), [("Ti", (0, 0, 0)), ("O", (0.3, 0.3, 0.0))])
    path = kpath.path_for(tet)
    assert path.lattice == "tetragonal" and path.points["Z"] == (0, 0.5, 0)
    orc = _cell(np.diag([4.0, 5.0, 3.0]), [("Ti", (0, 0, 0)), ("O", (0.3, 0.3, 0.3))])
    assert kpath.path_for(orc).lattice == "orthorhombic"
    slab = _cell(np.diag([3.0, 3.0, 25.0]), [("Pt", (0, 0, 0.4)), ("Pt", (0.5, 0.5, 0.5))])
    assert kpath.path_for(slab).lattice == "2D square"
    tri = _cell(cm.cell_vectors((4.0, 5.0, 6.0), (80, 85, 95)), [("C", (0, 0, 0)), ("C", (0.4, 0.4, 0.4))])
    generic = kpath.path_for(tri)
    assert not generic.standard and generic.lattice == "generic"


def test_kpoints_card_is_ascii_and_spreads_the_points():
    card = kpath.kpoints_card(_si(), kpath.path_for(_si()), 120)
    card.encode("ascii")
    lines = card.splitlines()
    assert lines[0] == "K_POINTS crystal_b"
    rows = lines[2:]
    assert int(lines[1]) == len(rows) == 12
    assert rows[0].endswith("! G") and rows[1].endswith("! X")
    counts = [int(row.split()[3]) for row in rows]
    assert counts[9] == 1 and counts[-1] == 1  # the K | U break, and the end
    assert 100 <= sum(counts) <= 140


# -- workflow files ---------------------------------------------------------

EVERYTHING = {
    "prefix": "si",
    "wf_optimize": "vc-relax",
    "wf_bands": True,
    "wf_dos": True,
    "wf_pdos": True,
    "wf_phonon_gamma": True,
    "wf_phonon_dispersion": True,
    "occupations": "fixed",
}


def _squash(text):
    """Namelist text with the alignment padding taken out: 'key = value'."""
    return "\n".join(" ".join(line.split()) for line in text.splitlines())


def _files(settings, cell=None):
    files = workflow.build_workflow(cell or _si(), settings)
    return files, {item.name: _squash(item.content) for item in files}


def test_a_plain_run_is_not_a_workflow():
    assert not workflow.is_workflow(writer.default_settings())
    assert workflow.is_workflow({"wf_optimize": "relax"})
    assert workflow.is_workflow({"wf_pdos": True})


def test_every_step_in_order():
    files, _ = _files(EVERYTHING)
    assert [item.name for item in files] == [
        "run_si.sh",
        "si.vc-relax.in",
        "si.scf.in",
        "si.phG.in",
        "si.dynmat.in",
        "si.ph.in",
        "si.q2r.in",
        "si.matdyn.in",
        "si.phdos.in",
        "si.bands.in",
        "si.bandsx.in",
        "si.nscf.in",
        "si.dos.in",
        "si.projwfc.in",
    ]


def test_each_input_says_what_it_runs():
    _, text = _files(EVERYTHING)
    assert "calculation = 'vc-relax'" in text["si.vc-relax.in"]
    assert "calculation = 'scf'" in text["si.scf.in"]
    assert "1.0000d-10" in text["si.scf.in"]  # tightened for the phonons
    assert "1.0000d-08" in text["si.bands.in"]
    assert "epsil" in text["si.phG.in"] and "fildyn = 'si.dynG'" in text["si.phG.in"]
    assert text["si.phG.in"].rstrip().endswith("0.0 0.0 0.0")
    assert "ldisp = .true." in text["si.ph.in"] and "nq3 = 4" in text["si.ph.in"]
    assert "q_in_band_form" in text["si.matdyn.in"] and "! L" in text["si.matdyn.in"]
    assert "flfrq = ' '" in text["si.phdos.in"] and "fldos = 'si.phdos'" in text["si.phdos.in"]
    assert "K_POINTS crystal_b" in text["si.bands.in"] and "calculation = 'bands'" in text["si.bands.in"]
    assert "lsym" in text["si.bandsx.in"] and "filband = 'si.bands.dat'" in text["si.bandsx.in"]
    nscf = text["si.nscf.in"]
    assert "'tetrahedra_opt'" in nscf and "K_POINTS automatic\n8 8 8 0 0 0" in nscf
    assert "tprnfor = .false." in nscf
    assert "fildos = 'si.dos'" in text["si.dos.in"] and "filpdos = 'si'" in text["si.projwfc.in"]
    for name in ("si.bands.in", "si.nscf.in"):
        assert f"nbnd = {workflow.NBND_PLACEHOLDER}" in text[name]
    assert workflow.NBND_PLACEHOLDER not in text["si.scf.in"]


def test_metals_get_no_dielectric_tensor_and_user_nbnd_is_kept():
    _, text = _files({**EVERYTHING, "occupations": "smearing", "nbnd": 30})
    assert "epsil" not in text["si.phG.in"]
    assert workflow.NBND_PLACEHOLDER not in text["si.bands.in"]
    assert "nbnd" in text["si.bands.in"] and "30" in text["si.bands.in"]
    assert "count_bands" not in text["run_si.sh"]


def test_a_users_kpoints_card_does_not_reach_the_bands_or_nscf():
    settings = {**EVERYTHING, "extra_cards": "K_POINTS gamma\n\nHUBBARD ortho-atomic\n  U Si-3p 1.0"}
    _, text = _files(settings)
    assert "K_POINTS gamma" in text["si.scf.in"]
    for name in ("si.bands.in", "si.nscf.in"):
        assert "K_POINTS gamma" not in text[name] and "HUBBARD" in text[name]


def test_spin_polarised_bands_run_bandsx_per_spin():
    files, text = _files({"prefix": "fe", "wf_bands": True, "nspin": True})
    names = [item.name for item in files]
    assert "fe.bandsx.up.in" in names and "fe.bandsx.dn.in" in names
    assert "spin_component = 2" in text["fe.bandsx.dn.in"]


def test_slab_meshes_keep_one_point_across_the_vacuum():
    slab = _cell(np.diag([3.0, 3.0, 25.0]), [("Pt", (0, 0, 0.4)), ("Pt", (0.5, 0.5, 0.5))])
    _, text = _files({"prefix": "pt", "wf_dos": True, "wf_phonon_dispersion": True, "kmesh": [6, 6, 6]}, slab)
    assert "K_POINTS automatic\n12 12 1" in text["pt.nscf.in"]
    assert "nq3 = 1" in text["pt.ph.in"]
    assert "nk3 = 1" in text["pt.phdos.in"]


def test_dos_needs_a_mesh():
    with pytest.raises(ValueError):
        workflow.build_workflow(_si(), {"wf_dos": True, "kpoint_mode": "Gamma point only"})


def test_sending_upf_files_points_pseudo_dir_here():
    _, text = _files({"wf_bands": True, "wf_send_upf": True})
    assert "pseudo_dir = './'" in text["pwscf.scf.in"]


def test_warnings_name_what_needs_checking():
    tri = _cell(cm.cell_vectors((4.0, 5.0, 6.0), (80, 85, 95)), [("C", (0, 0, 0)), ("C", (0.4, 0.4, 0.4))])
    notes = workflow.warnings(tri, {"wf_bands": True, "wf_phonon_gamma": True, "vdw": "xdm"})
    assert any("standard k path" in n for n in notes)
    assert any("xdm" in n for n in notes)
    assert workflow.warnings(tri, {}) == []


@pytest.mark.parametrize("occupations", ["smearing", "tetrahedra_opt"])
def test_phonons_without_fixed_occupations_say_what_an_insulator_misses(occupations):
    settings = {"occupations": occupations, "wf_phonon_gamma": True}
    [note] = [n for n in workflow.warnings(_si(), settings) if "as a metal" in n]
    assert occupations in note and "IR intensities" in note and "Born charges" in note
    assert "LO-TO" not in note
    settings = {"occupations": occupations, "wf_phonon_dispersion": True}
    [note] = [n for n in workflow.warnings(_si(), settings) if "as a metal" in n]
    assert "LO-TO splitting" in note and "IR intensities" not in note
    # The choice itself is left to the user.
    _, text = _files(settings)
    assert f"occupations = '{occupations}'" in text["pwscf.scf.in"]


def test_no_metal_note_with_fixed_occupations_or_without_phonons():
    for settings in (EVERYTHING, {"wf_bands": True}, {"wf_dos": True}):
        assert not any("as a metal" in n for n in workflow.warnings(_si(), settings))


def test_typed_occupations_decide_about_the_dielectric_tensor():
    typed = {"extra_namelists": {"SYSTEM": "occupations = 'fixed'"}, "wf_phonon_gamma": True}
    assert not any("as a metal" in n for n in workflow.warnings(_si(), typed))
    assert "epsil = .true." in _files(typed)[1]["pwscf.phG.in"]
    typed = {
        "occupations": "fixed",
        "extra_namelists": {"SYSTEM": "occupations = 'smearing'\ndegauss = 0.01"},
        "wf_phonon_gamma": True,
    }
    assert any("as a metal" in n for n in workflow.warnings(_si(), typed))
    assert "epsil" not in _files(typed)[1]["pwscf.phG.in"]


def test_an_insulating_slab_is_told_why_its_ir_is_zero():
    slab = _cell(np.diag([2.5, 4.3, 20.0]), [("B", (0, 0, 0.5)), ("N", (0.5, 0.5, 0.5))])
    settings = {"occupations": "fixed", "wf_phonon_gamma": True}
    assert any("without epsil" in n for n in workflow.warnings(slab, settings))
    assert "epsil" not in _files(settings, slab)[1]["pwscf.phG.in"]
    assert not any("without epsil" in n for n in workflow.warnings(_si(), settings))


def test_script_lists_and_runs_each_step():
    files, text = _files(EVERYTHING)
    script = text["run_si.sh"]
    script.encode("ascii")
    assert script.startswith("#!/bin/bash\n") and "set -eu" in script
    runs = [line for line in script.splitlines() if line.startswith("run ")]
    assert [line.split()[1] for line in runs] == [item.name for item in files[1:]]
    assert "run si.ph.in si.ph.out $PH" in runs
    assert "take_geometry si.vc-relax.out si.nscf.in" in script
    assert script.index("NBND=$(count_bands si.scf.out)") < script.index("run si.bands.in")


# -- the script itself, under bash with stand-in programs -------------------

_FAKE_PW = r"""#!/bin/bash
in=$2
calc=$(grep -o "calculation *= *'[a-z-]*'" "$in" | sed "s/.*'\(.*\)'/\1/")
grep -q "@NBND@" "$in" && { echo "placeholder left in $in" >&2; exit 3; }
echo "     number of electrons       =         8.00"
if [ "$calc" = vc-relax ]; then cat <<'EOT'
Begin final coordinates
     new unit-cell volume =    270.0 a.u.^3 (    40.0 Ang^3 )

CELL_PARAMETERS (angstrom)
   0.000000000   2.730000000   2.730000000
  -2.730000000   2.730000000   0.000000000
  -2.730000000   0.000000000   2.730000000

ATOMIC_POSITIONS (crystal)
Si            0.0000000000        0.0000000000        0.0000000000
Si            0.2400000000        0.2500000000        0.2500000000
End final coordinates
EOT
fi
[ "$calc" = scf ] && [ -n "${FAIL_SCF:-}" ] && exit 1
echo "   JOB DONE."
"""


def _bash():
    found = shutil.which("bash")
    if not found or "system32" in found.lower():  # WSL's launcher, not a bash here
        pytest.skip("bash is not available")
    return found


def _run_script(tmp_path, settings, env_extra=None):
    bash = _bash()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    programs = {"mpirun": '#!/bin/bash\nshift 2\nexec "$@"\n', "pw.x": _FAKE_PW}
    for name in ("ph.x", "dynmat.x", "q2r.x", "matdyn.x", "bands.x", "dos.x", "projwfc.x"):
        programs[name] = f'#!/bin/bash\necho "{name} $2"\necho "   JOB DONE."\n'
    for name, body in programs.items():
        target = bin_dir / name
        target.write_text(body, encoding="utf-8", newline="\n")
        target.chmod(target.stat().st_mode | stat.S_IEXEC)
    work = tmp_path / "job"
    work.mkdir()
    files = workflow.build_workflow(_si(), settings)
    for item in files:
        (work / item.name).write_text(item.content, encoding="utf-8", newline="\n")
    env = dict(os.environ)
    env.update(env_extra or {})
    command = f'export PATH="$(cd "{bin_dir.as_posix()}" && pwd):$PATH"; bash {files[0].name}'
    if sys.platform == "win32":
        drive = bin_dir.as_posix()
        command = command.replace(drive, f"$(cygpath -u '{drive}')") if shutil.which("cygpath") else command
    result = subprocess.run(
        [bash, "-c", command], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=False
    )
    return result, work


def test_the_script_runs_every_step_and_carries_the_structure(tmp_path):
    result, work = _run_script(tmp_path, EVERYTHING)
    assert result.returncode == 0, result.stderr
    assert "Workflow finished" in result.stdout
    for name in ("si.scf.in", "si.bands.in", "si.nscf.in"):
        text = (work / name).read_text(encoding="utf-8")
        assert "CELL_PARAMETERS (angstrom)" in text and "2.730000000" in text
        assert "0.2400000000" in text and "2.7155" not in text
        assert text.count("ATOMIC_POSITIONS") == 1 and "K_POINTS" in text
    assert "nbnd = 12" in (work / "si.nscf.in").read_text(encoding="utf-8")
    assert (work / "si.projwfc.out").read_text(encoding="utf-8").startswith("projwfc.x")


def test_the_script_stops_at_the_first_failure(tmp_path):
    result, work = _run_script(tmp_path, EVERYTHING, {"FAIL_SCF": "1"})
    assert result.returncode == 1
    assert "Stopped" in result.stderr and "si.scf.in" in result.stderr
    assert not (work / "si.phG.out").exists()
