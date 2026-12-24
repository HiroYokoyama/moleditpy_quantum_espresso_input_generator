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
    for name in ("ph.x", "dynmat.x", "q2r.x", "matdyn.x", "bands.x", "dos.x", "projwfc.x", "epsilon.x"):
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


def test_the_script_finds_its_folder_when_a_batch_system_runs_a_copy(tmp_path):
    bash = _bash()
    work, spool = tmp_path / "job", tmp_path / "spool"
    work.mkdir()
    spool.mkdir()
    files = workflow.build_workflow(_si(), {"prefix": "si", "wf_bands": True})
    script = files[0].content
    head = script[: script.index("# MPI processes")] + "cat marker\n"
    (spool / "slurm_script").write_text(head, encoding="utf-8", newline="\n")
    (work / "run_si.sh").write_text(head, encoding="utf-8", newline="\n")
    for folder in (work, spool):
        (folder / "marker").write_text(folder.name, encoding="utf-8")
    (work / "si.scf.in").write_text("", encoding="utf-8")

    def run(folder, name, submit_dir):
        env = {**os.environ, "SLURM_SUBMIT_DIR": submit_dir.as_posix()}
        return subprocess.run(
            [bash, name], cwd=folder, env=env, capture_output=True, text=True, timeout=60, check=False
        ).stdout

    assert run(spool, "slurm_script", work) == "job"  # sbatch run_si.sh
    assert run(work, "run_si.sh", spool) == "job"  # bash run_si.sh inside another job


@pytest.mark.parametrize("typed, bands", [("", 18), ("noncolin = .true.", 30), ("noncolin = .false.", 18)])
def test_bands_are_counted_with_one_electron_each_for_noncollinear_runs(tmp_path, typed, bands):
    settings = {"wf_bands": True, "extra_namelists": {"SYSTEM": typed}}
    script = workflow.build_workflow(_si(), settings)[0].content
    start = script.index("count_bands() {")
    body = script[start : script.index("\n}", start) + 2]
    (tmp_path / "out").write_text("     number of electrons       =        20.00\n", encoding="utf-8")
    result = subprocess.run(
        [_bash(), "-c", body + "\ncount_bands out"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False,
    )
    assert int(result.stdout) == bands


@pytest.mark.parametrize("prefix", ["Si bulk", "Si(111)", "it's", "runs/si", "a;b", "$x", "-si"])
def test_a_prefix_the_script_cannot_use_is_refused(prefix):
    with pytest.raises(ValueError, match="prefix"):
        workflow.build_workflow(_si(), {"prefix": prefix, "wf_bands": True})
    assert workflow.build_workflow(_si(), {"prefix": "Si_111.v2-a+b", "wf_bands": True})


# -- steps that do not fit the settings of the scf --------------------------


def test_phonons_are_not_started_from_a_gamma_only_scf():
    settings = {"kpoint_mode": "Gamma point only", "wf_phonon_gamma": True, "wf_optimize": "relax"}
    _, text = _files(settings)
    assert "K_POINTS automatic\n1 1 1 0 0 0" in text["pwscf.scf.in"]
    assert "K_POINTS gamma" in text["pwscf.relax.in"]
    assert any("1x1x1" in n for n in workflow.warnings(_si(), settings))
    _, text = _files({**settings, "wf_phonon_gamma": False})
    assert "K_POINTS gamma" in text["pwscf.scf.in"]
    typed = {"wf_phonon_gamma": True, "extra_cards": "K_POINTS gamma"}
    assert any("Remove that card" in n for n in workflow.warnings(_si(), typed))


def test_phonon_runs_that_stop_are_flagged():
    def notes(**settings):
        return " | ".join(workflow.warnings(_si(), {"wf_phonon_gamma": True, **settings}))

    assert "stops with occupations = 'tetrahedra'" in notes(occupations="tetrahedra")
    assert "stops with occupations" not in notes(occupations="tetrahedra_opt")
    assert "7.2 or later" in notes(vdw="grimme-d3")
    assert "D3" not in notes(vdw="grimme-d2")
    typed = {"SYSTEM": "vdw_corr = 'DFT-D3'\ndftd3_threebody = .true."}
    assert "d3hess.x stops" in notes(extra_namelists=typed)


@pytest.mark.parametrize("dispersion", [False, True])
def test_d3_phonons_get_a_hessian_step_before_ph(dispersion):
    settings = {"vdw": "grimme-d3", "wf_optimize": "relax", "wf_phonon_gamma": True, "wf_phonon_dispersion": dispersion}
    _, text = _files(settings)
    for step in ("relax", "scf"):
        assert text[f"pwscf.{step}.in"].count("dftd3_threebody = .false.") == 1
    hessian = text["pwscf.d3hess.in"]
    assert "outdir" in hessian and "prefix" in hessian
    # The cheap Hessian of one cell is only good for q = 0.
    assert ("q_gamma" in hessian) is not dispersion
    script = text["run_pwscf.sh"]
    order = [script.index(f"run pwscf.{s}.in") for s in ("scf", "d3hess", "phG")]
    assert order == sorted(order)
    assert 'D3HESS="$MPI d3hess.x"' in script


@pytest.mark.parametrize("settings", [
    {"vdw": "grimme-d3", "wf_bands": True}, {"vdw": "grimme-d2", "wf_phonon_gamma": True},
    {"vdw": "grimme-d3", "wf_phonon_gamma": True, "extra_system": "vdw_corr = 'grimme-d2'"},
])
def test_other_workflows_keep_the_d3_defaults(settings):
    _, text = _files(settings)
    assert "pwscf.d3hess.in" not in text
    assert "threebody" not in "".join(text.values())


def test_typed_d3_keywords_are_kept():
    typed = "vdw_corr = 'grimme-d3'\ndftd3_version = 4\ndftd3_threebody = .FALSE."
    _, text = _files({"wf_phonon_gamma": True, "extra_system": typed})
    scf = text["pwscf.scf.in"]
    assert scf.count("dftd3_threebody") == scf.count("dftd3_version") == 1
    assert "pwscf.d3hess.in" in text


def _monolayer():
    return _cell(
        cm.cell_vectors((2.5, 2.5, 20.0), (90, 90, 120)),
        [("B", (1 / 3, 2 / 3, 0.5)), ("N", (2 / 3, 1 / 3, 0.5))],
    )


@pytest.mark.parametrize(
    "isolated", [{"assume_isolated": "2D"}, {"extra_namelists": {"SYSTEM": "assume_isolated = '2D'"}}]
)
def test_phonons_of_a_monolayer_keep_the_2d_cutoff(isolated):
    settings = {"wf_phonon_dispersion": True, "occupations": "fixed", **isolated}
    assert not any("assume_isolated" in n for n in workflow.warnings(_monolayer(), settings))
    _, text = _files(settings, _monolayer())
    for name in ("q2r", "matdyn", "phdos"):
        assert "loto_2d = .true." in text[f"pwscf.{name}.in"]
    assert "loto_2d" not in _files({"wf_phonon_dispersion": True}, _monolayer())[1]["pwscf.q2r.in"]
    other = {"wf_phonon_dispersion": True, "assume_isolated": "esm"}
    assert any("only '2D'" in n for n in workflow.warnings(_monolayer(), other))


@pytest.mark.parametrize(
    "settings",
    [{"occupations": "tetrahedra_opt"}, {"extra_namelists": {"SYSTEM": "Occupations = 'tetrahedra'\nnbnd = 9"}}],
)
def test_the_band_step_of_a_tetrahedron_run_uses_smearing(settings):
    _, text = _files({"wf_bands": True, **settings})
    assert "tetrahedra" in text["pwscf.scf.in"]
    assert "occupations = 'smearing'" in text["pwscf.bands.in"]
    assert "tetrahedra" not in text["pwscf.bands.in"]
    assert ("nbnd = 9" in text["pwscf.bands.in"]) == ("extra_namelists" in settings)
    assert "occupations = 'fixed'" in _files({"wf_bands": True, "occupations": "fixed"})[1]["pwscf.bands.in"]


def test_the_nscf_of_a_slab_has_no_shift_along_the_vacuum():
    settings = {"wf_dos": True, "kmesh": [4, 4, 1], "kshift": [1, 1, 1]}
    _, text = _files(settings, _monolayer())
    assert "K_POINTS automatic\n4 4 1 1 1 0" in text["pwscf.scf.in"]
    assert "K_POINTS automatic\n8 8 1 1 1 0" in text["pwscf.nscf.in"]
    assert "8 8 8 1 1 1" in _files({**settings, "kmesh": [4, 4, 4]})[1]["pwscf.nscf.in"]


@pytest.mark.parametrize(
    "lattice, atoms, cells",
    [
        (np.eye(3) * 2.87, [("Fe", (0, 0, 0)), ("Fe", (0.5, 0.5, 0.5))], 2),
        (np.diag([3.8, 3.8, 9.5]), [("Ti", (0, 0, 0)), ("Ti", (0.5, 0.5, 0.5))], 2),
        (np.diag([6.4, 3.2, 5.0]), [("Mg", (0, 0, 0)), ("Mg", (0.5, 0, 0))], 2),
    ],
)
def test_folded_bands_are_announced_for_every_centred_or_repeated_cell(lattice, atoms, cells):
    cell = _cell(lattice, atoms)
    for step in ("wf_bands", "wf_phonon_dispersion"):
        assert any(f"holds {cells} primitive cells" in n for n in workflow.warnings(cell, {step: True}))
    assert not any("primitive cells" in n for n in workflow.warnings(cell, {"wf_dos": True}))
    assert not any("primitive cells" in n for n in workflow.warnings(cm.primitive_cell(cell), {"wf_bands": True}))


def test_a_primitive_cubic_cell_is_not_told_to_reduce():
    perovskite = _cell(
        np.eye(3) * 3.9,
        [("Sr", (0, 0, 0)), ("Ti", (0.5, 0.5, 0.5))]
        + [("O", p) for p in ((0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5))],
    )
    assert workflow.warnings(perovskite, {"wf_bands": True}) == []


def test_sending_upf_files_that_were_not_scanned_is_flagged():
    settings = {"wf_bands": True, "wf_send_upf": True}
    assert any("no UPF file is chosen for Si" in n for n in workflow.warnings(_si(), settings))
    settings["pseudo_files"] = {"Si": "Si.UPF"}
    assert not any("UPF" in n for n in workflow.warnings(_si(), settings))


# -- dielectric function ----------------------------------------------------

EPSILON = {"prefix": "si", "wf_epsilon": True, "occupations": "fixed", "kmesh": [4, 4, 4]}


def _numbers(text):
    grid = text[text.index("&ENERGY_GRID") :]
    pairs = (line.split(" = ") for line in grid.splitlines() if " = " in line)
    return {key: value for key, value in pairs}


def test_the_dielectric_function_reads_an_nscf_run_on_the_full_mesh():
    assert workflow.is_workflow({"wf_epsilon": True})
    files, text = _files(EPSILON)
    assert [item.name for item in files] == ["run_si.sh", "si.scf.in", "si.epsnscf.in", "si.eps.in"]
    nscf = text["si.epsnscf.in"]
    assert "calculation = 'nscf'" in nscf and "K_POINTS automatic\n8 8 8 0 0 0" in nscf
    assert "nosym = .true." in nscf and "noinv = .true." in nscf
    # Fixed occupations stay: epsilon.x takes anything else for a metal.
    assert "occupations = 'fixed'" in nscf
    assert f"nbnd = {workflow.NBND_PLACEHOLDER}" in nscf
    for other in ("nosym", "noinv"):
        assert other not in text["si.scf.in"]
    eps = text["si.eps.in"]
    assert eps.startswith("&INPUTPP\nprefix = 'si'") and "calculation = 'eps'" in eps
    assert _numbers(eps) == {
        "smeartype": "'gauss'", "intersmear": "0.136", "wmin": "0.0", "wmax": "30", "nw": "601",
    }
    script = text["run_si.sh"]
    assert 'EPSILON="$MPI epsilon.x"' in script and "run si.eps.in si.eps.out $EPSILON" in script
    assert "all 512 k points of a 8x8x8 mesh" in script


def test_a_metal_gets_an_intraband_broadening_and_no_zero_energy():
    _, text = _files({**EPSILON, "occupations": "smearing", "wf_eps_wmax": 10.0, "wf_eps_smear": 0.2})
    grid = _numbers(text["si.eps.in"])
    assert grid["intrasmear"] == grid["intersmear"] == "0.2"
    assert float(grid["wmin"]) == pytest.approx(0.05) and grid["nw"] == "200"
    assert "nosym" in text["si.epsnscf.in"] and "occupations = 'smearing'" in text["si.epsnscf.in"]


def test_a_small_broadening_gets_a_finer_energy_grid():
    _, text = _files({**EPSILON, "wf_eps_wmax": 10.0, "wf_eps_smear": 0.02})
    assert _numbers(text["si.eps.in"])["nw"] == "1001"


def test_the_dos_and_epsilon_steps_keep_their_own_nscf():
    files, text = _files({**EPSILON, "wf_dos": True, "wf_bands": True})
    names = [item.name for item in files]
    assert names.index("si.dos.in") < names.index("si.epsnscf.in") < names.index("si.eps.in")
    assert "nosym" not in text["si.nscf.in"] and "tetrahedra_opt" in text["si.nscf.in"]
    assert "sed" in text["run_si.sh"] and text["run_si.sh"].count(workflow.NBND_PLACEHOLDER) == 3


def test_epsilon_from_a_gamma_only_run_uses_an_automatic_mesh():
    settings = {**EPSILON, "kpoint_mode": "Gamma point only"}
    _, text = _files(settings)
    for name in ("si.scf.in", "si.epsnscf.in"):
        assert "K_POINTS automatic\n1 1 1 0 0 0" in text[name]
    assert "1.0000d-08" in text["si.scf.in"]  # not tightened, as phonons need
    assert any("1x1x1" in n for n in workflow.warnings(_si(), settings))


def test_epsilon_of_a_slab_keeps_one_point_across_the_vacuum():
    slab = _cell(np.diag([2.5, 4.3, 20.0]), [("B", (0, 0, 0.5)), ("N", (0.5, 0.5, 0.5))])
    _, text = _files({**EPSILON, "kmesh": [6, 4, 3], "kshift": [1, 1, 1], "kpoint_mode": "Automatic mesh"}, slab)
    assert "K_POINTS automatic\n12 8 1 1 1 0" in text["si.epsnscf.in"]


def test_epsilon_notes():
    assert workflow.warnings(_si(), EPSILON) == []
    [note] = workflow.warnings(_si(), {**EPSILON, "occupations": "smearing"})
    assert "as a metal" in note
    [note] = workflow.warnings(_si(), {**EPSILON, "nbnd": 6})
    assert "nbnd" in note


@pytest.mark.parametrize(
    "header, augmented",
    [
        ('<PP_HEADER\n  element="Si"\n  pseudo_type="NC"\n  relativistic="scalar"', False),
        ('<PP_HEADER\n  element="Si"\n  pseudo_type="PAW"', True),
        ('<PP_HEADER\n  element="Si"\n  pseudo_type="USPP"', True),
        ("<PP_HEADER>\n   0   Version Number\n  Si   Element\n   NC   Norm - Conserving pseudopotential", False),
        ("<PP_HEADER>\n   0   Version Number\n  Si   Element\n   US   Ultrasoft pseudopotential", True),
        ("<PP_MESH", False),
    ],
)
def test_ultrasoft_and_paw_files_are_flagged_for_epsilon(tmp_path, header, augmented):
    (tmp_path / "Si.upf").write_text(header + "\n", encoding="utf-8")
    settings = {**EPSILON, "pseudo_files": {"Si": "Si.upf"}, "pseudo_search_dir": str(tmp_path)}
    notes = workflow.warnings(_si(), settings)
    assert any("Si.upf" in n and "norm-conserving" in n for n in notes) is augmented


def test_the_script_runs_epsilon_on_the_optimised_structure(tmp_path):
    result, work = _run_script(tmp_path, {**EPSILON, "wf_optimize": "vc-relax"})
    assert result.returncode == 0, result.stderr
    nscf = (work / "si.epsnscf.in").read_text(encoding="utf-8")
    assert "nbnd = 12" in nscf and "2.730000000" in nscf
    assert (work / "si.eps.out").read_text(encoding="utf-8").startswith("epsilon.x si.eps.in")
