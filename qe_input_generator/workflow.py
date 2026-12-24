"""Multi-step Quantum ESPRESSO workflows: every input plus one run script.

A workflow is an scf run with the steps that build on it, all reading the same
``prefix`` and ``outdir``. Those steps share the scf's ``.save`` directory, so
they run as one job, one after another in one directory, driven by a bash
script, rather than as separate jobs that would each get their own directory:

    [relax | vc-relax] -> scf -> [pp.x: charge density, potential]
                              -> [ph.x at Gamma -> dynmat.x]
                              -> [ph.x on a q grid -> q2r.x -> matdyn.x path + DOS]
                                 (after d3hess.x when the run uses grimme-d3)
                              -> [nscf at Gamma -> pp.x: HOMO and LUMO]
                              -> [bands -> bands.x]
                              -> [nscf -> dos.x, projwfc.x]
                              -> [nscf on the full k mesh -> epsilon.x]

A reaction path is a workflow of its own: [relax of both ends] -> neb.x.

Phonons come before a bands or nscf run replaces the wavefunctions of the scf. After an optimisation the script copies the final
CELL_PARAMETERS and ATOMIC_POSITIONS from its output into every later pw.x
input, so the later steps run on the optimised structure. Bands and nscf runs
need more bands than the scf; unless nbnd is set, the script counts the
electrons in the scf output and writes nbnd in (occupied + half again, at
least 8 more).

Outputs are named after their inputs (``si.bands.in`` -> ``si.bands.out``) and
the post-processing files after the prefix, which is what the Quantum ESPRESSO
Result Analyzer looks for beside an output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import extra_steps, kpath, path_end, pseudos
from .cell_model import Cell, looks_like_slab, translation_symmetries
from .writer import (
    _makov_payne_side,
    POSITION_UNITS,
    build_atomic_positions,
    build_input,
    d3_in_input,
    default_settings,
    effective_mesh,
    extra_keywords,
    is_noncollinear,
    isolated_in_input,
    missing_pseudos,
    occupations_in_input,
    parse_keywords,
    split_cards,
    threshold,
    typed_system,
    user_cards,
)

OPTIMIZE_CHOICES = ("None", "relax", "vc-relax")

NBND_PLACEHOLDER = "@NBND@"

#: The steps that build on an scf; each is one tick on the Workflow tab.
STEP_KEYS = (
    "wf_pp_density",
    "wf_pp_potential",
    "wf_pp_orbitals",
    "wf_bands",
    "wf_dos",
    "wf_pdos",
    "wf_phonon_gamma",
    "wf_phonon_dispersion",
    "wf_epsilon",
)

MIN_IMAGES = 4  # neb.x wants more than three, with both ends

#: Settings keys of the workflow, with their defaults.
WORKFLOW_DEFAULTS: Dict[str, object] = {
    "wf_optimize": "None",
    "wf_bands": False,
    "wf_dos": False,
    "wf_pdos": False,
    "wf_phonon_gamma": False,
    "wf_phonon_dispersion": False,
    "wf_epsilon": False,
    "wf_pp_density": False,
    "wf_pp_potential": False,
    "wf_pp_orbitals": False,
    "wf_extra": "",
    "wf_neb": False,
    "wf_neb_start": "",  # a file read by the dialog; "" is the structure of the dialog
    "wf_neb_end": "",
    "wf_neb_images": 7,
    "wf_neb_climb": True,
    "wf_eps_wmax": 30.0,
    "wf_eps_smear": 0.136,
    "wf_path_points": 120,
    "wf_nscf_factor": 2,
    "wf_qmesh": [4, 4, 4],
    "wf_np": 4,
    "wf_send_upf": False,
}

PHONON_CONV_THR = 1e-10


@dataclass(frozen=True)
class WorkflowFile:
    name: str
    content: str


@dataclass(frozen=True)
class Step:
    input: str
    output: str
    program: str  # script variable: PW, PH, ...
    note: str
    pw: bool = False
    extra: bool = False  # typed by the user; program is then the command itself


def options(settings: Optional[Dict]) -> Dict:
    merged = dict(WORKFLOW_DEFAULTS)
    merged.update({k: v for k, v in (settings or {}).items() if k in WORKFLOW_DEFAULTS})
    if merged["wf_optimize"] not in OPTIMIZE_CHOICES:
        merged["wf_optimize"] = "None"
    return merged


def is_workflow(settings: Optional[Dict]) -> bool:
    """True when anything beyond a single pw.x input is asked for."""
    opts = options(settings)
    return opts["wf_optimize"] != "None" or any(
        str(opts[key]).strip() if key == "wf_extra" else opts[key]
        for key in STEP_KEYS + ("wf_neb", "wf_extra")
    )


def script_name(settings: Optional[Dict]) -> str:
    return f"run_{_prefix(settings)}.sh"


def _prefix(settings: Optional[Dict]) -> str:
    return str((settings or {}).get("prefix") or "pwscf").strip() or "pwscf"


def _without_typed_occupations(settings: Dict) -> Dict:
    """The &SYSTEM settings for a step that sets its own occupations."""
    pairs, _errors = parse_keywords(extra_keywords(settings, "SYSTEM"))
    kept = "\n".join(f"{key} = {value}" for key, value in pairs if key.lower() != "occupations")
    extras = {**(settings.get("extra_namelists") or {}), "SYSTEM": kept}
    return {"extra_system": "", "extra_namelists": extras}


def _without_threebody(settings: Dict) -> Dict:
    """The &SYSTEM settings with the D3 three-body term off, unless it is typed."""
    if "dftd3_threebody" in typed_system(settings):
        return {}
    text = f"{extra_keywords(settings, 'SYSTEM')}\ndftd3_threebody = .false.".strip()
    extras = {**(settings.get("extra_namelists") or {}), "SYSTEM": text}
    return {"extra_system": "", "extra_namelists": extras}


def _q(text: str) -> str:
    return "'" + str(text).replace("'", "") + "'"


def _without_kpoints(extra_cards: str) -> str:
    cards, _stray = split_cards(extra_cards or "")
    return "\n\n".join(block for name, block in cards if name != "K_POINTS")


def _user_sets_nbnd(settings: Dict) -> bool:
    if int(settings.get("nbnd", 0) or 0) > 0:
        return True
    extra = (settings.get("extra_namelists") or {}).get("SYSTEM", "") or ""
    pairs, _errors = parse_keywords(extra)
    return any(key.strip().lower() == "nbnd" for key, _ in pairs)


def _with_nbnd_placeholder(text: str) -> str:
    start = text.index("&SYSTEM")
    end = text.index("\n/", start)
    return text[:end] + f"\n  nbnd = {NBND_PLACEHOLDER}" + text[end:]


def _nscf_mesh(cell: Cell, settings: Dict, factor: int) -> List[int]:
    mesh = effective_mesh(cell, settings)
    slab = looks_like_slab(cell) and settings.get("slab_kpoints_c1", True)
    out = []
    for axis, value in enumerate(mesh):
        if slab and axis == 2:
            out.append(1)
        else:
            out.append(max(1, int(value)) * max(1, int(factor)))
    return out


def _nscf_shift(cell: Cell, settings: Dict) -> List[int]:
    if settings.get("kpoint_mode") == "Automatic (spacing)":
        return [0, 0, 0]
    shift = [int(v) for v in settings.get("kshift", [0, 0, 0])]
    if looks_like_slab(cell) and settings.get("slab_kpoints_c1", True):
        shift[2] = 0
    return shift


def _energy_grid(opts: Dict, metal: bool) -> List[Tuple[str, str]]:
    """The &ENERGY_GRID entries of epsilon.x: steps of 0.05 eV, or finer for a small broadening."""
    top = max(0.1, float(opts["wf_eps_wmax"]))
    smear = max(0.001, float(opts["wf_eps_smear"]))
    steps = max(1, round(top / min(0.05, smear / 2)))
    entries = [("smeartype", "'gauss'"), ("intersmear", f"{smear:g}")]
    if metal:
        # The intraband term divides by zero at 0 eV, and at any energy with its default broadening.
        entries += [("intrasmear", f"{smear:g}"), ("wmin", f"{top / steps:.8g}")]
        return entries + [("wmax", f"{top:g}"), ("nw", str(steps))]
    return entries + [("wmin", "0.0"), ("wmax", f"{top:g}"), ("nw", str(steps + 1))]


def _namelist(name: str, entries: List[Tuple[str, str]]) -> str:
    width = max(len(key) for key, _ in entries)
    rows = [f"&{name}"] + [f"  {key:<{width}} = {value}" for key, value in entries] + ["/"]
    return "\n".join(rows)


def warnings(cell: Cell, settings: Optional[Dict]) -> List[str]:
    """What the user should know about this workflow; empty for a plain run."""
    settings = {**default_settings(), **(settings or {})}
    opts = options(settings)
    if not is_workflow(settings):
        return []
    notes: List[str] = []
    if opts["wf_neb"]:
        return _neb_warnings(settings, opts) + _upf_warnings(cell, settings, opts)
    if opts["wf_pp_orbitals"]:
        notes += _orbital_warnings(settings)
    if opts["wf_bands"] or opts["wf_phonon_dispersion"]:
        path = kpath.path_for(cell)
        if not path.standard:
            notes.append(
                f"No standard k path is known for this {path.lattice} cell; the path "
                f"{path.text(ascii=True)} through the zone-face centres is written. Edit it in the "
                "bands input if needed."
            )
        repeats = len(translation_symmetries(cell)) + 1
        if repeats > 1:
            notes.append(
                f"This cell holds {repeats} primitive cells (a centred or repeated cell), so the "
                f"bands come out folded and the {path.lattice} path and labels are not those of "
                "the crystal. Tick 'Reduce to the primitive cell' on the Structure tab for the "
                "textbook path and unfolded bands."
            )
    if opts["wf_phonon_gamma"] or opts["wf_phonon_dispersion"]:
        isolated = isolated_in_input(settings)[0]
        if isolated not in ("", "none", "2D"):
            notes.append(
                f"ph.x does not support assume_isolated = '{isolated}', only '2D' (for a slab). "
                "Remove it for phonons."
            )
        occupations = occupations_in_input(settings)
        if occupations == "tetrahedra":
            notes.append(
                "ph.x stops with occupations = 'tetrahedra'. Use tetrahedra_opt, smearing or fixed."
            )
        if "K_POINTS" in user_cards(settings):
            if user_cards(settings)["K_POINTS"].lower().split()[1:2] == ["gamma"]:
                notes.append(
                    "ph.x stops after an scf with K_POINTS gamma. Remove that card; the "
                    "1x1x1 mesh is the same point."
                )
        elif settings.get("kpoint_mode") == "Gamma point only":
            notes.append(
                "The scf is written with a 1x1x1 automatic mesh, the same point as K_POINTS "
                "gamma, because ph.x stops after a K_POINTS gamma run."
            )
        if d3_in_input(settings):
            threebody = typed_system(settings).get("dftd3_threebody", ".false.")
            if threebody.lower().lstrip(".").startswith("t"):
                notes.append(
                    "d3hess.x stops with dftd3_threebody = .true.: phonons have no three-body "
                    "term. Remove that line, and the workflow writes .false."
                )
            else:
                notes.append(
                    "Phonons with grimme-d3 need Quantum ESPRESSO 7.2 or later: d3hess.x writes "
                    "the D3 Hessian that ph.x reads. Every pw.x step uses dftd3_threebody = "
                    ".false., because phonons have no three-body term; do not compare its "
                    "energies with runs that use the default (.true.)."
                )
        if occupations != "fixed":
            # ph.x takes any run without fixed occupations for a metal.
            missing = ["dielectric tensor", "Born charges"]
            if opts["wf_phonon_gamma"]:
                missing.append("IR intensities (written as 0)")
            if opts["wf_phonon_dispersion"]:
                missing.append("LO-TO splitting")
            notes.append(
                f"With occupations = '{occupations}' ph.x treats the system as a metal. For an "
                f"insulator or a molecule these are missing: {', '.join(missing)}. Set "
                "occupations = fixed to get them. For a metal this is right."
            )
        elif opts["wf_phonon_gamma"] and looks_like_slab(cell):
            notes.append(
                "The Gamma phonon step of a slab is written without epsil, so it gives no Born "
                "charges and the IR intensities are written as 0. For an insulating slab add "
                "epsil = .true. to the phG input."
            )
        if settings.get("vdw") in ("xdm", "ts-vdw"):
            notes.append(f"ph.x does not support vdw_corr = {settings.get('vdw')}.")
        if threshold(settings, "conv_thr", 1e-8) > PHONON_CONV_THR:
            notes.append(
                f"Phonons need a tight scf: the workflow's scf uses conv_thr = {PHONON_CONV_THR:g}."
            )
    if opts["wf_epsilon"]:
        notes += _epsilon_warnings(settings)
    if str(opts["wf_extra"]).strip() and any(
        opts[key]
        for key in ("wf_pp_orbitals", "wf_bands", "wf_dos", "wf_pdos", "wf_epsilon")
    ):
        notes.append(
            "The extra steps run last and read the data of the last pw.x run, which is a bands or "
            "nscf run here. Make a workflow of their own for steps that need the scf's."
        )
    if opts["wf_optimize"] != "None":
        notes.append(
            f"The {opts['wf_optimize']} output's final structure is copied into every later "
            "pw.x input when the script runs; k paths and meshes keep the starting cell's "
            "crystal coordinates."
        )
    return notes + _upf_warnings(cell, settings, opts)


def _upf_warnings(cell: Cell, settings: Dict, opts: Dict) -> List[str]:
    if not opts["wf_send_upf"]:
        return []
    missing = missing_pseudos(cell, {**settings, "pseudo_files": settings.get("pseudo_files") or {"": ""}})
    if not missing:
        return []
    return [
        "pseudo_dir = './' is written, but no UPF file is chosen for "
        f"{', '.join(missing)}, so none is copied. Press Scan on the Control tab, or put "
        "the files beside the inputs yourself."
    ]


def _orbital_warnings(settings: Dict) -> List[str]:
    notes = [
        "The HOMO and the LUMO are taken at the Gamma point, counted from the electrons of the "
        "scf. In a crystal the band edges may lie at another k point."
    ]
    if _user_sets_nbnd(settings):
        notes.append("The LUMO needs an empty band: check that nbnd is above the occupied bands.")
    return notes


def _neb_warnings(settings: Dict, opts: Dict) -> List[str]:
    notes = []
    if opts["wf_optimize"] == "None":
        notes.append(
            "neb.x keeps both ends of the path fixed, so they have to be optimised structures. "
            "Choose 'relax' under 'Optimise first' unless they already are."
        )
    else:
        notes.append(
            "Both ends are relaxed first, and the script copies their final positions into the "
            "neb.x input."
        )
    if any(opts[key] for key in STEP_KEYS) or str(opts["wf_extra"]).strip():
        notes.append("The reaction path is written alone; the other steps are left out.")
    if "ATOMIC_POSITIONS" in user_cards(settings):
        notes.append(
            "The typed ATOMIC_POSITIONS card is used for the first image only. Its atoms have to "
            "be in the order of the last image."
        )
    return notes


def _epsilon_warnings(settings: Dict) -> List[str]:
    notes: List[str] = []
    folder = str(settings.get("pseudo_search_dir") or "")
    augmented = pseudos.augmented_files(settings.get("pseudo_files") or {}, folder)
    if augmented:
        notes.append(
            f"epsilon.x of Quantum ESPRESSO 7.5 and earlier stops with ultrasoft and PAW files "
            f"({', '.join(augmented)}). Choose norm-conserving ones."
        )
    if settings.get("kpoint_mode") == "Gamma point only" and "K_POINTS" not in user_cards(settings):
        notes.append(
            "The scf is written with a 1x1x1 automatic mesh, the same point as K_POINTS gamma, "
            "for the epsilon.x step."
        )
    if occupations_in_input(settings) != "fixed":
        notes.append(
            "Without fixed occupations epsilon.x treats the system as a metal and adds the "
            "intraband term. Set occupations = fixed for an insulator or a molecule."
        )
    if _user_sets_nbnd(settings):
        notes.append(
            "epsilon.x counts only transitions into the bands of its nscf run, and needs empty "
            "ones: check that nbnd is well above the occupied bands."
        )
    return notes


def build_workflow(cell: Cell, settings: Optional[Dict] = None) -> List[WorkflowFile]:
    """The run script (first) and every input it runs. Raises ValueError when impossible."""
    settings = {**default_settings(), **(settings or {})}
    opts = options(settings)
    prefix = _prefix(settings)
    if not re.fullmatch(r"[\w.+=@][\w.+=@,-]*", prefix):
        raise ValueError(
            f"The prefix '{prefix}' names every file of the run script. Use only letters, digits "
            "and . _ - + (no spaces, quotes, brackets or slashes)."
        )
    outdir = str(settings.get("outdir") or "./out")
    if opts["wf_send_upf"]:
        settings["pseudo_dir"] = "./"
    if opts["wf_neb"]:
        return _build_neb(cell, settings, opts)
    phonons = bool(opts["wf_phonon_gamma"] or opts["wf_phonon_dispersion"])
    d3_phonons = phonons and d3_in_input(settings)
    if d3_phonons:
        settings.update(_without_threebody(settings))
    spin = bool(settings.get("nspin"))
    nscf_needed = bool(opts["wf_dos"] or opts["wf_pdos"])
    if nscf_needed and settings.get("kpoint_mode") == "Gamma point only":
        raise ValueError(
            "A DOS needs a k-point mesh; choose an automatic mesh on the K-points tab."
        )
    placeholder = not _user_sets_nbnd(settings)
    base_cards = _without_kpoints(settings.get("extra_cards", ""))

    files: List[WorkflowFile] = []
    steps: List[Step] = []
    nbnd_targets: List[str] = []
    band_targets: List[Tuple[str, str, str]] = []  # (pp.x input, homo | lumo, spin)

    def pw(step_name: str, overrides: Dict, note: str, needs_nbnd: bool = False) -> None:
        text = build_input(cell, {**settings, **overrides})
        if needs_nbnd and placeholder:
            text = _with_nbnd_placeholder(text)
            nbnd_targets.append(f"{prefix}.{step_name}.in")
        name = f"{prefix}.{step_name}.in"
        files.append(WorkflowFile(name, text))
        steps.append(Step(name, f"{prefix}.{step_name}.out", "PW", note, pw=True))

    def other(step_name: str, program: str, text: str, note: str) -> None:
        name = f"{prefix}.{step_name}.in"
        files.append(WorkflowFile(name, text.rstrip("\n") + "\n"))
        steps.append(Step(name, f"{prefix}.{step_name}.out", program, note))

    quiet = {"tprnfor": False, "tstress": False}

    optimize = opts["wf_optimize"]
    if optimize != "None":
        pw(optimize, {"calculation": optimize}, f"pw.x {optimize}: optimise the structure")

    scf = {"calculation": "scf"}
    if phonons:
        scf["conv_thr"] = min(threshold(settings, "conv_thr", 1e-8), PHONON_CONV_THR)
    if (phonons or opts["wf_epsilon"]) and settings.get("kpoint_mode") == "Gamma point only":
        # ph.x and epsilon.x cannot use the data of a K_POINTS gamma run; this is the same point.
        scf.update({"kpoint_mode": "Automatic mesh", "kmesh": [1, 1, 1], "kshift": [0, 0, 0]})
    pw("scf", scf, "pw.x scf: self-consistent charge density")

    def plot(name: str, number: int, note: str, entries: Tuple[Tuple[str, str], ...] = ()) -> None:
        """One pp.x run: a quantity of the last pw.x run on the FFT grid, as a cube file."""
        inputpp = [
            ("prefix", _q(prefix)),
            ("outdir", _q(outdir)),
            ("filplot", _q(f"{outdir.rstrip('/')}/{prefix}.{name}")),
            ("plot_num", str(number)),
        ]
        cube = [("iflag", "3"), ("output_format", "6"), ("fileout", _q(f"{prefix}.{name}.cube"))]
        text = _namelist("INPUTPP", inputpp + list(entries)) + "\n" + _namelist("PLOT", cube)
        other(f"pp_{name}", "PP", text, f"pp.x: {note} ({prefix}.{name}.cube)")

    if opts["wf_pp_density"]:
        plot("rho", 0, "charge density")
        if spin:
            plot("spin", 6, "spin density, up minus down")
    if opts["wf_pp_potential"]:
        plot("pot", 11, "electrostatic potential V_bare + V_H")

    if d3_phonons:
        entries = [("prefix", _q(prefix)), ("outdir", _q(outdir))]
        if not opts["wf_phonon_dispersion"]:
            # One cell instead of every replica: less memory and a much smaller file.
            entries.append(("q_gamma", ".true."))
        other(
            "d3hess",
            "D3HESS",
            _namelist("INPUT", entries),
            "d3hess.x: Hessian of the D3 dispersion, read by ph.x",
        )

    insulator = occupations_in_input(settings) == "fixed" and not looks_like_slab(cell)
    if opts["wf_phonon_gamma"]:
        entries = [
            ("prefix", _q(prefix)),
            ("outdir", _q(outdir)),
            ("tr2_ph", "1.0d-14"),
        ]
        if insulator:
            entries.append(("epsil", ".true."))
        entries.append(("fildyn", _q(f"{prefix}.dynG")))
        other(
            "phG",
            "PH",
            f"phonons at Gamma\n{_namelist('INPUTPH', entries)}\n0.0 0.0 0.0",
            "ph.x: phonons at Gamma" + (" with the dielectric tensor and Born charges" if insulator else ""),
        )
        other(
            "dynmat",
            "DYNMAT",
            _namelist("INPUT", [("fildyn", _q(f"{prefix}.dynG")), ("asr", "'crystal'")]),
            f"dynmat.x: modes{' and IR intensities' if insulator else ''} with the acoustic sum rule",
        )

    if opts["wf_pp_orbitals"]:
        noncollinear = is_noncollinear(settings)
        overrides = {
            **quiet,
            "calculation": "nscf",
            "extra_cards": base_cards,
            # Real wavefunctions, so that lsign gives each lobe its sign; not for spinors.
            "kpoint_mode": "Automatic mesh" if noncollinear else "Gamma point only",
            "kmesh": [1, 1, 1],
            "kshift": [0, 0, 0],
        }
        if occupations_in_input(settings).startswith("tetrahedra"):
            overrides.update(_without_typed_occupations(settings), occupations="smearing")
        pw("gnscf", overrides, "pw.x nscf: the states at Gamma, for the orbitals", needs_nbnd=True)
        # A spin-polarised run lists the k point twice: up, then down.
        for kpoint, tag in ((1, "up"), (2, "dn")) if spin and not noncollinear else ((1, ""),):
            for level in ("homo", "lumo"):
                entries = [("kpoint(1)", str(kpoint)), ("kband(1)", _band_placeholder(level, tag))]
                if not noncollinear:
                    entries.append(("lsign", ".true."))
                name = f"{level}_{tag}" if tag else level
                shown = level.upper() + {"up": ", spin up", "dn": ", spin down", "": ""}[tag]
                sign = "|psi|^2" if noncollinear else "|psi|^2 with the sign of psi"
                plot(name, 7, f"{shown}, {sign}", tuple(entries))
                band_targets.append((f"{prefix}.pp_{name}.in", level, tag))

    path = None
    if opts["wf_bands"] or opts["wf_phonon_dispersion"]:
        path = kpath.path_for(cell)
    points = max(10, int(opts["wf_path_points"]))

    if opts["wf_phonon_dispersion"]:
        qmesh = [max(1, int(v)) for v in (opts["wf_qmesh"] or [4, 4, 4])][:3]
        # The Coulomb cutoff of the scf has to be used for the LO-TO term as well.
        two_d = [("loto_2d", ".true.")] if isolated_in_input(settings)[0] == "2D" else []
        while len(qmesh) < 3:
            qmesh.append(1)
        if looks_like_slab(cell):
            qmesh[2] = 1
        other(
            "ph",
            "PH",
            "phonons on a q grid\n"
            + _namelist(
                "INPUTPH",
                [
                    ("prefix", _q(prefix)),
                    ("outdir", _q(outdir)),
                    ("tr2_ph", "1.0d-14"),
                    ("ldisp", ".true."),
                    ("nq1", str(qmesh[0])),
                    ("nq2", str(qmesh[1])),
                    ("nq3", str(qmesh[2])),
                    ("fildyn", _q(f"{prefix}.dyn")),
                ],
            ),
            f"ph.x: dynamical matrices on a {qmesh[0]}x{qmesh[1]}x{qmesh[2]} q grid",
        )
        other(
            "q2r",
            "Q2R",
            _namelist(
                "INPUT",
                [("fildyn", _q(f"{prefix}.dyn")), ("zasr", "'crystal'"), ("flfrc", _q(f"{prefix}.fc"))] + two_d,
            ),
            "q2r.x: real-space force constants",
        )
        other(
            "matdyn",
            "MATDYN",
            _namelist(
                "INPUT",
                [
                    ("asr", "'crystal'"),
                    ("flfrc", _q(f"{prefix}.fc")),
                    ("flfrq", _q(f"{prefix}.freq")),
                    ("flvec", _q(f"{prefix}.modes")),
                    ("q_in_band_form", ".true."),
                    ("q_in_cryst_coord", ".true."),
                ]
                + two_d,
            )
            + "\n"
            + kpath.qpoint_list(cell, path, points),
            f"matdyn.x: phonon dispersion along {path.text(ascii=True)}",
        )
        dos_mesh = [16, 16, 1 if looks_like_slab(cell) else 16]
        other(
            "phdos",
            "MATDYN",
            _namelist(
                "INPUT",
                [
                    ("asr", "'crystal'"),
                    ("flfrc", _q(f"{prefix}.fc")),
                    ("dos", ".true."),
                    ("nk1", str(dos_mesh[0])),
                    ("nk2", str(dos_mesh[1])),
                    ("nk3", str(dos_mesh[2])),
                    ("fldos", _q(f"{prefix}.phdos")),
                    ("flfrq", "' '"),
                    ("flvec", "' '"),
                ]
                + two_d,
            ),
            "matdyn.x: phonon DOS",
        )

    if opts["wf_bands"]:
        card = kpath.kpoints_card(cell, path, points)
        cards = "\n\n".join(block for block in (base_cards, card) if block)
        overrides = {**quiet, "calculation": "bands", "extra_cards": cards}
        if occupations_in_input(settings).startswith("tetrahedra"):
            # They need a uniform mesh. A bands run fills no states, so any other will do.
            overrides.update(_without_typed_occupations(settings), occupations="smearing")
        pw(
            "bands",
            overrides,
            f"pw.x bands: eigenvalues along {path.text(ascii=True)}",
            needs_nbnd=True,
        )
        components = (1, 2) if spin else (None,)
        for component in components:
            tag = {None: "", 1: ".up", 2: ".dn"}[component]
            entries = [
                ("prefix", _q(prefix)),
                ("outdir", _q(outdir)),
                ("filband", _q(f"{prefix}.bands{tag}.dat")),
                ("lsym", ".true."),
            ]
            if component:
                entries.append(("spin_component", str(component)))
            other(
                f"bandsx{tag}",
                "BANDSX",
                _namelist("BANDS", entries),
                "bands.x: band data with the symmetry of each level"
                + (f" (spin {'up' if component == 1 else 'down'})" if component else ""),
            )

    if nscf_needed:
        mesh = _nscf_mesh(cell, settings, int(opts["wf_nscf_factor"]))
        pw(
            "nscf",
            {
                **quiet,
                "calculation": "nscf",
                "occupations": "tetrahedra_opt",
                "kpoint_mode": "Automatic mesh",
                "kmesh": mesh,
                "kshift": _nscf_shift(cell, settings),
                "slab_kpoints_c1": False,
                "extra_cards": base_cards,
            },
            f"pw.x nscf: a {mesh[0]}x{mesh[1]}x{mesh[2]} mesh for the DOS",
            needs_nbnd=True,
        )
        if opts["wf_dos"]:
            other(
                "dos",
                "DOSX",
                _namelist(
                    "DOS",
                    [
                        ("prefix", _q(prefix)),
                        ("outdir", _q(outdir)),
                        ("fildos", _q(f"{prefix}.dos")),
                        ("DeltaE", "0.01"),
                    ],
                ),
                "dos.x: total DOS",
            )
        if opts["wf_pdos"]:
            other(
                "projwfc",
                "PROJWFC",
                _namelist(
                    "PROJWFC",
                    [
                        ("prefix", _q(prefix)),
                        ("outdir", _q(outdir)),
                        ("filpdos", _q(prefix)),
                        ("DeltaE", "0.01"),
                    ],
                ),
                "projwfc.x: DOS projected on atoms and orbitals",
            )

    if opts["wf_epsilon"]:
        if settings.get("kpoint_mode") == "Gamma point only":
            mesh, shift = [1, 1, 1], [0, 0, 0]
        else:
            mesh = _nscf_mesh(cell, settings, int(opts["wf_nscf_factor"]))
            shift = _nscf_shift(cell, settings)
        count = mesh[0] * mesh[1] * mesh[2]
        pw(
            "epsnscf",
            {
                **quiet,
                "calculation": "nscf",
                "kpoint_mode": "Automatic mesh",
                "kmesh": mesh,
                "kshift": shift,
                "slab_kpoints_c1": False,
                "full_kpoint_grid": True,
                "extra_cards": base_cards,
            },
            f"pw.x nscf: all {count} k points of a {mesh[0]}x{mesh[1]}x{mesh[2]} mesh, for epsilon.x",
            needs_nbnd=True,
        )
        metal = occupations_in_input(settings) != "fixed"
        inputpp = [("prefix", _q(prefix)), ("outdir", _q(outdir)), ("calculation", "'eps'")]
        other(
            "eps",
            "EPSILON",
            _namelist("INPUTPP", inputpp) + "\n" + _namelist("ENERGY_GRID", _energy_grid(opts, metal)),
            "epsilon.x: dielectric function of independent particles",
        )

    extras = extra_steps.parse(str(opts["wf_extra"]))
    extra_steps.check_names(extras, [step.input[len(prefix) + 1 : -3] for step in steps])
    for extra in extras:
        text = extra_steps.filled(extra, prefix, outdir)
        files.append(WorkflowFile(f"{prefix}.{extra.name}.in", text + "\n"))
        command = extra.program if extra.serial else f"$MPI {extra.program}"
        steps.append(
            Step(
                f"{prefix}.{extra.name}.in",
                f"{prefix}.{extra.name}.out",
                command,
                f"{extra.program}: extra step",
                extra=True,
            )
        )

    script = _script(settings, opts, steps, optimize, nbnd_targets, band_targets)
    return [WorkflowFile(script_name(settings), script)] + files


def _band_placeholder(level: str, tag: str) -> str:
    return f"@{level.upper()}{'_' + tag.upper() if tag else ''}@"


# --------------------------------------------------------------------------
# reaction path
# --------------------------------------------------------------------------


def _moved_positions(cell: Cell, settings: Dict, delta: np.ndarray) -> str:
    """The ATOMIC_POSITIONS card of the structure with each atom moved by ``delta`` (fractional)."""
    card = build_atomic_positions(cell, settings).splitlines()
    lattice = np.asarray(cell.lattice, dtype=float)
    moves = np.asarray(delta, dtype=float)
    if not str(settings.get("position_units", POSITION_UNITS[0])).startswith("crystal"):
        moves = moves @ lattice
        side = _makov_payne_side(cell, settings)
        if side:
            # The writer turns the cube onto x, y, z here.
            moves = moves @ lattice.T / side
    rows = [card[0]]
    for line, move in zip(card[1:], moves):
        symbol, *values = line.split()
        moved = [float(value) + float(step) for value, step in zip(values, move)]
        rows.append("  {:<3} {: >16.10f} {: >16.10f} {: >16.10f}".format(symbol, *moved))
    return "\n".join(rows)


def _build_neb(cell: Cell, settings: Dict, opts: Dict) -> List[WorkflowFile]:
    """[relax of both ends] and one neb.x run between them."""
    source = str(opts["wf_neb_end"] or "").strip()
    if not source:
        raise ValueError("A reaction path needs its end: choose the end structure on the Workflow tab.")
    optimize = opts["wf_optimize"]
    if optimize == "vc-relax":
        raise ValueError(
            "neb.x keeps one cell for the whole path, so its ends cannot be optimised with "
            "vc-relax. Choose relax."
        )
    prefix = _prefix(settings)
    count = max(MIN_IMAGES, int(opts["wf_neb_images"]))
    delta = path_end.displacement(cell, path_end.read_end_structure(source))
    path_end.check_path(cell, delta, count)
    last = _moved_positions(cell, settings, delta)

    files: List[WorkflowFile] = []
    steps: List[Step] = []

    def add(name: str, program: str, text: str, note: str) -> None:
        files.append(WorkflowFile(f"{prefix}.{name}.in", text))
        steps.append(Step(f"{prefix}.{name}.in", f"{prefix}.{name}.out", program, note))

    if optimize != "None":
        text = build_input(cell, {**settings, "calculation": optimize})
        add("first", "PW", text, f"pw.x {optimize}: optimise the start of the path")
        text = _with_positions(text, lambda card: _with_flags(last, card))
        add("last", "PW", text, f"pw.x {optimize}: optimise the end of the path")

    engine = build_input(cell, {**settings, "calculation": "scf", "tprnfor": True, "tstress": False})
    engine = _with_positions(
        engine,
        lambda card: f"BEGIN_POSITIONS\nFIRST_IMAGE\n{card}\nLAST_IMAGE\n{last}\nEND_POSITIONS",
    )
    path = [
        ("string_method", "'neb'"),
        ("restart_mode", "'from_scratch'"),
        ("num_of_images", str(count)),
        ("nstep_path", str(max(1, int(settings.get("nstep", 100))))),
        ("opt_scheme", "'broyden'"),
        ("CI_scheme", "'auto'" if opts["wf_neb_climb"] else "'no-CI'"),
        ("path_thr", "0.05"),
    ]
    text = (
        f"BEGIN\nBEGIN_PATH_INPUT\n{_namelist('PATH', path)}\nEND_PATH_INPUT\n"
        f"BEGIN_ENGINE_INPUT\n{engine.rstrip()}\nEND_ENGINE_INPUT\nEND\n"
    )
    climb = ", the highest one climbing" if opts["wf_neb_climb"] else ""
    add("neb", "NEB", text, f"neb.x: the path over {count} images{climb}")
    return [WorkflowFile(script_name(settings), _script(settings, opts, steps, optimize, [], []))] + files


def _with_positions(text: str, change) -> str:
    """A pw.x input with its ATOMIC_POSITIONS card replaced by ``change(card)``."""
    blocks = text.rstrip("\n").split("\n\n")
    where = next(i for i, block in enumerate(blocks) if block.startswith("ATOMIC_POSITIONS"))
    blocks[where] = change(blocks[where])
    return "\n\n".join(blocks) + "\n"


def _with_flags(card: str, typed: str) -> str:
    """``card`` with the if_pos flags of a typed card, so that both ends keep the same atoms fixed."""
    flags = [line.split()[4:7] for line in typed.splitlines()[1:]]
    rows = card.splitlines()
    if len(flags) != len(rows) - 1 or not any(len(flag) == 3 for flag in flags):
        return card
    return "\n".join(rows[:1] + [" ".join([row, *flag]) for row, flag in zip(rows[1:], flags)])


def _script(
    settings,
    opts,
    steps: List[Step],
    optimize: str,
    nbnd_targets: List[str],
    band_targets: List[Tuple[str, str, str]],
) -> str:
    prefix = _prefix(settings)
    np_default = max(1, int(opts["wf_np"]))
    width = max(len(step.input) for step in steps)
    lines = [
        "#!/bin/bash",
        f"# Quantum ESPRESSO workflow for '{prefix}', written by the MoleditPy",
        "# Quantum ESPRESSO Input Generator. Every step runs in this directory, in",
        "# order, and the script stops at the first step that fails.",
        "#",
        f"#   bash {script_name(settings)}        (or submit it with Job Manager)",
        "#",
    ]
    for number, step in enumerate(steps, 1):
        lines.append(f"#   {number:>2}. {step.input:<{width}}  {step.note}")
    lines += [
        "",
        "set -eu",
        "# A batch system may run a copy of this script kept somewhere else.",
        'DIR="$(dirname "$0")"',
        f'[ -f "$DIR/{steps[0].input}" ] || DIR="${{SLURM_SUBMIT_DIR:-${{PBS_O_WORKDIR:-$DIR}}}}"',
        'cd "$DIR"',
        "",
        f"# MPI processes: NP if set, else the scheduler's task count, else {np_default}.",
        f"NP=${{NP:-${{SLURM_NTASKS:-${{PBS_NP:-{np_default}}}}}}}",
        "# How each program is started. Edit to match the machine (srun, full paths, ...).",
        'MPI="mpirun -np $NP"',
        'PW="$MPI pw.x"',
    ]
    used = {step.program for step in steps}
    commands = {
        "PP": 'PP="$MPI pp.x"',
        "NEB": 'NEB="$MPI neb.x"',
        "D3HESS": 'D3HESS="$MPI d3hess.x"',
        "PH": 'PH="$MPI ph.x"',
        "DYNMAT": 'DYNMAT="dynmat.x"',
        "Q2R": 'Q2R="q2r.x"',
        "MATDYN": 'MATDYN="matdyn.x"',
        "BANDSX": 'BANDSX="$MPI bands.x"',
        "DOSX": 'DOSX="dos.x"',
        "PROJWFC": 'PROJWFC="$MPI projwfc.x"',
        "EPSILON": 'EPSILON="$MPI epsilon.x"',
    }
    lines += [commands[key] for key in commands if key in used]
    lines += [
        "",
        "# run <input> <output> <program...>: run one step; stop unless it ends with JOB DONE.",
        "DONE=yes",
        "run() {",
        '    local input=$1 output=$2',
        "    shift 2",
        "    echo \"$(date '+%Y-%m-%d %H:%M:%S')  $*  -in $input  > $output\"",
        '    if ! "$@" -in "$input" > "$output"; then',
        '        echo "Stopped: $* failed on $input; see $output" >&2',
        "        exit 1",
        "    fi",
        '    if [ -n "$DONE" ] && ! grep -q "JOB DONE" "$output"; then',
        '        echo "Stopped: $output does not end with JOB DONE" >&2',
        "        exit 1",
        "    fi",
        "}",
    ]
    if opts["wf_neb"] and optimize != "None":
        lines += _TAKE_IMAGE
    elif optimize != "None":
        lines += [
            "",
            "# take_geometry <optimisation output> <pw.x input>: replace the input's",
            "# CELL_PARAMETERS and ATOMIC_POSITIONS cards with the final ones.",
            "take_geometry() {",
            "    awk -v out=\"$1\" '",
            "        BEGIN {",
            "            while ((getline line < out) > 0) {",
            '                if (line ~ /Begin final coordinates/) { grab = 1; card = ""; continue }',
            "                if (line ~ /End final coordinates/) { grab = 0; continue }",
            "                if (!grab) continue",
            '                if (line ~ /^CELL_PARAMETERS/ || line ~ /^ATOMIC_POSITIONS/) { split(line, w, /[ ({]/); card = w[1]; block[card] = line; continue }',
            '                if (line ~ /^[ \\t]*$/) { card = ""; continue }',
            '                if (card != "") block[card] = block[card] "\\n" line',
            "            }",
            "        }",
            '        /^CELL_PARAMETERS/ || /^ATOMIC_POSITIONS/ {',
            "            split($0, w, /[ ({]/)",
            "            if (w[1] in block) { print block[w[1]]; skip = 1; next }",
            "        }",
            '        skip && /^[ \\t]*$/ { skip = 0 }',
            "        !skip { print }",
            "    ' \"$2\" > \"$2.tmp\" && mv \"$2.tmp\" \"$2\"",
            "}",
        ]
    if nbnd_targets:
        occupied = "int(n + 0.5)" if is_noncollinear(settings) else "int((n + 1) / 2)"
        lines += [
            "",
            "# Bands for the bands and nscf runs: the occupied ones plus half again",
            "# (at least 8 more), from the electron count the scf output reports.",
            "count_bands() {",
            "    awk '/number of electrons/ && !n { for (i = 1; i <= NF; i++) if ($i == \"=\") { n = $(i + 1) + 0; break } }",
            f"         END {{ occ = {occupied}; extra = int(occ / 2); if (extra < 8) extra = 8; print occ + extra }}' \"$1\"",
            "}",
        ]
    if band_targets:
        lines += _count_homo(settings, any(tag for _name, _level, tag in band_targets))
    lines += ["", 'echo "Workflow started on $(hostname), $NP MPI processes"']
    later_pw = [step.input for step in steps if step.pw][1:]
    ends = {f"{prefix}.first.in": "FIRST_IMAGE", f"{prefix}.last.in": "LAST_IMAGE"} if opts["wf_neb"] else {}
    spin_down = {name for name, level, tag in band_targets if tag == "dn" and level == "homo"}
    for step in steps:
        if step.extra:
            # Not every program ends with JOB DONE; its exit status has to do.
            command = f"DONE= run {step.input} {step.output} {step.program}"
        else:
            command = f"run {step.input} {step.output} ${step.program}"
        if step.input in spin_down:
            # A fully polarised system has no occupied spin-down state.
            command = f'if [ "$HOMO_DN" -gt 0 ]; then {command}; fi'
        lines.append(command)
        if step.input in ends:
            lines += _needs_final_structure(optimize, step.output)
            lines.append(f"take_image {step.output} {prefix}.neb.in {ends[step.input]}")
        if step.program == "NEB":
            lines += [
                f'grep -q "neb: convergence achieved" {step.output} || {{',
                f'    echo "Stopped: the path did not converge; see {step.output}" >&2',
                "    exit 1",
                "}",
            ]
        if optimize != "None" and step.input == f"{prefix}.{optimize}.in":
            lines += _needs_final_structure(optimize, step.output)
            for target in later_pw:
                lines.append(f"take_geometry {step.output} {target}")
        if step.input == f"{prefix}.scf.in" and nbnd_targets:
            lines.append(f"NBND=$(count_bands {step.output})")
            lines.append('echo "nbnd = $NBND for the bands and nscf runs"')
            for target in nbnd_targets:
                lines.append(
                    f'sed "s/{NBND_PLACEHOLDER}/$NBND/" {target} > {target}.tmp && mv {target}.tmp {target}'
                )
        if step.input == f"{prefix}.scf.in" and band_targets:
            tags = sorted({tag for _name, _level, tag in band_targets}, reverse=True)
            for tag in tags:
                variable = f"HOMO_{tag.upper()}" if tag else "HOMO"
                lines.append(f'{variable}=$(count_homo {step.output} "{tag}")')
                lines.append(f'echo "{variable} = band ${variable}"')
            for target, level, tag in band_targets:
                variable = f"HOMO_{tag.upper()}" if tag else "HOMO"
                value = f"${variable}" if level == "homo" else f"$(({variable} + 1))"
                lines.append(
                    f'sed "s/{_band_placeholder(level, tag)}/{value}/" {target} > {target}.tmp '
                    f"&& mv {target}.tmp {target}"
                )
    lines += ['echo "$(date \'+%Y-%m-%d %H:%M:%S\')  Workflow finished"', ""]
    return "\n".join(lines)


def _needs_final_structure(optimize: str, output: str) -> List[str]:
    return [
        f'grep -q "End final coordinates" {output} || {{',
        f'    echo "Stopped: the {optimize} did not reach a final structure; see {output}" >&2',
        "    exit 1",
        "}",
    ]


_TAKE_IMAGE = [
    "",
    "# take_image <relax output> <neb.x input> <FIRST_IMAGE | LAST_IMAGE>: replace the",
    "# ATOMIC_POSITIONS card of that image with the final one.",
    "take_image() {",
    "    awk -v out=\"$1\" -v image=\"$3\" '",
    "        BEGIN {",
    "            while ((getline line < out) > 0) {",
    '                if (line ~ /Begin final coordinates/) { grab = 1; card = ""; continue }',
    "                if (line ~ /End final coordinates/) { grab = 0; continue }",
    "                if (!grab) continue",
    "                if (line ~ /^ATOMIC_POSITIONS/) { on = 1; card = line; continue }",
    "                if (line ~ /^[ \\t]*$/) { on = 0; continue }",
    '                if (on) card = card "\\n" line',
    "            }",
    "        }",
    "        $1 ~ /_IMAGE$/ || /^END_POSITIONS/ { here = ($1 == image); skip = 0 }",
    '        here && /^ATOMIC_POSITIONS/ && card != "" { print card; skip = 1; next }',
    "        !skip { print }",
    "    ' \"$2\" > \"$2.tmp\" && mv \"$2.tmp\" \"$2\"",
    "}",
]


def _count_homo(settings: Dict, spin: bool) -> List[str]:
    """The script function that numbers the highest occupied band from the scf output."""
    if is_noncollinear(settings):
        band = "int(n + 0.5)"
    elif spin:
        band = 'int((tag == "dn" ? n - m : n + m) / 2 + 0.5)'
    else:
        band = "int((n + 1) / 2)"
    return [
        "",
        "# count_homo <scf output> <up | dn | nothing>: the highest occupied band.",
        "count_homo() {",
        "    awk -v tag=\"$2\" '",
        '        /number of electrons/ && !n { for (i = 1; i <= NF; i++) if ($i == "=") { n = $(i + 1) + 0; break } }',
        '        /total magnetization/ { for (i = 1; i <= NF; i++) if ($i == "=") { m = $(i + 1) + 0; break } }',
        f"        END {{ print {band} }}' \"$1\"",
        "}",
    ]


def preview(files: List[WorkflowFile]) -> str:
    """All files of a workflow as one text, each under a header line."""
    parts = []
    for item in files:
        parts.append(f"# ===== {item.name} " + "=" * max(4, 60 - len(item.name)))
        parts.append(item.content.rstrip("\n"))
        parts.append("")
    return "\n".join(parts) + "\n"
