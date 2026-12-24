"""Workflow steps typed by the user: any Quantum ESPRESSO program with its input.

The text holds one block per step. A line ``@ program.x name`` starts a step and
the lines after it are its input file, ``prefix.name.in``. ``serial`` at the end
of the header runs the program without mpirun::

    @ pp.x elf
    &INPUTPP
      prefix = '{prefix}'
      ...

``{prefix}`` and ``{outdir}`` are replaced by those of the workflow. Lines that
start with ``#`` between the header and the input are notes and are not written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Collection, Dict, List

_HEADER = re.compile(r"@\s*(?P<program>[\w.+-]+\.x)\s+(?P<name>[\w.+-]+)(?P<serial>\s+serial)?\s*$")


@dataclass(frozen=True)
class ExtraStep:
    program: str
    name: str
    text: str
    serial: bool = False


def parse(text: str) -> List[ExtraStep]:
    """The steps of the typed text. Raises ValueError for text that is not a step."""
    found: List[list] = []
    for line in str(text or "").splitlines():
        if line.startswith("@"):
            match = _HEADER.match(line)
            if not match:
                raise ValueError(
                    f"Extra steps: '{line.strip()}' is not a step header. Write "
                    "'@ program.x name', for example '@ pp.x elf'."
                )
            found.append([match, []])
        elif found:
            found[-1][1].append(line)
        elif line.strip():
            raise ValueError("Extra steps: the text has to start with a line '@ program.x name'.")
    steps = []
    for match, lines in found:
        while lines and (not lines[0].strip() or lines[0].startswith("#")):
            lines.pop(0)
        body = "\n".join(lines).rstrip()
        if not body.strip():
            raise ValueError(f"Extra steps: '{match['program']} {match['name']}' has no input text.")
        steps.append(ExtraStep(match["program"], match["name"], body, bool(match["serial"])))
    return steps


def check_names(steps: List[ExtraStep], taken: Collection[str]) -> None:
    """Each step writes its own files, so its name has to be free."""
    # Windows and macOS do not tell upper from lower case in file names.
    used = {name.lower() for name in taken}
    for step in steps:
        if step.name.lower() in used:
            raise ValueError(f"Extra steps: the name '{step.name}' is used twice. Choose another one.")
        used.add(step.name.lower())


def filled(step: ExtraStep, prefix: str, outdir: str) -> str:
    """The input text with the workflow's prefix and outdir."""
    return step.text.replace("{prefix}", prefix).replace("{outdir}", outdir.rstrip("/") or outdir)


def _cube(name: str, plot_num: int, extra: str = "", note: str = "") -> str:
    """One pp.x step that writes a quantity on the FFT grid as a cube file."""
    return (
        f"@ pp.x {name}\n{note}&INPUTPP\n  prefix   = '{{prefix}}'\n  outdir   = '{{outdir}}'\n"
        f"  filplot  = '{{outdir}}/{{prefix}}.{name}'\n  plot_num = {plot_num}\n{extra}/\n"
        f"&PLOT\n  iflag         = 3\n  output_format = 6\n  fileout       = '{{prefix}}.{name}.cube'\n/\n"
    )


_NAMES = "  prefix = '{prefix}'\n  outdir = '{outdir}'\n"

#: Label -> text to insert.
TEMPLATES: Dict[str, str] = {
    "pp.x: electron localization function (ELF)": _cube("elf", 8),
    "pp.x: total potential": _cube("vtot", 1),
    "pp.x: one state |psi|^2 at a k point": _cube(
        "psi", 7, "  kpoint(1) = 1\n  kband(1)  = 1\n", "# Set the k point and the band.\n"
    ),
    "pp.x: states in an energy window": _cube(
        "ildos",
        10,
        "  emin = -2.0\n  emax = 0.0\n",
        "# emin and emax in eV, on the energy scale of the pw.x output.\n",
    ),
    "pp.x: STM image": _cube(
        "stm",
        5,
        "  sample_bias = -0.0735\n",
        "# sample_bias in Ry; negative shows occupied states. Needs a few empty bands (nbnd).\n",
    ),
    "pp.x, average.x: planar average of the potential along c": f"""\
@ pp.x vplot
&INPUTPP
{_NAMES}  filplot = '{{outdir}}/{{prefix}}.vplot'
  plot_num = 11
/

@ average.x average serial
# Files, their weights, points, direction (3 = c) and averaging window in bohr. Writes avg.dat.
1
{{outdir}}/{{prefix}}.vplot
1.0
1000
3
5.0
""",
    "plan_avg.x: planar average of every state": f"""\
@ plan_avg.x planavg
&inputpp
{_NAMES}  filplot = '{{prefix}}.planavg'
/
""",
    "ppacf.x: exchange-correlation by coupling constant": f"""\
@ ppacf.x ppacf
&ppacf
  prefix   = '{{prefix}}'
  outdir   = '{{outdir}}/'
  n_lambda = 5
/
""",
    "fs.x: Fermi surface (XCrySDen)": f"""\
@ fs.x fs
# For a metal, on a dense unshifted k mesh. Writes {{prefix}}_fs.bxsf.
&fermi
{_NAMES}/
""",
    "ph.x: polarizability at imaginary frequencies (fpol)": f"""\
@ ph.x fpol
# For an insulator or a molecule (occupations = fixed). Not after K_POINTS gamma.
polarizability at imaginary frequencies
&INPUTPH
{_NAMES}  tr2_ph = 1.0d-14
  epsil  = .true.
  trans  = .false.
  zeu    = .false.
  fpol   = .true.
  fildyn = '{{prefix}}.dynfpol'
/
0.0 0.0 0.0
FREQUENCIES
5
0.0 0.0
0.0 0.1
0.0 0.2
0.0 0.5
0.0 1.0
""",
    "ph.x, dynmat.x: Raman and IR intensities": f"""\
@ ph.x raman
# Needs an LDA functional, norm-conserving files and occupations = fixed. Not after K_POINTS gamma.
phonons at Gamma with Raman tensors
&INPUTPH
{_NAMES}  tr2_ph = 1.0d-14
  epsil  = .true.
  lraman = .true.
  fildyn = '{{prefix}}.dynraman'
/
0.0 0.0 0.0

@ dynmat.x ramanmodes serial
&INPUT
  fildyn = '{{prefix}}.dynraman'
  asr    = 'crystal'
/
""",
    "hp.x: Hubbard U from linear response": f"""\
@ hp.x hp
# Needs a HUBBARD card (Advanced tab) with a starting U, 0.0001 for example.
&inputhp
{_NAMES}  nq1 = 2, nq2 = 2, nq3 = 2
  conv_thr_chi = 1.0d-8
/
""",
    "turbo_lanczos.x, turbo_spectrum.x: absorption of a molecule (TDDFPT)": f"""\
@ turbo_lanczos.x lanczos
# Needs K_POINTS gamma and occupations = fixed, without spin polarisation.
&lr_input
{_NAMES}  restart_step = 250
/
&lr_control
  itermax = 500
  ipol    = 4
/

@ turbo_spectrum.x spectrum serial
# units = 1: energies in eV; epsil is the broadening in Ry. Writes {{prefix}}.plot_S.dat.
&lr_input
{_NAMES}  itermax0      = 500
  itermax       = 10000
  extrapolation = 'osc'
  epsil         = 0.01
  units         = 1
  start         = 0.0
  end           = 30.0
  increment     = 0.01
  ipol          = 4
/
""",
    "turbo_davidson.x: lowest excited states of a molecule (TDDFPT)": f"""\
@ turbo_davidson.x davidson
# Needs K_POINTS gamma and occupations = fixed, without spin polarisation. Energies in Ry.
&lr_input
{_NAMES}/
&lr_dav
  num_eign          = 5
  num_init          = 10
  num_basis_max     = 100
  residue_conv_thr  = 1.0d-4
  start             = 0.0
  finish            = 2.0
  step              = 0.001
  broadening        = 0.005
  reference         = 0.5
/
""",
    "turbo_eels.x, turbo_spectrum.x: electron energy loss of a crystal": f"""\
@ turbo_eels.x eels
# q1, q2, q3: the transferred momentum in 2pi/a. Not after K_POINTS gamma.
&lr_input
{_NAMES}  restart_step = 250
/
&lr_control
  approximation = 'TDDFT'
  calculator    = 'lanczos'
  itermax       = 500
  q1 = 0.1, q2 = 0.0, q3 = 0.0
/

@ turbo_spectrum.x eelspectrum serial
&lr_input
{_NAMES}  eels          = .true.
  itermax0      = 500
  itermax       = 10000
  extrapolation = 'osc'
  epsil         = 0.035
  units         = 1
  start         = 0.0
  end           = 50.0
  increment     = 0.05
/
""",
    "pwcond.x: complex bands along c": f"""\
@ pwcond.x cond
# c along z, with an atomic layer at z = 0; 2^N MPI processes. energy0 (eV) is measured from the Fermi energy. Last lines: k points across c, then energies.
&inputcond
  outdir    = '{{outdir}}'
  prefixl   = '{{prefix}}'
  band_file = '{{prefix}}.cbands'
  ikind     = 0
  energy0   = 1.0
  denergy   = -0.1
  ewind     = 1.0
  epsproj   = 1.0d-3
/
1
0.0 0.0 1.0
21
""",
    "open_grid.x: unfold the k points to the full grid": f"""\
@ open_grid.x opengrid
# Writes the data under the prefix {{prefix}}_open.
&inputpp
{_NAMES}/
""",
}
