"""Locate UPF pseudopotential files on disk instead of guessing their names."""

from __future__ import annotations

import os
import re
import shutil
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from .writer import pseudo_filename

_UPF2_FUNCTIONAL = re.compile(r"""\bfunctional\s*=\s*["']([^"']*)["']""")
_UPF1_FUNCTIONAL = re.compile(r"^\s*(.+?)\s+Exchange-Correlation functional")
_ELEMENT_TOKEN = re.compile(r"^([A-Za-z]{1,2})(?=[._\-]|$)")


def element_of(filename: str) -> Optional[str]:
    """Element a UPF filename belongs to, e.g. ``Si.pbe-n-kjpaw_psl.1.0.0.UPF`` -> Si.

    The leading token is delimited by ``.``, ``_`` or ``-``, so ``C.pbe...`` and
    ``Ca.pbe...`` do not collide.
    """
    match = _ELEMENT_TOKEN.match(os.path.basename(str(filename)))
    if not match:
        return None
    token = match.group(1)
    return token[0].upper() + token[1:].lower()


def scan_folder(folder: str) -> Dict[str, List[str]]:
    """Map element -> UPF filenames found in ``folder`` (case-insensitive suffix)."""
    found: Dict[str, List[str]] = {}
    if not folder or not os.path.isdir(folder):
        return found
    for entry in sorted(os.listdir(folder)):
        if not entry.lower().endswith(".upf"):
            continue
        if not os.path.isfile(os.path.join(folder, entry)):
            continue
        element = element_of(entry)
        if element:
            found.setdefault(element, []).append(entry)
    return found


_UPF2_TYPE = re.compile(r"""\bpseudo_type\s*=\s*["']([^"']*)["']""", re.IGNORECASE)
_UPF1_TYPE = re.compile(r"\s*(NC|SL|US|USPP|PAW)\s+\S.*pseudopotential", re.IGNORECASE)

# input_dft names by the exchange and correlation terms a UPF header may give instead.
_FUNCTIONAL_TERMS = (
    ({"PBX", "PBC"}, "PBE"),
    ({"PSX", "PSC"}, "PBEsol"),
    ({"REVX", "PBC"}, "revPBE"),
    ({"GGX", "GGC"}, "PW91"),
    ({"B88", "BLYP"}, "BLYP"),
    ({"SLA", "PZ"}, "LDA"),
)
_FUNCTIONAL_NAMES = {
    name.upper(): name for name in ("PBE", "PBEsol", "revPBE", "BLYP", "PW91", "SCAN")
}
_FUNCTIONAL_NAMES.update({"PZ": "LDA", "LDA": "LDA"})


def functional_name(text: str) -> str:
    """The input_dft name of a UPF header's functional, or "" when it is not known."""
    tokens = re.split(r"[\s+\-]+", text.strip().upper())
    if tokens[-1] in _FUNCTIONAL_NAMES:
        return _FUNCTIONAL_NAMES[tokens[-1]]
    for terms, name in _FUNCTIONAL_TERMS:
        if terms <= set(tokens):
            return name
    return ""


def functional_of(path: str) -> str:
    """The functional a UPF file was made for, or "" when the header does not say."""
    try:
        info = os.stat(path)
        return _functional_of(path, info.st_mtime_ns, info.st_size)
    except OSError:
        return ""


@lru_cache(maxsize=1024)
def _functional_of(path: str, _mtime: int, _size: int) -> str:
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = _UPF2_FUNCTIONAL.search(line) or _UPF1_FUNCTIONAL.match(line)
            if match:
                return functional_name(match.group(1))
            if "<PP_MESH" in line:
                break  # the header is over
    return ""


def augmented_files(chosen: Dict[str, str], folder: str) -> List[str]:
    """The chosen files that are ultrasoft or PAW, by their headers."""
    return [name for name in chosen.values() if name and _is_augmented(os.path.join(folder, name))]


def _is_augmented(path: str) -> bool:
    try:
        info = os.stat(path)
        return _read_augmented(path, info.st_mtime_ns, info.st_size)
    except OSError:
        return False


@lru_cache(maxsize=1024)
def _read_augmented(path: str, _mtime: int, _size: int) -> bool:
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = _UPF2_TYPE.search(line) or _UPF1_TYPE.match(line)
            if match:
                return match.group(1).strip().upper() in ("US", "USPP", "PAW")
            if "<PP_MESH" in line:
                break  # the header is over
    return False


def _functional_rank(found: str, wanted: str) -> int:
    if not wanted or found == wanted:
        return 0
    return 1 if not found or found == "PBE" else 2


def match_elements(
    elements: Sequence[str], folder: str, pattern: str = "", functional: str = ""
) -> Tuple[Dict[str, str], List[str]]:
    """Pick one UPF per element; returns (chosen, elements with nothing found).

    A file named by ``pattern`` comes first, then one made for ``functional``.
    """
    available = scan_folder(folder)
    chosen: Dict[str, str] = {}
    missing: List[str] = []
    for element in elements:
        element = str(element).strip().capitalize()
        candidates = available.get(element)
        if candidates:
            expected = pseudo_filename(element, pattern).lower()
            chosen[element] = min(
                candidates,
                key=lambda name: (
                    name.lower() != expected,
                    _functional_rank(functional_of(os.path.join(folder, name)), functional),
                    # Plain "Si.UPF" beats a long variant spelling.
                    len(name),
                    name,
                ),
            )
        elif element not in missing:
            missing.append(element)
    return chosen, missing


def functional_warnings(chosen: Dict[str, str], folder: str, functional: str = "") -> List[str]:
    """Files made for another functional than ``functional``, or than each other."""
    found = {
        element: functional_of(os.path.join(folder, name)) for element, name in chosen.items()
    }
    known = {element: name for element, name in found.items() if name}
    if not functional:
        if len(set(known.values())) < 2:
            return []
        listed = ", ".join(f"{chosen[element]} ({name})" for element, name in known.items())
        return [f"The UPF files were made for different functionals, and pw.x stops: {listed}."]
    # There are few SCAN sets, and PBE ones are the usual stand-in.
    accepted = {functional, "PBE"} if functional == "SCAN" else {functional}
    wrong = [f"{chosen[el]} ({name})" for el, name in known.items() if name not in accepted]
    if not wrong:
        return []
    return [f"input_dft = {functional}, but made for another functional: {', '.join(wrong)}."]


def copy_into(
    chosen: Dict[str, str], source_folder: str, destination_folder: str
) -> List[str]:
    """Copy the selected UPFs into ``pseudo_dir``; returns the copied filenames."""
    if not chosen:
        return []
    if not os.path.isdir(source_folder):
        raise ValueError(f"Pseudopotential folder not found:\n{source_folder}")
    os.makedirs(destination_folder, exist_ok=True)

    copied: List[str] = []
    for filename in chosen.values():
        source = os.path.join(source_folder, filename)
        target = os.path.join(destination_folder, filename)
        if os.path.abspath(source) == os.path.abspath(target):
            continue
        shutil.copyfile(source, target)
        copied.append(filename)
    return copied
