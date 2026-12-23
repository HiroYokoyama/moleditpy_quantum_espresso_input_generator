import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qe_input_generator import cell_model as cm  # noqa: E402
from qe_input_generator import pseudos, writer  # noqa: E402


# -- UPF discovery ---------------------------------------------------------


@pytest.mark.parametrize(
    "filename,element",
    [
        ("Si.UPF", "Si"),
        ("Si.pbe-n-kjpaw_psl.1.0.0.UPF", "Si"),
        ("si_pbe_v1.4.uspp.F.UPF", "Si"),
        ("Fe_ONCV_PBE-1.0.upf", "Fe"),
        ("C.pz-vbc.UPF", "C"),
        ("Ca.pbe-spn-kjpaw_psl.1.0.0.UPF", "Ca"),
        ("O.UPF", "O"),
    ],
)
def test_element_of(filename, element):
    assert pseudos.element_of(filename) == element


def test_element_of_rejects_junk():
    assert pseudos.element_of("1234.UPF") is None


def test_element_token_does_not_confuse_c_and_ca():
    assert pseudos.element_of("C.pbe.UPF") == "C"
    assert pseudos.element_of("Ca.pbe.UPF") == "Ca"


@pytest.fixture
def upf_folder(tmp_path):
    for name in (
        "Si.pbe-n-kjpaw_psl.1.0.0.UPF",
        "Si.UPF",
        "O.pbe-n-kjpaw_psl.1.0.0.UPF",
        "readme.txt",
        "Fe_ONCV_PBE-1.0.upf",
    ):
        (tmp_path / name).write_text("dummy", encoding="utf-8")
    return tmp_path


def test_scan_folder_groups_by_element(upf_folder):
    found = pseudos.scan_folder(str(upf_folder))
    assert set(found) == {"Si", "O", "Fe"}
    assert len(found["Si"]) == 2


def test_scan_folder_ignores_non_upf(upf_folder):
    assert "Readme" not in pseudos.scan_folder(str(upf_folder))


def test_scan_folder_handles_a_missing_directory(tmp_path):
    assert pseudos.scan_folder(str(tmp_path / "nope")) == {}
    assert pseudos.scan_folder("") == {}


def test_match_elements_prefers_the_shortest_name(upf_folder):
    chosen, missing = pseudos.match_elements(["Si"], str(upf_folder))
    assert chosen == {"Si": "Si.UPF"}
    assert missing == []


def test_match_elements_reports_missing(upf_folder):
    chosen, missing = pseudos.match_elements(["Si", "Cu"], str(upf_folder))
    assert "Si" in chosen
    assert missing == ["Cu"]


def test_match_elements_is_case_insensitive(upf_folder):
    chosen, _ = pseudos.match_elements(["si", "fe"], str(upf_folder))
    assert set(chosen) == {"Si", "Fe"}


def test_copy_into(upf_folder, tmp_path):
    destination = tmp_path / "pseudo_dir"
    chosen, _ = pseudos.match_elements(["Si", "O"], str(upf_folder))
    copied = pseudos.copy_into(chosen, str(upf_folder), str(destination))
    assert sorted(copied) == sorted(chosen.values())
    for name in chosen.values():
        assert (destination / name).exists()


def test_copy_into_creates_the_destination(upf_folder, tmp_path):
    destination = tmp_path / "a" / "b"
    chosen, _ = pseudos.match_elements(["Si"], str(upf_folder))
    pseudos.copy_into(chosen, str(upf_folder), str(destination))
    assert destination.is_dir()


def test_copy_into_skips_same_folder(upf_folder):
    chosen, _ = pseudos.match_elements(["Si"], str(upf_folder))
    assert pseudos.copy_into(chosen, str(upf_folder), str(upf_folder)) == []


def test_copy_into_rejects_a_missing_source(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        pseudos.copy_into({"Si": "Si.UPF"}, str(tmp_path / "nope"), str(tmp_path))


def test_copy_into_nothing_is_a_no_op(tmp_path):
    assert pseudos.copy_into({}, str(tmp_path), str(tmp_path)) == []


def test_resolved_filenames_win_over_the_pattern():
    cell = cm.cell_from_molecule(["Si", "O"], [[0, 0, 0], [1.6, 0, 0]], padding=4.0)
    text = writer.build_input(cell, {"pseudo_files": {"Si": "Si_found_on_disk.UPF"}})
    assert "Si_found_on_disk.UPF" in text
    assert "O.UPF" in text  # O falls back to the pattern


def test_scan_ignores_a_directory_named_like_a_upf(tmp_path):
    """A folder called Si.UPF is not a pseudopotential."""
    (tmp_path / "Si.UPF").mkdir()
    (tmp_path / "O.UPF").write_text("", encoding="utf-8")
    assert sorted(pseudos.scan_folder(str(tmp_path))) == ["O"]


# -- which of several files -------------------------------------------------

_UPF1 = "<PP_HEADER>\n   0   Version Number\n  H   Element\n {} Exchange-Correlation functional\n"
_UPF2 = '<UPF version="2.0.1">\n<PP_INFO>\ntext\n</PP_INFO>\n<PP_HEADER\n  functional="{}"\n/>\n<PP_MESH>\n'


@pytest.mark.parametrize(
    "content, functional",
    [
        (_UPF2.format("PBE"), "PBE"),
        (_UPF2.format(" SLA  PW   PSX  PSC"), "PBEsol"),
        (_UPF2.format("SLA-PW-PBX-PBC"), "PBE"),
        (_UPF1.format(" SLA  PZ   NOGX NOGC   PZ  "), "LDA"),
        (_UPF1.format(" SLA  LYP  B88  BLYP   BLYP"), "BLYP"),
        (_UPF1.format(" SLA  PW   PBE  PBE    PBE "), "PBE"),
        (_UPF1.format(" SLA  PW   GGX  GGC"), "PW91"),
        (_UPF1.format(" SLA  PW   REVX PBC"), "revPBE"),
        (_UPF2.format("something else"), ""),
        ("", ""),
        ("<PP_MESH>\nfunctional='PBE'", ""),
    ],
)
def test_functional_of_a_upf_header(tmp_path, content, functional):
    path = tmp_path / "X.UPF"
    path.write_text(content, encoding="utf-8")
    assert pseudos.functional_of(str(path)) == functional


def test_functional_of_a_file_that_is_gone(tmp_path):
    assert pseudos.functional_of(str(tmp_path / "X.UPF")) == ""


@pytest.fixture
def mixed_folder(tmp_path):
    for name, functional in (
        ("O.blyp-mt.UPF", "BLYP"),
        ("O.pbe-rrkjus.UPF", "PBE"),
        ("O.pbesol-n-kjpaw_psl.UPF", "PBEsol"),
        ("H.pz-vbc.UPF", "PZ"),
        ("H.pbe-rrkjus_psl.UPF", "PBE"),
    ):
        (tmp_path / name).write_text(_UPF2.format(functional), encoding="utf-8")
    return str(tmp_path)


def test_the_file_made_for_the_functional_is_chosen(mixed_folder):
    chosen, _ = pseudos.match_elements(["O", "H"], mixed_folder, functional="PBE")
    assert chosen == {"O": "O.pbe-rrkjus.UPF", "H": "H.pbe-rrkjus_psl.UPF"}
    chosen, _ = pseudos.match_elements(["O", "H"], mixed_folder, functional="PBEsol")
    assert chosen == {"O": "O.pbesol-n-kjpaw_psl.UPF", "H": "H.pbe-rrkjus_psl.UPF"}


def test_the_file_named_by_the_pattern_comes_first(mixed_folder):
    chosen, _ = pseudos.match_elements(["O"], mixed_folder, "{el}.PBESOL-n-kjpaw_psl.UPF", "PBE")
    assert chosen == {"O": "O.pbesol-n-kjpaw_psl.UPF"}


def test_files_for_another_functional_are_named(mixed_folder):
    chosen = {"O": "O.blyp-mt.UPF", "H": "H.pbe-rrkjus_psl.UPF"}
    [message] = pseudos.functional_warnings(chosen, mixed_folder, "PBE")
    assert "O.blyp-mt.UPF (BLYP)" in message and "H.pbe" not in message
    [message] = pseudos.functional_warnings(chosen, mixed_folder)
    assert "different functionals" in message
    chosen["O"] = "O.pbe-rrkjus.UPF"
    for functional in ("", "PBE", "SCAN"):
        assert pseudos.functional_warnings(chosen, mixed_folder, functional) == []
