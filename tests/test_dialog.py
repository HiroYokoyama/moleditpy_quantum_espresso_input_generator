import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qe_input_generator import writer  # noqa: E402
from qe_input_generator.main_dialog import QeInputDialog, _to_float  # noqa: E402

from shared_fixtures import _FakeMol  # noqa: E402


@pytest.fixture
def dialog(qapp):
    mol = _FakeMol(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    dlg = QeInputDialog(persistent_settings=writer.default_settings(), get_molecule=lambda: mol)
    yield dlg
    dlg.deleteLater()


def test_dialog_builds_preview(dialog):
    text = dialog.preview.toPlainText()
    assert "&CONTROL" in text and "ATOMIC_POSITIONS" in text
    assert dialog._cell is not None
    assert dialog.save_button.isEnabled()


def test_dialog_preview_tracks_calculation(dialog):
    dialog.calc_combo.setCurrentText("vc-relax")
    text = dialog.preview.toPlainText()
    assert "'vc-relax'" in text
    assert "&CELL" in text


def test_dialog_preview_tracks_kpoints(dialog):
    dialog.kmode_combo.setCurrentText("Gamma point only")
    assert "K_POINTS gamma" in dialog.preview.toPlainText()


def test_dialog_updates_persistent_settings(dialog):
    dialog.ecutwfc_spin.setValue(75.0)
    assert dialog.persistent_settings["ecutwfc"] == 75.0


def test_dialog_marks_the_project_modified(qapp):
    seen = []
    mol = _FakeMol(["H"], [[0.0, 0.0, 0.0]])
    dlg = QeInputDialog(
        persistent_settings={}, get_molecule=lambda: mol, mark_modified=lambda: seen.append(1)
    )
    dlg.ecutwfc_spin.setValue(44.0)
    assert seen
    dlg.deleteLater()


def test_dialog_settings_roundtrip(dialog):
    settings = dialog.read_settings()
    settings.update(
        {"calculation": "relax", "ecutwfc": 45.0, "kmesh": [2, 3, 4], "occupations": "fixed"}
    )
    dialog.apply_settings(settings)
    out = dialog.read_settings()
    assert out["calculation"] == "relax"
    assert out["ecutwfc"] == 45.0
    assert out["kmesh"] == [2, 3, 4]
    assert out["occupations"] == "fixed"


def test_dialog_ecutrho_field_follows_the_auto_toggle(dialog):
    dialog.ecutrho_auto_check.setChecked(True)
    assert not dialog.ecutrho_spin.isEnabled()
    dialog.ecutrho_auto_check.setChecked(False)
    assert dialog.ecutrho_spin.isEnabled()


def test_dialog_smearing_fields_follow_occupations(dialog):
    dialog.occupations_combo.setCurrentText("fixed")
    assert not dialog.smearing_combo.isEnabled()
    assert not dialog.degauss_spin.isEnabled()
    dialog.occupations_combo.setCurrentText("smearing")
    assert dialog.smearing_combo.isEnabled()


def test_dialog_magnetization_follows_nspin(dialog):
    dialog.nspin_check.setChecked(True)
    assert dialog.magnetization_spin.isEnabled()
    assert "starting_magnetization(1)" in dialog.preview.toPlainText()


def test_dialog_custom_pseudo_pattern(dialog):
    dialog.pseudo_pattern_combo.setCurrentText("{el}.oncv.upf")
    assert "o.oncv.upf" in dialog.preview.toPlainText()


def test_dialog_reports_a_missing_molecule(qapp):
    dlg = QeInputDialog(persistent_settings={}, get_molecule=lambda: None)
    assert "No molecule" in dlg.preview.toPlainText()
    assert not dlg.save_button.isEnabled()
    dlg.deleteLater()


@pytest.mark.parametrize(
    "text,expected",
    [("1.0d-8", 1e-8), ("1e-6", 1e-6), ("0.5", 0.5), ("junk", "junk"), ("1e-12 Ry", "1e-12 Ry")],
)
def test_to_float_accepts_fortran_exponents_and_keeps_what_it_cannot_read(text, expected):
    assert _to_float(text) == expected


def test_dialog_save_writes_the_input(dialog, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    target = tmp_path / "si.scf.in"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    dialog.save_input()
    text = target.read_text(encoding="utf-8")
    assert text.startswith("&CONTROL")
    assert "\r" not in text


def test_dialog_save_is_cancellable(dialog, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    dialog.save_input()
    assert not list(tmp_path.iterdir())


def test_dialog_save_without_structure_warns(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: seen.append(a))
    dlg = QeInputDialog(persistent_settings={}, get_molecule=lambda: None)
    dlg.save_input()
    assert seen
    dlg.deleteLater()


def test_dialog_copy_preview(dialog, qapp):
    dialog.copy_preview()
    assert "&CONTROL" in qapp.clipboard().text()


def test_dialog_writes_assume_isolated(dialog):
    dialog.isolated_combo.setCurrentText("martyna-tuckerman")
    assert "assume_isolated = 'martyna-tuckerman'" in dialog.preview.toPlainText()
    assert dialog.persistent_settings["assume_isolated"] == "martyna-tuckerman"


def test_dialog_blocks_makov_payne_until_the_box_is_cubic(dialog):
    dialog.isolated_combo.setCurrentText("makov-payne")
    assert "Force a cubic box" in dialog.preview.toPlainText()
    assert not dialog.save_button.isEnabled()
    dialog.structure_panel.cubic_check.setChecked(True)
    assert "celldm(1)" in dialog.preview.toPlainText()
    assert dialog.save_button.isEnabled()


def test_dialog_omits_assume_isolated_by_default(dialog):
    assert "assume_isolated" not in dialog.preview.toPlainText()


def test_the_dialog_accepts_a_dropped_cif(dialog, tmp_path):
    """The drop works anywhere on the window as well as on the panel itself."""
    from shared_fixtures import _FakeDropEvent, _FakeMime

    path = tmp_path / "dropped.cif"
    path.write_text("data_x\n", encoding="utf-8")
    assert dialog.acceptDrops()
    event = _FakeDropEvent(_FakeMime([str(path)]))
    dialog.dropEvent(event)
    assert event.accepted
    assert dialog.structure_panel.cif_edit.text() == str(path)
    assert dialog.structure_panel.source_combo.currentText() == "CIF file"


# -- drag and drop refusal --------------------------------------------------


def test_a_drag_without_a_cif_is_refused_by_the_dialog(dialog):
    from shared_fixtures import _FakeDropEvent, _FakeMime

    event = _FakeDropEvent(_FakeMime(["/tmp/notes.txt"]))
    dialog.dragEnterEvent(event)
    assert event.ignored and not event.accepted
    dialog.dropEvent(event)
    assert not event.accepted


def test_a_drag_move_follows_the_same_rule(dialog):
    from shared_fixtures import _FakeDropEvent, _FakeMime

    event = _FakeDropEvent(_FakeMime(["/tmp/x.cif"]))
    dialog.dragMoveEvent(event)
    assert event.accepted


# -- automatic charge -------------------------------------------------------


class _ChargedAtom:
    def __init__(self, charge=0, radicals=0):
        self._charge, self._radicals = charge, radicals

    def GetSymbol(self):
        return "O"

    def HasProp(self, name):
        return False

    def GetProp(self, name):
        return ""

    def GetFormalCharge(self):
        return self._charge

    def GetNumRadicalElectrons(self):
        return self._radicals


class _ChargedMol:
    def __init__(self, atoms, coords):
        self._atoms, self._coords = atoms, coords

    def GetNumAtoms(self):
        return len(self._atoms)

    def GetAtomWithIdx(self, index):
        return self._atoms[index]

    def GetConformer(self):
        from shared_fixtures import _FakeConformer

        return _FakeConformer(self._coords)


def test_auto_charge_reads_the_molecule(qapp):
    """A charged molecule should not need tot_charge typed in twice."""
    mol = _ChargedMol([_ChargedAtom(charge=-1)], [[0.0, 0.0, 0.0]])
    dlg = QeInputDialog(persistent_settings=writer.default_settings(), get_molecule=lambda: mol)
    dlg.auto_charge_check.setChecked(True)
    assert dlg.charge_spin.value() == pytest.approx(-1.0)
    dlg.deleteLater()


def test_auto_charge_turns_on_spin_for_an_open_shell(qapp):
    mol = _ChargedMol([_ChargedAtom(radicals=1)], [[0.0, 0.0, 0.0]])
    dlg = QeInputDialog(persistent_settings=writer.default_settings(), get_molecule=lambda: mol)
    dlg.auto_charge_check.setChecked(True)
    assert dlg.nspin_check.isChecked()
    dlg.deleteLater()


def test_auto_charge_ignores_a_molecule_it_cannot_read(dialog):
    dialog._get_molecule = lambda: None
    dialog.auto_charge_check.setChecked(True)  # must not raise


# -- pseudopotential folder -------------------------------------------------


def test_scanning_without_a_structure_says_so(qapp):
    dlg = QeInputDialog(persistent_settings=writer.default_settings(), get_molecule=lambda: None)
    dlg.scan_pseudo_folder()
    assert "structure" in dlg.pseudo_status_label.text().lower()
    dlg.deleteLater()


def test_scanning_an_empty_path_asks_for_a_folder(dialog):
    dialog.pseudo_search_edit.setText("")
    dialog.scan_pseudo_folder()
    assert "folder" in dialog.pseudo_status_label.text().lower()


def test_scanning_a_folder_matches_the_upf_files(dialog, tmp_path):
    (tmp_path / "O.UPF").write_text("", encoding="utf-8")
    dialog.pseudo_search_edit.setText(str(tmp_path))
    dialog.scan_pseudo_folder()
    assert dialog._pseudo_files.get("O") == "O.UPF"
    assert "O -> O.UPF" in dialog.pseudo_status_label.text()
    assert "O.UPF" in dialog.preview.toPlainText()


def test_scanning_a_folder_with_nothing_useful(dialog, tmp_path):
    (tmp_path / "readme.txt").write_text("", encoding="utf-8")
    dialog.pseudo_search_edit.setText(str(tmp_path))
    dialog.scan_pseudo_folder()
    assert "No UPF file matched" in dialog.pseudo_status_label.text()


def test_copying_pseudos_puts_them_in_the_pseudo_dir(dialog, tmp_path, monkeypatch):
    source = tmp_path / "src"
    source.mkdir()
    (source / "O.UPF").write_text("data", encoding="utf-8")
    destination = tmp_path / "pseudo"
    dialog.pseudo_search_edit.setText(str(source))
    dialog.pseudo_dir_edit.setText(str(destination))
    dialog.scan_pseudo_folder()

    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    dialog.copy_pseudos()
    assert (destination / "O.UPF").is_file()


def test_copying_without_a_scan_says_to_scan_first(dialog, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    seen = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: seen.append(a))
    dialog._pseudo_files = {}
    dialog.copy_pseudos()
    assert seen


def test_copying_from_a_missing_folder_reports_the_error(dialog, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    seen = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: seen.append(a))
    dialog._pseudo_files = {"O": "O.UPF"}
    dialog.pseudo_search_edit.setText(str(tmp_path / "nowhere"))
    dialog.copy_pseudos()
    assert seen


def test_saving_to_an_unwritable_path_reports_the_error(dialog, tmp_path, monkeypatch):
    """A failed write must say so, not look like it worked."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    target = tmp_path / "missing" / "pw.in"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    seen = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: seen.append(a))
    dialog.save_input()
    assert seen


def test_saving_writes_the_input(dialog, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    target = tmp_path / "pw.in"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    dialog.save_input()
    assert "&CONTROL" in target.read_text(encoding="utf-8")


def test_cancelling_the_save_writes_nothing(dialog, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    dialog.save_input()  # must not raise


def test_saving_without_a_structure_warns(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: seen.append(a))
    dlg = QeInputDialog(persistent_settings=writer.default_settings(), get_molecule=lambda: None)
    dlg.save_input()
    assert seen
    dlg.deleteLater()


def test_copying_the_preview_reaches_the_clipboard(dialog, qapp):
    dialog.copy_preview()
    from PySide6.QtWidgets import QApplication

    assert "&CONTROL" in QApplication.clipboard().text()


def test_the_box_is_drawn_as_soon_as_the_dialog_opens(qapp):
    """Opening the generator should show the cell, not an empty viewer."""
    pytest.importorskip("rdkit")
    from shared_fixtures import _RecordingContext

    mol = _FakeMol(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    context = _RecordingContext()
    dlg = QeInputDialog(
        persistent_settings=writer.default_settings(),
        get_molecule=lambda: mol,
        context=context,
    )
    assert context.current_molecule is not None
    assert len(context.plotter.lines) == 12
    dlg.deleteLater()


from PySide6.QtCore import Qt  # noqa: E402


COPY_OR_MOVE = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction


def _shift_event(kind, path, actions=COPY_OR_MOVE):
    """A real Qt event with Shift held, the way Explorer asks for a move."""
    from PySide6.QtCore import QMimeData, QPoint, QPointF, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    left, shift = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
    if kind == "drop":
        event = QDropEvent(QPointF(1, 1), actions, mime, left, shift)
    elif kind == "move":
        event = QDragMoveEvent(QPoint(1, 1), actions, mime, left, shift)
    else:
        event = QDragEnterEvent(QPoint(1, 1), actions, mime, left, shift)
    # The event does not own its mime data, which has to outlive it.
    event.keepalive = mime
    return event


def test_a_shift_drop_on_the_dialog_is_a_copy(dialog, tmp_path):
    path = tmp_path / "x.cif"
    enter = _shift_event("enter", path)
    assert enter.proposedAction() == Qt.DropAction.MoveAction
    dialog.dragEnterEvent(enter)
    assert enter.dropAction() == Qt.DropAction.CopyAction
    event = _shift_event("drop", path)
    dialog.dropEvent(event)
    assert event.isAccepted()
    assert event.dropAction() == Qt.DropAction.CopyAction
    assert dialog.structure_panel.cif_edit.text() == path.as_posix()


def test_a_source_that_can_only_move_is_refused_by_the_dialog(dialog, tmp_path):
    before = dialog.structure_panel.cif_edit.text()
    event = _shift_event("drop", tmp_path / "x.cif", actions=Qt.DropAction.MoveAction)
    dialog.dropEvent(event)
    assert not event.isAccepted()
    assert dialog.structure_panel.cif_edit.text() == before


# -- the molecule and the crystal in the host -------------------------------


class _Host:
    """A context whose molecule the previews replace, as in MoleditPy."""

    def __init__(self, molecule):
        from shared_fixtures import _RecordingPlotter

        self.current_molecule = molecule
        self.plotter = _RecordingPlotter()


def _rdkit_molecule(smiles="O"):
    chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    molecule = chem.AddHs(chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=7) == 0
    return molecule


@pytest.fixture
def open_dialog(qapp):
    opened = []

    def _open(host, **settings):
        dlg = QeInputDialog(
            persistent_settings={
                **writer.default_settings(), "position_units": "angstrom", **settings
            },
            get_molecule=lambda: host.current_molecule,
            context=host,
        )
        dlg.show()
        opened.append(dlg)
        return dlg

    yield _open
    for dlg in opened:
        dlg.close()
        dlg.deleteLater()


def _positions(text):
    rows = text.split("ATOMIC_POSITIONS")[1].splitlines()[1:]
    result = []
    for row in rows:
        fields = row.split()
        if len(fields) < 4:
            break
        result.append([float(value) for value in fields[1:4]])
    return result


def _distance(text, first=0, second=1):
    rows = _positions(text)
    return sum((a - b) ** 2 for a, b in zip(rows[first], rows[second])) ** 0.5


def _stretch(host, atom=1, by=0.5):
    """Lengthen the bond between atom 0 and another in place, as an optimizer does."""
    from rdkit.Geometry import Point3D

    conformer = host.current_molecule.GetConformer()
    start, end = conformer.GetAtomPosition(0), conformer.GetAtomPosition(atom)
    length = start.Distance(end)
    factor = (length + by) / length
    conformer.SetAtomPosition(atom, Point3D(*(
        getattr(start, axis) + factor * (getattr(end, axis) - getattr(start, axis))
        for axis in "xyz"
    )))
    return length + by


def test_a_molecule_edited_in_the_host_is_followed_on_return(open_dialog, qapp):
    from PySide6.QtCore import QEvent

    host = _Host(_rdkit_molecule())
    dlg = open_dialog(host)
    length = _stretch(host)
    assert _distance(dlg.preview.toPlainText()) != pytest.approx(length, abs=1e-3)
    qapp.sendEvent(dlg, QEvent(QEvent.Type.WindowActivate))
    assert _distance(dlg.preview.toPlainText()) == pytest.approx(length, abs=1e-3)


def test_saving_writes_the_molecule_as_it_is_now(open_dialog, tmp_path, monkeypatch):
    host = _Host(_rdkit_molecule())
    dlg = open_dialog(host)
    length = _stretch(host)
    target = tmp_path / "water.in"
    monkeypatch.setattr(
        "qe_input_generator.main_dialog.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(target), ""),
    )
    assert dlg._write_input(announce=False) == str(target)
    assert _distance(target.read_text(encoding="utf-8")) == pytest.approx(length, abs=1e-3)


def test_copying_takes_the_molecule_as_it_is_now(open_dialog, qapp):
    from PySide6.QtWidgets import QApplication

    host = _Host(_rdkit_molecule())
    dlg = open_dialog(host)
    length = _stretch(host)
    dlg.copy_preview()
    assert _distance(QApplication.clipboard().text()) == pytest.approx(length, abs=1e-3)


def test_coming_back_without_a_change_is_not_an_edit(open_dialog, qapp):
    from PySide6.QtCore import QEvent

    dlg = open_dialog(_Host(_rdkit_molecule()))
    marks = []
    dlg.mark_modified = lambda: marks.append(1)
    qapp.sendEvent(dlg, QEvent(QEvent.Type.WindowActivate))
    assert marks == []


def test_auto_charge_counts_every_copy_of_a_supercell_shown_in_3d(open_dialog):
    """The host then holds the supercell without the charges the user drew."""
    host = _Host(_rdkit_molecule("[NH4+]"))
    dlg = open_dialog(host, auto_charge=True)
    assert dlg.charge_spin.value() == pytest.approx(1.0)
    dlg.structure_panel.repeat_spins[0].setValue(2)
    dlg.update_preview()
    dlg.structure_panel.preview_in_3d()
    dlg.update_preview()
    assert len(dlg._cell.atoms) == 10
    assert dlg.charge_spin.value() == pytest.approx(2.0)


def test_auto_charge_reads_the_molecule_in_a_typed_in_cell(open_dialog):
    from qe_input_generator.structure_panel import SOURCE_MANUAL

    dlg = open_dialog(_Host(_rdkit_molecule("[NH4+]")), auto_charge=True)
    dlg.structure_panel.source_combo.setCurrentText(SOURCE_MANUAL)
    assert dlg.charge_spin.value() == pytest.approx(1.0)


def test_a_crystal_is_written_neutral(open_dialog, tmp_path):
    from shared_fixtures import CUBIC_CIF

    path = tmp_path / "fe.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    dlg = open_dialog(_Host(_rdkit_molecule("[NH4+]")), auto_charge=True)
    dlg.structure_panel.load_cif_path(str(path))
    assert dlg.charge_spin.value() == 0.0


def test_a_crystal_shown_in_3d_is_taken_up_with_its_cell(open_dialog, tmp_path):
    pytest.importorskip("rdkit")
    from shared_fixtures import CUBIC_CIF

    path = tmp_path / "fe.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    host = _Host(None)
    first = open_dialog(host)
    first.structure_panel.load_cif_path(str(path))
    first.close()
    second = open_dialog(host)
    assert second._cell.source == "molecule_cell"
    assert second._cell.lengths == pytest.approx((4.0, 4.0, 4.0))
    assert len(second._cell.atoms) == 2


def test_an_incomplete_cif_is_reported_also_as_a_supercell(open_dialog, tmp_path):
    pytest.importorskip("rdkit")
    from shared_fixtures import CUBIC_CIF

    path = tmp_path / "fe.cif"
    path.write_text(
        CUBIC_CIF.replace("loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z'\n'x+1/2, y+1/2, z+1/2'\n", "")
        .replace("'I m -3 m'", "'not a group'"),
        encoding="utf-8",
    )
    host = _Host(None)
    dlg = open_dialog(host)
    dlg.structure_panel.load_cif_path(str(path))
    dlg.structure_panel.repeat_spins[0].setValue(2)
    dlg.update_preview()
    assert len(dlg._cell.atoms) == 2
    assert not dlg.warning_label.isHidden()
    assert "only the asymmetric unit" in dlg.warning_label.text()
    # Also by the next generator, which reads the crystal from the 3D view.
    dlg.close()
    second = open_dialog(host)
    assert second._cell.source == "molecule_cell"
    assert "only the asymmetric unit" in second.warning_label.text()


def test_an_unreadable_symmetry_row_is_refused_with_the_row(open_dialog, tmp_path):
    from shared_fixtures import CUBIC_CIF

    path = tmp_path / "fe.cif"
    path.write_text(CUBIC_CIF.replace("z+1/2'", "q+1/2'"), encoding="utf-8")
    dlg = open_dialog(_Host(None))
    dlg.structure_panel.load_cif_path(str(path))
    assert "q+1/2" in dlg.preview.toPlainText()
    assert not dlg.save_button.isEnabled()


def test_the_molecule_of_a_closed_document_is_dropped(open_dialog, qapp):
    host = _Host(_rdkit_molecule())
    dlg = open_dialog(host)
    host.current_molecule = None
    dlg.forget_molecule()
    qapp.processEvents()
    assert dlg._cell is None
    assert not dlg.save_button.isEnabled()
    host.current_molecule = _rdkit_molecule("N")
    dlg.update_preview()
    assert len(dlg._cell.atoms) == 4


# -- charge, spin and thresholds --------------------------------------------


def test_new_inputs_take_charge_and_spin_from_the_drawing(open_dialog):
    dlg = open_dialog(_Host(_rdkit_molecule("[NH4+]")))
    assert "tot_charge" in dlg.preview.toPlainText() and dlg.charge_spin.value() == 1.0
    assert not dlg.nspin_check.isChecked()
    dlg = open_dialog(_Host(_rdkit_molecule("[CH3]")))
    assert dlg.nspin_check.isChecked() and dlg.charge_spin.value() == 0.0


def test_a_charge_or_spin_set_by_hand_is_kept(open_dialog):
    dlg = open_dialog(_Host(_rdkit_molecule("[NH4+]")))
    dlg.charge_spin.setValue(0.0)
    dlg.update_preview()
    assert dlg.charge_spin.value() == 0.0 and not dlg.auto_charge_check.isChecked()
    dlg = open_dialog(_Host(_rdkit_molecule("[CH3]")))
    dlg.nspin_check.setChecked(False)
    dlg.update_preview()
    assert not dlg.nspin_check.isChecked()


def test_a_drawn_charge_or_radical_that_is_not_written_is_flagged(open_dialog):
    dlg = open_dialog(_Host(_rdkit_molecule("[NH4+]")), auto_charge=False)
    assert "has the charge +1, but tot_charge = 0" in dlg.warning_label.text()
    dlg.charge_spin.setValue(1.0)
    assert "has the charge" not in dlg.warning_label.text()
    dlg = open_dialog(_Host(_rdkit_molecule("[CH3]")), auto_charge=False)
    assert "1 unpaired electron," in dlg.warning_label.text()
    dlg.auto_charge_check.setChecked(True)
    assert "unpaired" not in dlg.warning_label.text()
    dlg = open_dialog(_Host(_rdkit_molecule("O")))
    assert "drawn structure" not in dlg.warning_label.text()


def test_keywords_typed_for_the_drawn_ion_are_accepted(open_dialog):
    typed = {"SYSTEM": "tot_charge = 1\nnspin = 2\nstarting_magnetization(1) = 0.5"}
    for smiles in ("[NH4+]", "[CH3]"):
        dlg = open_dialog(_Host(_rdkit_molecule(smiles)), extra_namelists=typed)
        assert "drawn structure" not in dlg.warning_label.text()


def test_spin_polarisation_goes_with_the_radical(open_dialog):
    host = _Host(_rdkit_molecule("[CH3]"))
    dlg = open_dialog(host, auto_charge=True)
    assert dlg.nspin_check.isChecked()
    # Also in a project that is saved and opened again.
    again = open_dialog(host, **dlg.read_settings())
    for shown in (dlg, again):
        host.current_molecule = _rdkit_molecule("O")
        shown.forget_molecule()
        shown.update_preview()
        assert not shown.nspin_check.isChecked()
        assert "nspin" not in shown.preview.toPlainText()


def test_spin_polarisation_ticked_by_the_user_stays(open_dialog):
    host = _Host(_rdkit_molecule("O"))
    dlg = open_dialog(host, auto_charge=True)
    dlg.nspin_check.setChecked(True)
    dlg.update_preview()
    assert dlg.nspin_check.isChecked()


def test_the_charge_box_holds_a_large_supercell(dialog):
    dialog.charge_spin.setValue(24.0)
    assert "tot_charge" in dialog.preview.toPlainText()
    assert dialog.charge_spin.value() == 24.0


@pytest.mark.parametrize("text", ["1,0e-12", "1e-12 Ry", ""])
def test_an_unreadable_threshold_blocks_the_input(dialog, text):
    dialog.conv_thr_edit.setText(text)
    assert f"conv_thr = '{text}' is not a number" in dialog.preview.toPlainText()
    assert not dialog.save_button.isEnabled()
    dialog.wf_bands_check.setChecked(True)
    dialog.wf_phonon_gamma_check.setChecked(True)
    assert not dialog.save_button.isEnabled()
    dialog.conv_thr_edit.setText("1.0d-12")
    assert "1.0000d-12" in dialog.preview.toPlainText()
    assert dialog.save_button.isEnabled()


def test_the_optimisation_of_a_workflow_is_checked_too(dialog):
    dialog.ecutwfc_spin.setValue(40.0)
    dialog.extra_edits["CELL"].setPlainText("press_conv_thr = 0.1")
    dialog.wf_bands_check.setChecked(True)
    assert "Pulay" not in dialog.warning_label.text()
    dialog.wf_optimize_combo.setCurrentText("vc-relax")
    text = dialog.warning_label.text()
    assert "Pulay" in text and "shrinks the vacuum" in text
    assert "has no &CELL namelist" not in text


# -- choosing the UPF files -------------------------------------------------


@pytest.fixture
def upf_dialog(dialog, tmp_path):
    folder = tmp_path / "upf"
    folder.mkdir()
    for name, functional in (
        ("O.blyp-mt.UPF", "BLYP"),
        ("O.pbe-rrkjus.UPF", "PBE"),
        ("O.pbe-n-kjpaw_psl.1.0.0.UPF", "PBE"),
        ("H.pbe-rrkjus.UPF", "PBE"),
    ):
        (folder / name).write_text(f'<PP_HEADER functional="{functional}"/>', encoding="utf-8")
    dialog.functional_combo.setCurrentText("PBE")
    dialog.pseudo_search_edit.setText(str(folder))
    dialog.scan_pseudo_folder()
    return dialog


def test_a_scan_takes_the_functional_and_offers_the_other_files(upf_dialog):
    assert "O.pbe-rrkjus.UPF" in upf_dialog.preview.toPlainText()
    assert list(upf_dialog.pseudo_choice_combos) == ["O"]
    assert "another functional" not in upf_dialog.warning_label.text()
    upf_dialog.pseudo_choice_combos["O"].setCurrentText("O.blyp-mt.UPF")
    assert "O.blyp-mt.UPF" in upf_dialog.preview.toPlainText()
    assert "O.blyp-mt.UPF" in upf_dialog.pseudo_status_label.text()
    assert "O.blyp-mt.UPF (BLYP)" in upf_dialog.warning_label.text()


def test_a_new_pattern_takes_the_files_it_names(upf_dialog):
    upf_dialog.pseudo_pattern_combo.setCurrentText("{El}.pbe-n-kjpaw_psl.1.0.0.UPF")
    text = upf_dialog.preview.toPlainText()
    assert "O.pbe-n-kjpaw_psl.1.0.0.UPF" in text and "H.pbe-rrkjus.UPF" in text
    assert upf_dialog.pseudo_choice_combos["O"].currentText() == "O.pbe-n-kjpaw_psl.1.0.0.UPF"


def test_pseudos_are_copied_to_where_the_input_looks_for_them(upf_dialog, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    job, other = tmp_path / "job", tmp_path / "other"
    job.mkdir()
    other.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    upf_dialog.copy_pseudos()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(other))
    upf_dialog.copy_pseudos()  # no input saved yet: asks
    assert (other / "pseudo" / "H.pbe-rrkjus.UPF").is_file()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(job / "pw.in"), ""))
    upf_dialog.save_input()
    upf_dialog.copy_pseudos()
    assert (job / "pseudo" / "H.pbe-rrkjus.UPF").is_file()


# -- writing a workflow -----------------------------------------------------


@pytest.fixture
def workflow_job(dialog, tmp_path, monkeypatch):
    """Saves the workflow, answering every question with ``job.answer``."""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QFileDialog, QMessageBox

    job = SimpleNamespace(answer=QMessageBox.StandardButton.No, questions=[], folder=tmp_path)

    def question(_parent, _title, text, *_args):
        job.questions.append(text)
        return job.answer

    monkeypatch.setattr(QMessageBox, "question", question)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "run_pwscf.sh"), "")
    )
    dialog.wf_bands_check.setChecked(True)
    job.save = lambda: dialog._write_input(announce=False)
    return job


def test_saving_a_workflow_asks_before_it_replaces_an_edited_input(workflow_job):
    from PySide6.QtWidgets import QMessageBox

    assert workflow_job.save() and workflow_job.save()
    assert workflow_job.questions == []
    edited = workflow_job.folder / "pwscf.bands.in"
    edited.write_text("my path", encoding="utf-8")
    assert workflow_job.save() is None
    assert edited.read_text(encoding="utf-8") == "my path"
    [question] = workflow_job.questions
    assert "pwscf.bands.in" in question and "pwscf.scf.in" not in question
    workflow_job.answer = QMessageBox.StandardButton.Yes
    assert workflow_job.save()
    assert "&CONTROL" in edited.read_text(encoding="utf-8")


def test_sending_upf_files_without_a_scan_asks_first(dialog, workflow_job):
    dialog.wf_send_upf_check.setChecked(True)
    assert "no UPF file is chosen for" in dialog.warning_label.text()
    assert workflow_job.save() is None
    assert not list(workflow_job.folder.iterdir())
    assert "No UPF file is chosen for" in workflow_job.questions[0]


def test_the_dielectric_function_step(dialog):
    assert not dialog.wf_eps_wmax_spin.isEnabled()
    dialog.wf_epsilon_check.setChecked(True)
    assert dialog.wf_eps_wmax_spin.isEnabled() and dialog.wf_factor_spin.isEnabled()
    dialog.wf_eps_wmax_spin.setValue(12.0)
    dialog.wf_eps_smear_spin.setValue(0.2)
    text = " ".join(dialog.preview.toPlainText().split())
    assert "wmax = 12 " in text and "intersmear = 0.2 " in text
    assert "epsilon.x" in dialog.wf_steps_label.text()
    settings = dialog.read_settings()
    assert settings["wf_epsilon"] is True and settings["wf_eps_wmax"] == 12.0
    dialog.apply_settings({**settings, "wf_epsilon": False, "wf_eps_smear": 0.3})
    assert not dialog.wf_epsilon_check.isChecked() and dialog.wf_eps_smear_spin.value() == 0.3


def test_plot_steps_templates_and_the_reaction_path_box(dialog, tmp_path):
    dialog.wf_pp_density_check.setChecked(True)
    assert "pp_rho.in" in dialog.preview.toPlainText()

    dialog.wf_template_combo.setCurrentIndex(0)
    dialog.insert_template()
    dialog.wf_template_combo.setCurrentIndex(1)
    dialog.insert_template()
    text = dialog.wf_extra_edit.toPlainText()
    assert text.count("@ pp.x") == 2 and "{prefix}" in text
    assert "elf.in" in dialog.preview.toPlainText() and "elf" in dialog.wf_steps_label.text()

    dialog.wf_neb_box.setChecked(True)
    assert not dialog.wf_pp_density_check.isEnabled() and not dialog.wf_extra_edit.isEnabled()
    assert "needs its end" in dialog.preview.toPlainText()
    assert not dialog.save_button.isEnabled()

    settings = dialog.read_settings()
    dialog.apply_settings({**settings, "wf_neb": False, "wf_extra": "", "wf_neb_images": 9})
    assert dialog.wf_neb_images_spin.value() == 9 and dialog.wf_pp_density_check.isEnabled()
    assert dialog.read_settings()["wf_pp_density"] is True


def test_the_reaction_path_starts_from_a_file(dialog, tmp_path):
    def xyz(name, z):
        path = tmp_path / name
        path.write_text(f"2\n\nN 0 0 0\nC 0 0 {z}\n", encoding="utf-8")
        return str(path)

    dialog.charge_spin.setValue(0.0)
    dialog.auto_charge_check.setChecked(True)
    dialog.wf_neb_start_edit.setText(xyz("a.xyz", 1.1))
    assert dialog._cell.elements == ("O", "H", "H")  # not without the reaction path
    dialog.wf_neb_end_edit.setText(xyz("b.xyz", 1.6))
    dialog.wf_neb_box.setChecked(True)
    assert dialog._cell.elements == ("N", "C")
    text = dialog.preview.toPlainText()
    assert "nat" in text and "FIRST_IMAGE" in text and "N.UPF" in text and "O.UPF" not in text
    assert "starts from the file" in dialog.structure_panel.summary_label.text()
    assert dialog.save_button.isEnabled() and dialog.charge_spin.value() == 0.0

    settings = dialog.read_settings()
    assert settings["wf_neb_start"].endswith("a.xyz")
    dialog.wf_neb_start_edit.setText(str(tmp_path / "gone.xyz"))
    assert "cannot be read" in dialog.wf_steps_label.text() and not dialog.save_button.isEnabled()
    dialog.wf_neb_start_edit.setText("")
    assert dialog._cell.elements == ("O", "H", "H")
    dialog.apply_settings(settings)
    assert dialog._cell.elements == ("N", "C")
    dialog.wf_neb_box.setChecked(False)
    assert dialog._cell.elements == ("O", "H", "H")
    assert "starts from the file" not in dialog.structure_panel.summary_label.text()


def test_a_dialog_opened_without_a_structure_says_how_to_go_on(qapp, tmp_path):
    dlg = QeInputDialog(persistent_settings=writer.default_settings(), get_molecule=lambda: None)
    assert "choose a CIF file" in dlg.preview.toPlainText()
    assert "choose a CIF file" in dlg.wf_steps_label.text()
    for name, z in (("a.xyz", 1.1), ("b.xyz", 1.6)):
        (tmp_path / name).write_text(f"2\n\nN 0 0 0\nC 0 0 {z}\n", encoding="utf-8")
    dlg.wf_neb_box.setChecked(True)
    assert not dlg.wf_pp_density_check.isEnabled()
    dlg.wf_neb_start_edit.setText(str(tmp_path / "a.xyz"))
    dlg.wf_neb_end_edit.setText(str(tmp_path / "b.xyz"))
    assert "FIRST_IMAGE" in dlg.preview.toPlainText() and dlg.save_button.isEnabled()
    dlg.wf_neb_box.setChecked(False)
    assert not dlg.save_button.isEnabled() and dlg.wf_pp_density_check.isEnabled()
    dlg.deleteLater()
