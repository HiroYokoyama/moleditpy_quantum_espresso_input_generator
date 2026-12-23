"""Submit to Cluster: the handoff to the Job Manager plugin."""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget  # noqa: E402

from qe_input_generator import cluster_link, writer  # noqa: E402
from qe_input_generator.main_dialog import QeInputDialog  # noqa: E402

from shared_fixtures import _FakeMol  # noqa: E402


class _MainWindow(QWidget):
    pass


def _job_manager(result=True):
    calls = []

    def submit_file(paths, name=""):
        calls.append((paths, name))
        if isinstance(result, Exception):
            raise result
        return result

    return SimpleNamespace(submit_file=submit_file), calls


def _plain_window(module=None):
    """A main window stand-in for the link alone (no Qt needed)."""
    records = [] if module is None else [{"name": "Job Manager", "module": module}]
    return SimpleNamespace(plugin_manager=SimpleNamespace(plugins=records))


def _main_window(module=None):
    """A real parent widget for the dialog; needs the qapp fixture."""
    mw = _MainWindow()
    records = [] if module is None else [{"name": "Job Manager", "module": module}]
    mw.plugin_manager = SimpleNamespace(plugins=records)
    return mw


@pytest.fixture
def boxes(monkeypatch):
    seen = {"information": [], "warning": []}
    for kind in seen:
        monkeypatch.setattr(QMessageBox, kind, lambda *a, _k=kind, **k: seen[_k].append(a))
    return seen


# A dropped parent would delete its dialog; held by the dialog itself, it would
# be deleted while the dialog is being deleted, which crashes PySide6.
_PARENTS = []


def _dialog(mw):
    mol = _FakeMol(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    dlg = QeInputDialog(
        parent=mw, persistent_settings=writer.default_settings(), get_molecule=lambda: mol
    )
    _PARENTS.append(mw)
    return dlg


def _save_to(monkeypatch, path):
    asked = []

    def ask(*a, **k):
        asked.append(path)
        return (str(path), "") if path else ("", "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", ask)
    return asked


class TestClusterLink:
    def test_found_by_name_and_submit_file(self):
        module, _ = _job_manager()
        assert cluster_link.find_job_manager(_plain_window(module)) is module

    @pytest.mark.parametrize(
        "mw",
        [None, SimpleNamespace(), SimpleNamespace(plugin_manager=SimpleNamespace(plugins=["x"]))],
    )
    def test_absent(self, mw):
        assert not cluster_link.is_available(mw)

    def test_an_old_job_manager_without_submit_file_is_absent(self):
        mw = SimpleNamespace(
            plugin_manager=SimpleNamespace(plugins=[{"name": "Job Manager", "module": object()}])
        )
        assert cluster_link.find_job_manager(mw) is None

    def test_a_list_is_passed_on_and_a_single_path_as_a_string(self, tmp_path):
        module, calls = _job_manager()
        mw = _plain_window(module)
        a, b = tmp_path / "a", tmp_path / "b"
        a.write_text("a")
        b.write_text("b")
        assert cluster_link.submit_to_cluster(mw, [str(a), str(b)], name="n")
        assert cluster_link.submit_to_cluster(mw, str(a))
        assert calls == [([str(a), str(b)], "n"), (str(a), "")]

    def test_a_missing_file_is_not_submitted(self, tmp_path):
        module, calls = _job_manager()
        assert not cluster_link.submit_to_cluster(_plain_window(module), str(tmp_path / "gone"))
        assert calls == []

    def test_an_exception_counts_as_declined(self, tmp_path):
        module, _ = _job_manager(RuntimeError("boom"))
        f = tmp_path / "a"
        f.write_text("a")
        assert not cluster_link.submit_to_cluster(_plain_window(module), str(f))


class TestSubmitButton:
    def test_hidden_without_job_manager(self, qapp):
        mw = _main_window()
        dlg = _dialog(mw)
        assert not dlg.submit_button.isVisibleTo(dlg)
        dlg.deleteLater()

    def test_first_submit_saves_quietly_hands_over_and_closes(
        self, qapp, tmp_path, monkeypatch, boxes
    ):
        module, calls = _job_manager()
        mw = _main_window(module)
        dlg = _dialog(mw)
        dlg.show()
        assert dlg.submit_button.isVisibleTo(dlg)
        target = tmp_path / "water.in"
        _save_to(monkeypatch, target)
        dlg.submit_button.click()
        assert calls == [(str(target), "water")]
        assert target.read_text(encoding="utf-8") == dlg.preview.toPlainText()
        assert boxes["information"] == [] and boxes["warning"] == []
        assert not dlg.isVisible()
        dlg.deleteLater()

    def test_an_unchanged_input_is_not_saved_again(self, qapp, tmp_path, monkeypatch, boxes):
        module, calls = _job_manager()
        dlg = _dialog(_main_window(module))
        target = tmp_path / "water.in"
        asked = _save_to(monkeypatch, target)
        dlg.save_button.click()
        assert len(boxes["information"]) == 1
        dlg.submit_to_cluster()
        assert len(asked) == 1 and calls == [(str(target), "water")]
        dlg.deleteLater()

    def test_a_changed_setting_saves_again(self, qapp, tmp_path, monkeypatch, boxes):
        module, calls = _job_manager()
        dlg = _dialog(_main_window(module))
        target = tmp_path / "water.in"
        asked = _save_to(monkeypatch, target)
        dlg.save_input()
        dlg.ecutwfc_spin.setValue(dlg.ecutwfc_spin.value() + 50)
        dlg.submit_to_cluster()
        assert len(asked) == 2 and calls
        assert target.read_text(encoding="utf-8") == dlg.preview.toPlainText()
        dlg.deleteLater()

    def test_cancelling_the_save_submits_nothing(self, qapp, tmp_path, monkeypatch, boxes):
        module, calls = _job_manager()
        dlg = _dialog(_main_window(module))
        dlg.show()
        _save_to(monkeypatch, "")
        dlg.submit_to_cluster()
        assert calls == [] and boxes["warning"] == [] and dlg.isVisible()
        dlg.close()
        dlg.deleteLater()

    def test_a_refusal_warns_and_keeps_the_window(self, qapp, tmp_path, monkeypatch, boxes):
        module, _ = _job_manager(False)
        dlg = _dialog(_main_window(module))
        dlg.show()
        _save_to(monkeypatch, tmp_path / "water.in")
        dlg.submit_to_cluster()
        assert len(boxes["warning"]) == 1 and dlg.isVisible()
        dlg.close()
        dlg.deleteLater()


class TestWorkflowSubmit:
    """A workflow is saved as a script plus inputs, and handed over together."""

    def test_ticking_a_step_turns_the_dialog_into_a_workflow(self, qapp, boxes):
        dlg = _dialog(_main_window())
        assert dlg.save_button.text() == "Save Input..." and dlg.calc_combo.isEnabled()
        dlg.wf_bands_check.setChecked(True)
        dlg.wf_dos_check.setChecked(True)
        assert dlg.save_button.text() == "Save Workflow..."
        assert not dlg.calc_combo.isEnabled()
        text = dlg.preview.toPlainText()
        assert text.startswith("# ===== run_pwscf.sh") and "# ===== pwscf.nscf.in" in text
        assert "pwscf.bands.in" in dlg.wf_steps_label.text()
        assert "orthorhombic" in dlg.wf_path_label.text() or "tetragonal" in dlg.wf_path_label.text()
        assert dlg.persistent_settings["wf_bands"] is True
        dlg.wf_bands_check.setChecked(False)
        dlg.wf_dos_check.setChecked(False)
        assert dlg.save_button.text() == "Save Input..." and "&CONTROL" in dlg.preview.toPlainText()[:20]
        dlg.deleteLater()

    def test_save_writes_the_script_and_every_input(self, qapp, tmp_path, monkeypatch, boxes):
        dlg = _dialog(_main_window())
        dlg.prefix_edit.setText("water")
        dlg.wf_optimize_combo.setCurrentText("relax")
        dlg.wf_pdos_check.setChecked(True)
        _save_to(monkeypatch, tmp_path / "run_water.sh")
        dlg.save_button.click()
        names = sorted(os.listdir(tmp_path))
        assert names == [
            "run_water.sh",
            "water.nscf.in",
            "water.projwfc.in",
            "water.relax.in",
            "water.scf.in",
        ]
        script = (tmp_path / "run_water.sh").read_bytes()
        assert b"\r\n" not in script and b"take_geometry water.relax.out water.scf.in" in script
        assert len(boxes["information"]) == 1 and "bash run_water.sh" in boxes["information"][0][2]
        dlg.deleteLater()

    def test_submit_hands_over_the_script_first_then_the_inputs(
        self, qapp, tmp_path, monkeypatch, boxes
    ):
        module, calls = _job_manager()
        dlg = _dialog(_main_window(module))
        dlg.prefix_edit.setText("water")
        dlg.wf_bands_check.setChecked(True)
        _save_to(monkeypatch, tmp_path / "run_water.sh")
        dlg.submit_to_cluster()
        (paths, name), = calls
        assert name == "water workflow"
        assert [os.path.basename(p) for p in paths] == [
            "run_water.sh",
            "water.scf.in",
            "water.bands.in",
            "water.bandsx.in",
        ]
        dlg.deleteLater()

    def test_scanned_upf_files_travel_with_the_job(self, qapp, tmp_path, monkeypatch, boxes):
        upf = tmp_path / "upf"
        upf.mkdir()
        for element in ("O", "H"):
            (upf / f"{element}.pbe.UPF").write_text("<UPF/>", encoding="utf-8")
        module, calls = _job_manager()
        dlg = _dialog(_main_window(module))
        dlg.prefix_edit.setText("water")
        dlg.pseudo_search_edit.setText(str(upf))
        dlg.scan_pseudo_folder()
        dlg.wf_dos_check.setChecked(True)
        dlg.wf_send_upf_check.setChecked(True)
        job = tmp_path / "job"
        job.mkdir()
        _save_to(monkeypatch, job / "run_water.sh")
        dlg.submit_to_cluster()
        (paths, _name), = calls
        assert sorted(os.path.basename(p) for p in paths if p.endswith(".UPF")) == [
            "H.pbe.UPF",
            "O.pbe.UPF",
        ]
        assert all(os.path.dirname(p) == str(job) for p in paths)
        assert "pseudo_dir  = './'" in (job / "water.scf.in").read_text(encoding="utf-8")
        dlg.deleteLater()
