"""Quantum ESPRESSO input generator dialog."""

from __future__ import annotations

import os
from html import escape
from types import SimpleNamespace
from typing import Optional

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import PLUGIN_NAME, PLUGIN_VERSION
from . import cluster_link, extra_steps, kpath, path_end, writer, pseudos, workflow
from .cell_model import formula, molecule_charge_and_multiplicity
from .structure_panel import (
    MOLECULE_CELLS,
    SOURCE_MANUAL,
    SOURCE_MOLECULE,
    StructurePanel,
    accept_drop_as_copy,
    dropped_cif_path,
)

MOLECULE_SOURCES = (SOURCE_MOLECULE, SOURCE_MANUAL)
NO_STRUCTURE_HINT = (
    " Draw or open one, choose a CIF file on the Structure tab, or give a reaction path "
    "its start structure on the Workflow tab."
)


class QeInputDialog(QDialog):
    _saved_path: Optional[str] = None  # the last file written
    _saved_content: Optional[str] = None  # what was written there
    _saved_extra_paths: tuple = ()  # the workflow's inputs (and UPFs), after the script

    def __init__(
        self,
        parent=None,
        persistent_settings=None,
        get_molecule=None,
        mark_modified=None,
        get_cif_viewer=None,
        context=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"{PLUGIN_NAME} v{PLUGIN_VERSION}")
        self.resize(940, 720)

        self.persistent_settings = persistent_settings if persistent_settings is not None else {}
        self.mark_modified = mark_modified
        self.context = context
        self.setAcceptDrops(True)
        self._updating = False
        self._cell = None
        self._last_settings = None  # to tell an edit from a refresh
        self._get_molecule = get_molecule
        self._pseudo_files = {}
        self._settings_kept = False  # from a document that is closed now
        self._nspin_from_molecule = False  # ticked by _apply_auto_charge, not by the user

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        self.structure_panel = StructurePanel(
            get_molecule=get_molecule, get_cif_viewer=get_cif_viewer, context=context
        )
        structure_tab = QWidget()
        structure_layout = QVBoxLayout(structure_tab)
        structure_layout.addWidget(self.structure_panel)
        structure_layout.addWidget(self._build_positions_box())
        structure_layout.addStretch(1)
        self.tabs.addTab(structure_tab, "Structure")

        self.tabs.addTab(self._build_control_tab(), "Control")
        self.tabs.addTab(self._build_system_tab(), "System")
        self.tabs.addTab(self._build_kpoints_tab(), "K-points")
        self.tabs.addTab(self._build_advanced_tab(), "Advanced")
        scroll = QScrollArea()  # taller than the dialog on a small screen
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self._build_workflow_tab())
        self.tabs.addTab(scroll, "Workflow")
        self.tabs.addTab(self._build_extra_steps_tab(), "Extra steps")

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFont(QFont("Courier New", 9))
        self.tabs.addTab(self.preview, "Preview")

        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        self.warning_label.setTextFormat(Qt.TextFormat.RichText)
        self.warning_label.setStyleSheet("QLabel { color: #b36b00; }")
        self.warning_label.linkActivated.connect(self._use_default_settings)
        self.warning_label.setVisible(False)
        layout.addWidget(self.warning_label)

        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("Save Input...", QDialogButtonBox.ButtonRole.AcceptRole)
        self.copy_button = buttons.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        self.submit_button = buttons.addButton(
            "Submit to Cluster...", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.submit_button.setToolTip(
            "Save the input and hand it to the Job Manager plugin, which uploads "
            "and submits it to a remote cluster."
        )
        # Only meaningful with Job Manager installed; otherwise it is not shown.
        self.submit_button.setVisible(cluster_link.is_available(self.parent()))
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        self.save_button.clicked.connect(self.save_input)
        self.copy_button.clicked.connect(self.copy_preview)
        self.submit_button.clicked.connect(self.submit_to_cluster)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

        self.apply_settings(self.persistent_settings)
        self.structure_panel.changed.connect(self.update_preview)
        self.update_preview()

    # -- tabs -------------------------------------------------------------

    def _build_positions_box(self) -> QGroupBox:
        box = QGroupBox("Coordinates")
        form = QFormLayout(box)
        self.units_combo = QComboBox()
        self.units_combo.addItems(writer.POSITION_UNITS)
        form.addRow("ATOMIC_POSITIONS:", self.units_combo)
        self.units_combo.currentTextChanged.connect(self.update_preview)
        return box

    def _build_control_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)

        box = QGroupBox("&CONTROL")
        form = QFormLayout(box)
        self.calc_combo = QComboBox()
        self.calc_combo.addItems(writer.CALCULATIONS)
        form.addRow("calculation:", self.calc_combo)
        self.title_edit = QLineEdit()
        form.addRow("title:", self.title_edit)
        self.prefix_edit = QLineEdit()
        form.addRow("prefix:", self.prefix_edit)
        self.outdir_edit = QLineEdit()
        form.addRow("outdir:", self.outdir_edit)
        self.pseudo_dir_edit = QLineEdit()
        form.addRow("pseudo_dir:", self.pseudo_dir_edit)
        self.pseudo_pattern_combo = QComboBox()
        self.pseudo_pattern_combo.setEditable(True)
        self.pseudo_pattern_combo.addItems(writer.PSEUDO_PATTERNS)
        form.addRow("UPF pattern:", self.pseudo_pattern_combo)
        hint = QLabel("{El} = Si, {el} = si, {EL} = SI")
        form.addRow("", hint)

        search_row = QWidget()
        search_layout = QHBoxLayout(search_row)
        search_layout.setContentsMargins(0, 0, 0, 0)
        self.pseudo_search_edit = QLineEdit()
        self.pseudo_search_edit.setPlaceholderText("Folder holding your .UPF files")
        browse_button = QPushButton("Browse...")
        browse_button.clicked.connect(self._browse_pseudo_folder)
        scan_button = QPushButton("Scan")
        scan_button.clicked.connect(self.scan_pseudo_folder)
        self.copy_button_pseudo = QPushButton("Copy into pseudo_dir")
        self.copy_button_pseudo.clicked.connect(self.copy_pseudos)
        search_layout.addWidget(self.pseudo_search_edit, 1)
        search_layout.addWidget(browse_button)
        search_layout.addWidget(scan_button)
        search_layout.addWidget(self.copy_button_pseudo)
        form.addRow("UPF folder:", search_row)

        self.pseudo_status_label = QLabel("Not scanned - the pattern above is used.")
        self.pseudo_status_label.setWordWrap(True)
        form.addRow("", self.pseudo_status_label)
        self.pseudo_choice_widget = QWidget()
        self.pseudo_choice_form = QFormLayout(self.pseudo_choice_widget)
        self.pseudo_choice_form.setContentsMargins(0, 0, 0, 0)
        self.pseudo_choice_widget.setVisible(False)
        self.pseudo_choice_combos = {}
        form.addRow("", self.pseudo_choice_widget)
        self.tprnfor_check = QCheckBox("tprnfor (print forces)")
        self.tstress_check = QCheckBox("tstress (print stress)")
        form.addRow("", self.tprnfor_check)
        form.addRow("", self.tstress_check)
        outer.addWidget(box)

        relax_box = QGroupBox("Relaxation / dynamics")
        relax_form = QFormLayout(relax_box)
        self.nstep_spin = QSpinBox()
        self.nstep_spin.setRange(1, 100000)
        relax_form.addRow("nstep:", self.nstep_spin)
        self.etot_edit = QLineEdit()
        relax_form.addRow("etot_conv_thr:", self.etot_edit)
        self.forc_edit = QLineEdit()
        relax_form.addRow("forc_conv_thr:", self.forc_edit)
        self.press_spin = QDoubleSpinBox()
        self.press_spin.setRange(-100000.0, 100000.0)
        self.press_spin.setSuffix(" kbar")
        relax_form.addRow("press (vc):", self.press_spin)
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 10000.0)
        self.temp_spin.setSuffix(" K")
        relax_form.addRow("tempw (md):", self.temp_spin)
        self.dt_spin = QDoubleSpinBox()
        self.dt_spin.setRange(0.1, 1000.0)
        self.dt_spin.setSuffix(" Ry a.u.")
        relax_form.addRow("dt (md):", self.dt_spin)
        outer.addWidget(relax_box)
        outer.addStretch(1)

        self.calc_combo.currentTextChanged.connect(self.update_preview)
        self.pseudo_pattern_combo.currentTextChanged.connect(self._on_pattern_changed)
        for widget in (
            self.title_edit,
            self.prefix_edit,
            self.outdir_edit,
            self.pseudo_dir_edit,
            self.etot_edit,
            self.forc_edit,
        ):
            widget.textChanged.connect(self.update_preview)
        for widget in (self.tprnfor_check, self.tstress_check):
            widget.toggled.connect(self.update_preview)
        for widget in (self.press_spin, self.temp_spin, self.dt_spin):
            widget.valueChanged.connect(self.update_preview)
        self.nstep_spin.valueChanged.connect(self.update_preview)
        return tab

    def _build_system_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)

        box = QGroupBox("&SYSTEM")
        form = QFormLayout(box)
        self.functional_combo = QComboBox()
        self.functional_combo.addItems(writer.FUNCTIONALS)
        form.addRow("input_dft:", self.functional_combo)
        self.ecutwfc_spin = QDoubleSpinBox()
        self.ecutwfc_spin.setRange(5.0, 500.0)
        self.ecutwfc_spin.setSuffix(" Ry")
        form.addRow("ecutwfc:", self.ecutwfc_spin)
        self.ecutrho_auto_check = QCheckBox("ecutrho = 8 x ecutwfc")
        form.addRow("", self.ecutrho_auto_check)
        self.ecutrho_spin = QDoubleSpinBox()
        self.ecutrho_spin.setRange(20.0, 4000.0)
        self.ecutrho_spin.setSuffix(" Ry")
        form.addRow("ecutrho:", self.ecutrho_spin)
        self.occupations_combo = QComboBox()
        self.occupations_combo.addItems(writer.OCCUPATIONS)
        form.addRow("occupations:", self.occupations_combo)
        self.smearing_combo = QComboBox()
        self.smearing_combo.addItems(writer.SMEARING)
        form.addRow("smearing:", self.smearing_combo)
        self.degauss_spin = QDoubleSpinBox()
        self.degauss_spin.setRange(0.0001, 1.0)
        self.degauss_spin.setDecimals(4)
        self.degauss_spin.setSingleStep(0.005)
        self.degauss_spin.setSuffix(" Ry")
        form.addRow("degauss:", self.degauss_spin)
        self.nspin_check = QCheckBox("nspin = 2 (spin polarised)")
        form.addRow("", self.nspin_check)
        self.magnetization_spin = QDoubleSpinBox()
        self.magnetization_spin.setRange(-1.0, 1.0)
        self.magnetization_spin.setSingleStep(0.1)
        form.addRow("starting_magnetization:", self.magnetization_spin)
        self.vdw_combo = QComboBox()
        self.vdw_combo.addItems(writer.VDW_OPTIONS)
        form.addRow("vdw_corr:", self.vdw_combo)
        self.isolated_combo = QComboBox()
        self.isolated_combo.addItems(writer.ASSUME_ISOLATED)
        self.isolated_combo.setToolTip(
            "Removes the interaction between periodic images: martyna-tuckerman or "
            "makov-payne (cubic box only) for a molecule, 2D or esm for a slab."
        )
        form.addRow("assume_isolated:", self.isolated_combo)
        self.nbnd_spin = QSpinBox()
        self.nbnd_spin.setRange(0, 100000)
        self.nbnd_spin.setSpecialValueText("auto")
        form.addRow("nbnd:", self.nbnd_spin)
        self.charge_spin = QDoubleSpinBox()
        self.charge_spin.setRange(-9999.0, 9999.0)
        self.charge_spin.setSingleStep(1.0)
        self.charge_spin.setDecimals(2)
        # First of its slots: update_preview would put the drawn charge back.
        self.charge_spin.valueChanged.connect(self._on_charge_edited)
        form.addRow("tot_charge:", self.charge_spin)
        self.auto_charge_check = QCheckBox("Read the charge and spin from the molecule")
        self.auto_charge_check.setToolTip(
            "Sets tot_charge and, for unpaired electrons, nspin = 2 as drawn. A crystal is "
            "neutral. Changing one of them by hand turns this off."
        )
        form.addRow("", self.auto_charge_check)
        outer.addWidget(box)

        elec_box = QGroupBox("&ELECTRONS")
        elec_form = QFormLayout(elec_box)
        self.conv_thr_edit = QLineEdit()
        elec_form.addRow("conv_thr:", self.conv_thr_edit)
        self.mixing_spin = QDoubleSpinBox()
        self.mixing_spin.setRange(0.01, 1.0)
        self.mixing_spin.setSingleStep(0.05)
        elec_form.addRow("mixing_beta:", self.mixing_spin)
        self.maxstep_spin = QSpinBox()
        self.maxstep_spin.setRange(1, 10000)
        elec_form.addRow("electron_maxstep:", self.maxstep_spin)
        self.diag_combo = QComboBox()
        self.diag_combo.addItems(writer.DIAGONALIZATION)
        elec_form.addRow("diagonalization:", self.diag_combo)
        outer.addWidget(elec_box)

        outer.addStretch(1)

        for widget in (
            self.functional_combo,
            self.occupations_combo,
            self.smearing_combo,
            self.vdw_combo,
            self.isolated_combo,
            self.diag_combo,
        ):
            widget.currentTextChanged.connect(self.update_preview)
        for widget in (
            self.ecutwfc_spin,
            self.ecutrho_spin,
            self.degauss_spin,
            self.magnetization_spin,
            self.mixing_spin,
            self.charge_spin,
        ):
            widget.valueChanged.connect(self.update_preview)
        self.nbnd_spin.valueChanged.connect(self.update_preview)
        self.auto_charge_check.toggled.connect(self.update_preview)
        self.maxstep_spin.valueChanged.connect(self.update_preview)
        self.nspin_check.toggled.connect(self._on_nspin_toggled)
        for widget in (self.ecutrho_auto_check, self.nspin_check):
            widget.toggled.connect(self.update_preview)
        self.conv_thr_edit.textChanged.connect(self.update_preview)
        return tab

    def _build_advanced_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        note = QLabel(
            "Any pw.x keyword can be added here, one <i>keyword = value</i> per line (commas "
            "also separate them, <i>!</i> starts a comment). Values are written exactly as "
            "typed, so quote strings: <i>mixing_mode = 'local-TF'</i>. A keyword the other "
            "tabs already write is replaced, not repeated."
        )
        note.setWordWrap(True)
        outer.addWidget(note)
        placeholders = {
            "CONTROL": "restart_mode = 'restart'\nmax_seconds = 86000\ndisk_io = 'low'",
            "SYSTEM": "nbnd = 40\nnoncolin = .true.\nlspinorb = .true.\necutfock = 100",
            "ELECTRONS": "mixing_mode = 'local-TF'\nmixing_ndim = 12\nstartingwfc = 'random'",
            "IONS": "trust_radius_max = 0.5\nupscale = 100",
            "CELL": "cell_dofree = 'ibrav'\npress_conv_thr = 0.1",
        }
        self.extra_tabs = QTabWidget()
        self.extra_edits = {}
        for name in writer.NAMELISTS:
            edit = QPlainTextEdit()
            edit.setFont(QFont("Courier New", 9))
            edit.setPlaceholderText(placeholders[name])
            edit.textChanged.connect(self.update_preview)
            self.extra_edits[name] = edit
            self.extra_tabs.addTab(edit, f"&{name}")
        self.extra_cards_edit = QPlainTextEdit()
        self.extra_cards_edit.setFont(QFont("Courier New", 9))
        self.extra_cards_edit.setPlaceholderText(
            "HUBBARD ortho-atomic\n  U Fe-3d 4.0\n\n"
            "K_POINTS crystal_b\n  3\n  0.0 0.0 0.0 20\n  0.5 0.0 0.0 20\n  0.5 0.5 0.0 1\n\n"
            "(a card named here replaces the generated card of the same name)"
        )
        self.extra_cards_edit.textChanged.connect(self.update_preview)
        self.extra_tabs.addTab(self.extra_cards_edit, "Cards")
        outer.addWidget(self.extra_tabs, 1)
        # The older single &SYSTEM box, kept as a name for callers that used it.
        self.extra_edit = self.extra_edits["SYSTEM"]
        return tab

    def _build_workflow_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        note = QLabel(
            "Chain the runs that build on an scf into one job: every input plus a bash "
            "script that runs them in order in one directory and stops at the first "
            "failure. Leave everything unticked for a single pw.x input."
        )
        note.setWordWrap(True)
        outer.addWidget(note)

        steps = QGroupBox("Steps")
        form = QFormLayout(steps)
        self.wf_optimize_combo = QComboBox()
        self.wf_optimize_combo.addItems(workflow.OPTIMIZE_CHOICES)
        self.wf_optimize_combo.setToolTip(
            "Optimise first. The script copies the final structure from its output "
            "into every later pw.x input."
        )
        form.addRow("Optimise first:", self.wf_optimize_combo)
        self.wf_phonon_gamma_check = QCheckBox("Phonons at \u0393 (ph.x, dynmat.x): modes, IR")
        self.wf_phonon_disp_check = QCheckBox(
            "Phonon dispersion (ph.x on a q grid, q2r.x, matdyn.x) and phonon DOS"
        )
        self.wf_bands_check = QCheckBox("Band structure (pw.x bands, bands.x)")
        self.wf_dos_check = QCheckBox("DOS (pw.x nscf, dos.x)")
        self.wf_pdos_check = QCheckBox("Projected DOS (pw.x nscf, projwfc.x)")
        self.wf_epsilon_check = QCheckBox("Dielectric function (pw.x nscf, epsilon.x)")
        self.wf_pp_density_check = QCheckBox("Charge density (pp.x), with the spin density")
        self.wf_pp_density_check.setToolTip(
            "Cube files prefix.rho.cube and, for a spin-polarised run, prefix.spin.cube."
        )
        self.wf_pp_potential_check = QCheckBox("Electrostatic potential (pp.x): work function")
        self.wf_pp_potential_check.setToolTip(
            "V_bare + V_H as prefix.pot.cube. For a slab, its value in the vacuum minus the "
            "Fermi energy is the work function."
        )
        self.wf_pp_orbitals_check = QCheckBox("HOMO and LUMO at \u0393 (pw.x nscf, pp.x)")
        self.wf_pp_orbitals_check.setToolTip(
            "Cube files of |\u03c8|\u00b2 with the sign of \u03c8, one set per spin."
        )
        self.wf_epsilon_check.setToolTip(
            "Real and imaginary \u03b5 against the photon energy, from independent-particle "
            "transitions. The nscf run keeps every k point of the mesh (nosym, noinv), so it "
            "costs more than the one for the DOS."
        )
        self._wf_step_checks = {
            "wf_phonon_gamma": self.wf_phonon_gamma_check,
            "wf_phonon_dispersion": self.wf_phonon_disp_check,
            "wf_bands": self.wf_bands_check,
            "wf_dos": self.wf_dos_check,
            "wf_pdos": self.wf_pdos_check,
            "wf_epsilon": self.wf_epsilon_check,
            "wf_pp_density": self.wf_pp_density_check,
            "wf_pp_potential": self.wf_pp_potential_check,
            "wf_pp_orbitals": self.wf_pp_orbitals_check,
        }
        grid = QGridLayout()
        for index, check in enumerate(self._wf_step_checks.values()):
            grid.addWidget(check, index % 5, index // 5)
        form.addRow(grid)
        outer.addWidget(steps)
        outer.addWidget(self._build_neb_box())

        opts = QGroupBox("Options")
        opt_form = QFormLayout(opts)
        self.wf_path_label = QLabel()
        self.wf_path_label.setWordWrap(True)
        opt_form.addRow("k / q path:", self.wf_path_label)
        self.wf_points_spin = QSpinBox()
        self.wf_points_spin.setRange(10, 2000)
        self.wf_points_spin.setToolTip("Points along the whole path, spread by length.")
        opt_form.addRow("Points on the path:", self.wf_points_spin)
        self.wf_factor_spin = QSpinBox()
        self.wf_factor_spin.setRange(1, 8)
        self.wf_factor_spin.setPrefix("\u00d7 ")
        self.wf_factor_spin.setToolTip("The nscf mesh is the scf mesh times this.")
        opt_form.addRow("nscf mesh:", self.wf_factor_spin)
        self.wf_eps_wmax_spin = QDoubleSpinBox()
        self.wf_eps_wmax_spin.setRange(1.0, 500.0)
        self.wf_eps_wmax_spin.setDecimals(1)
        self.wf_eps_wmax_spin.setSuffix(" eV")
        self.wf_eps_wmax_spin.setToolTip(
            "Highest photon energy (wmax). Transitions to states above the nscf bands are not "
            "counted; set nbnd on the System tab for a wide range."
        )
        opt_form.addRow("\u03b5 up to:", self.wf_eps_wmax_spin)
        self.wf_eps_smear_spin = QDoubleSpinBox()
        self.wf_eps_smear_spin.setRange(0.01, 5.0)
        self.wf_eps_smear_spin.setDecimals(3)
        self.wf_eps_smear_spin.setSingleStep(0.05)
        self.wf_eps_smear_spin.setSuffix(" eV")
        self.wf_eps_smear_spin.setToolTip("Broadening of the transitions (intersmear).")
        opt_form.addRow("\u03b5 broadening:", self.wf_eps_smear_spin)
        qrow = QWidget()
        qlay = QHBoxLayout(qrow)
        qlay.setContentsMargins(0, 0, 0, 0)
        self.wf_qmesh_spins = []
        for _axis in range(3):
            spin = QSpinBox()
            spin.setRange(1, 20)
            qlay.addWidget(spin)
            self.wf_qmesh_spins.append(spin)
        qlay.addStretch(1)
        opt_form.addRow("q grid (dispersion):", qrow)
        self.wf_np_spin = QSpinBox()
        self.wf_np_spin.setRange(1, 4096)
        self.wf_np_spin.setToolTip(
            "Default MPI process count written in the script. NP, or the scheduler's "
            "SLURM_NTASKS / PBS_NP, overrides it when the job runs."
        )
        opt_form.addRow("MPI processes:", self.wf_np_spin)
        self.wf_send_upf_check = QCheckBox(
            "Send the scanned UPF files with the job (pseudo_dir = './')"
        )
        self.wf_send_upf_check.setToolTip(
            "Submit to Cluster uploads the UPF files found by Scan (Control tab) "
            "beside the inputs. Save writes pseudo_dir = './' and copies them too."
        )
        opt_form.addRow("", self.wf_send_upf_check)
        outer.addWidget(opts)

        self.wf_steps_label = QLabel()
        self.wf_steps_label.setWordWrap(True)
        self.wf_steps_label.setTextFormat(Qt.TextFormat.PlainText)
        self.wf_steps_label.setFont(QFont("Courier New", 9))
        outer.addWidget(self.wf_steps_label)
        outer.addStretch(1)

        self.wf_optimize_combo.currentTextChanged.connect(self.update_preview)
        for check in [*self._wf_step_checks.values(), self.wf_send_upf_check]:
            check.toggled.connect(self.update_preview)
        for spin in [
            self.wf_points_spin,
            self.wf_factor_spin,
            self.wf_np_spin,
            self.wf_eps_wmax_spin,
            self.wf_eps_smear_spin,
        ] + self.wf_qmesh_spins:
            spin.valueChanged.connect(self.update_preview)
        return tab

    def _build_neb_box(self) -> QGroupBox:
        box = QGroupBox("Reaction path (neb.x), instead of the steps above")
        box.setCheckable(True)
        box.setChecked(False)
        box.setToolTip(
            "The minimum-energy path between two structures and the barrier on it."
        )
        self.wf_neb_box = box
        form = QFormLayout(box)
        self.wf_neb_start_edit = QLineEdit()
        self.wf_neb_start_edit.setPlaceholderText(
            "Empty: the structure of the Structure tab. Or CIF, POSCAR or XYZ"
        )
        self.wf_neb_start_edit.setToolTip(
            "A file here takes the place of the structure of the Structure tab, as it is: no "
            "repeats and no primitive cell. An XYZ file gets the vacuum box of the Structure tab."
        )
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_neb_start)
        row = QHBoxLayout()
        row.addWidget(self.wf_neb_start_edit, 1)
        row.addWidget(browse)
        form.addRow("Start structure:", row)
        self.wf_neb_end_edit = QLineEdit()
        self.wf_neb_end_edit.setPlaceholderText("CIF, POSCAR or XYZ with the same atoms")
        self.wf_neb_end_edit.setToolTip(
            "The same atoms in the same order, and the same cell. An XYZ file is laid over the "
            "molecule of the start."
        )
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_neb_end)
        row = QHBoxLayout()
        row.addWidget(self.wf_neb_end_edit, 1)
        row.addWidget(browse)
        form.addRow("End structure:", row)
        self.wf_neb_images_spin = QSpinBox()
        self.wf_neb_images_spin.setRange(workflow.MIN_IMAGES, 101)
        self.wf_neb_images_spin.setToolTip("Images on the path, both ends included.")
        self.wf_neb_climb_check = QCheckBox("Climbing image")
        self.wf_neb_climb_check.setToolTip(
            "The highest image climbs to the saddle point (CI_scheme = 'auto')."
        )
        row = QHBoxLayout()
        row.addWidget(self.wf_neb_images_spin)
        row.addWidget(self.wf_neb_climb_check)
        row.addStretch(1)
        form.addRow("Images:", row)
        box.toggled.connect(self.update_preview)
        self.wf_neb_start_edit.textChanged.connect(self.update_preview)
        self.wf_neb_end_edit.textChanged.connect(self.update_preview)
        self.wf_neb_images_spin.valueChanged.connect(self.update_preview)
        self.wf_neb_climb_check.toggled.connect(self.update_preview)
        return box

    def _browse_neb_start(self) -> None:  # pragma: no cover - file dialog
        self._browse_neb(self.wf_neb_start_edit, "Start")

    def _browse_neb_end(self) -> None:  # pragma: no cover - file dialog
        self._browse_neb(self.wf_neb_end_edit, "End")

    def _browse_neb(self, edit, which: str) -> None:  # pragma: no cover - file dialog
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"{which} of the reaction path",
            edit.text(),
            "Structures (*.cif *.xyz *.vasp *POSCAR* *CONTCAR*);;All files (*)",
        )
        if path:
            edit.setText(path)

    def _build_extra_steps_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        note = QLabel(
            "Any other Quantum ESPRESSO program, run after the steps of the Workflow tab. "
            "A line '@ program.x name' starts a step; the lines below it are its input file. "
            "Add 'serial' to run it without mpirun. {prefix} and {outdir} are filled in."
        )
        note.setWordWrap(True)
        outer.addWidget(note)
        row = QHBoxLayout()
        row.addWidget(QLabel("Template:"))
        self.wf_template_combo = QComboBox()
        self.wf_template_combo.addItems(list(extra_steps.TEMPLATES))
        row.addWidget(self.wf_template_combo, 1)
        insert = QPushButton("Insert")
        insert.setAutoDefault(False)
        insert.setToolTip("Add the template below the steps already there, ready to edit.")
        insert.clicked.connect(self.insert_template)
        row.addWidget(insert)
        outer.addLayout(row)
        self.wf_extra_edit = QPlainTextEdit()
        self.wf_extra_edit.setFont(QFont("Courier New", 10))
        self.wf_extra_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.wf_extra_edit.textChanged.connect(self.update_preview)
        outer.addWidget(self.wf_extra_edit, 1)
        return tab

    def insert_template(self) -> None:
        text = self.wf_extra_edit.toPlainText().rstrip()
        template = extra_steps.TEMPLATES[self.wf_template_combo.currentText()]
        self.wf_extra_edit.setPlainText(f"{text}\n\n{template}" if text else template)

    def _build_kpoints_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        box = QGroupBox("K_POINTS")
        form = QFormLayout(box)
        self.kmode_combo = QComboBox()
        self.kmode_combo.addItems(writer.KPOINT_MODES)
        form.addRow("Mode:", self.kmode_combo)

        mesh_widget = QWidget()
        grid = QGridLayout(mesh_widget)
        grid.setContentsMargins(0, 0, 0, 0)
        self.kmesh_spins = []
        self.kshift_checks = []
        for column, axis in enumerate("123"):
            spin = QSpinBox()
            spin.setRange(1, 200)
            grid.addWidget(QLabel(f"n{axis}:"), 0, column * 2)
            grid.addWidget(spin, 0, column * 2 + 1)
            self.kmesh_spins.append(spin)
            check = QCheckBox(f"shift {axis}")
            grid.addWidget(check, 1, column * 2, 1, 2)
            self.kshift_checks.append(check)
        form.addRow("Mesh / shift:", mesh_widget)

        self.kspacing_spin = QDoubleSpinBox()
        self.kspacing_spin.setRange(0.001, 1.0)
        self.kspacing_spin.setDecimals(4)
        self.kspacing_spin.setSingleStep(0.005)
        self.kspacing_spin.setSuffix(" 1/A (no 2\u03c0)")
        self.kspacing_spin.setToolTip(
            "Largest distance between k-points along each reciprocal lattice vector, "
            "without the 2\u03c0 factor: n = ceil(|b| / spacing).\n"
            "VASP's KSPACING and pymatgen include 2\u03c0, so their 0.2 is about 0.032 here."
        )
        form.addRow("Automatic spacing:", self.kspacing_spin)
        self.slab_kpoint_check = QCheckBox("For a slab, force the third k-point to 1")
        self.slab_kpoint_check.setChecked(True)
        form.addRow("", self.slab_kpoint_check)
        outer.addWidget(box)

        hint = QLabel(
            "A molecule in a large box normally needs only the Gamma point; "
            "'K_POINTS gamma' also halves the cost versus a 1x1x1 mesh."
        )
        hint.setWordWrap(True)
        outer.addWidget(hint)
        outer.addStretch(1)

        self.kmode_combo.currentTextChanged.connect(self.update_preview)
        for spin in self.kmesh_spins:
            spin.valueChanged.connect(self.update_preview)
        for check in self.kshift_checks:
            check.toggled.connect(self.update_preview)
        self.kspacing_spin.valueChanged.connect(self.update_preview)
        self.slab_kpoint_check.toggled.connect(self.update_preview)
        return tab

    # -- drag and drop ----------------------------------------------------

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Accept a CIF dropped anywhere on the dialog, not only on the panel."""
        if dropped_cif_path(event.mimeData()):
            accept_drop_as_copy(event)
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt naming
        path = dropped_cif_path(event.mimeData())
        if not path:
            event.ignore()
            return
        if accept_drop_as_copy(event):
            self.structure_panel.load_cif_path(path)

    # -- settings ---------------------------------------------------------

    def apply_settings(self, settings) -> None:
        settings = {**writer.default_settings(), **(settings or {})}
        if settings["diagonalization"] not in writer.DIAGONALIZATION:
            QMessageBox.warning(self, "Unsupported solver", "PPCG is no longer supported. Select a supported diagonalization method.")
        self._updating = True
        self._settings_kept = False
        try:
            self.calc_combo.setCurrentText(settings.get("calculation", "scf"))
            self.title_edit.setText(str(settings.get("title", "")))
            self.prefix_edit.setText(str(settings.get("prefix", "pwscf")))
            self.outdir_edit.setText(str(settings.get("outdir", "./out")))
            self.pseudo_dir_edit.setText(str(settings.get("pseudo_dir", "./pseudo")))
            self.pseudo_pattern_combo.setCurrentText(
                str(settings.get("pseudo_pattern", writer.PSEUDO_PATTERNS[0]))
            )
            self.tprnfor_check.setChecked(bool(settings.get("tprnfor", True)))
            self.tstress_check.setChecked(bool(settings.get("tstress", True)))
            self.nstep_spin.setValue(int(settings.get("nstep", 100)))
            self.etot_edit.setText(str(settings.get("etot_conv_thr", 1e-5)))
            self.forc_edit.setText(str(settings.get("forc_conv_thr", 1e-4)))
            self.press_spin.setValue(float(settings.get("press", 0.0)))
            self.temp_spin.setValue(float(settings.get("temperature", 300.0)))
            self.dt_spin.setValue(float(settings.get("dt", 20.0)))

            functional = settings.get("functional", writer.FUNCTIONALS[0])
            self.functional_combo.setCurrentText(writer.FUNCTIONALS[0] if functional == "POTCAR/UPF default" else functional)
            self.ecutwfc_spin.setValue(float(settings.get("ecutwfc", 60.0)))
            self.ecutrho_auto_check.setChecked(bool(settings.get("ecutrho_auto", True)))
            self.ecutrho_spin.setValue(float(settings.get("ecutrho", 480.0)))
            self.occupations_combo.setCurrentText(settings.get("occupations", "smearing"))
            self.smearing_combo.setCurrentText(settings.get("smearing", writer.SMEARING[0]))
            self.degauss_spin.setValue(float(settings.get("degauss", 0.01)))
            self.nspin_check.setChecked(bool(settings.get("nspin")))
            self._nspin_from_molecule = bool(settings.get("nspin_from_molecule", False))
            self.magnetization_spin.setValue(float(settings.get("starting_magnetization", 0.5)))
            self.vdw_combo.setCurrentText(settings.get("vdw", writer.VDW_OPTIONS[0]))
            self.isolated_combo.setCurrentText(
                settings.get("assume_isolated", writer.ASSUME_ISOLATED[0])
            )
            self.conv_thr_edit.setText(str(settings.get("conv_thr", 1e-8)))
            self.mixing_spin.setValue(float(settings.get("mixing_beta", 0.7)))
            self.maxstep_spin.setValue(int(settings.get("electron_maxstep", 200)))
            self.diag_combo.setCurrentText(settings.get("diagonalization", "david"))
            extras = dict(settings.get("extra_namelists") or {})
            if settings.get("extra_system"):
                # Settings saved before 0.10.0 kept only &SYSTEM extras.
                extras["SYSTEM"] = "\n".join(
                    text for text in (str(settings["extra_system"]), extras.get("SYSTEM", "")) if text
                )
            for name, edit in self.extra_edits.items():
                edit.setPlainText(str(extras.get(name, "") or ""))
            self.extra_cards_edit.setPlainText(str(settings.get("extra_cards", "") or ""))

            self.kmode_combo.setCurrentText(settings.get("kpoint_mode", writer.KPOINT_MODES[1]))
            for spin, value in zip(self.kmesh_spins, settings.get("kmesh", [4, 4, 4])):
                spin.setValue(max(1, int(value)))
            for check, value in zip(self.kshift_checks, settings.get("kshift", [0, 0, 0])):
                check.setChecked(bool(value))
            self.kspacing_spin.setValue(float(settings.get("kspacing", 0.03)))
            self.slab_kpoint_check.setChecked(bool(settings.get("slab_kpoints_c1", True)))
            self.nbnd_spin.setValue(int(settings.get("nbnd", 0) or 0))
            self.charge_spin.setValue(float(settings.get("tot_charge", 0.0) or 0.0))
            self.auto_charge_check.setChecked(bool(settings.get("auto_charge", False)))
            self.pseudo_search_edit.setText(str(settings.get("pseudo_search_dir", "") or ""))
            self._pseudo_files = dict(settings.get("pseudo_files") or {})
            self._show_pseudo_choices({})
            self.units_combo.setCurrentText(
                settings.get("position_units", writer.POSITION_UNITS[0])
            )
            wf = workflow.options(settings)
            self.wf_optimize_combo.setCurrentText(str(wf["wf_optimize"]))
            for key, check in self._wf_step_checks.items():
                check.setChecked(bool(wf[key]))
            self.wf_neb_box.setChecked(bool(wf["wf_neb"]))
            self.wf_neb_start_edit.setText(str(wf["wf_neb_start"] or ""))
            self.wf_neb_end_edit.setText(str(wf["wf_neb_end"] or ""))
            self.wf_neb_images_spin.setValue(int(wf["wf_neb_images"]))
            self.wf_neb_climb_check.setChecked(bool(wf["wf_neb_climb"]))
            self.wf_extra_edit.setPlainText(str(wf["wf_extra"] or ""))
            self.wf_eps_wmax_spin.setValue(float(wf["wf_eps_wmax"]))
            self.wf_eps_smear_spin.setValue(float(wf["wf_eps_smear"]))
            self.wf_points_spin.setValue(int(wf["wf_path_points"]))
            self.wf_factor_spin.setValue(int(wf["wf_nscf_factor"]))
            for spin, value in zip(self.wf_qmesh_spins, list(wf["wf_qmesh"]) + [4, 4, 4]):
                spin.setValue(max(1, int(value)))
            self.wf_np_spin.setValue(int(wf["wf_np"]))
            self.wf_send_upf_check.setChecked(bool(wf["wf_send_upf"]))
            self.structure_panel.apply_settings(settings)
        finally:
            self._updating = False
        self._last_settings = None  # shown, not edited
        self.update_preview()

    def read_settings(self) -> dict:
        settings = {
            "calculation": self.calc_combo.currentText(),
            "title": self.title_edit.text(),
            "prefix": self.prefix_edit.text(),
            "outdir": self.outdir_edit.text(),
            "pseudo_dir": self.pseudo_dir_edit.text(),
            "pseudo_pattern": self.pseudo_pattern_combo.currentText(),
            "tprnfor": self.tprnfor_check.isChecked(),
            "tstress": self.tstress_check.isChecked(),
            "nstep": self.nstep_spin.value(),
            "etot_conv_thr": _to_float(self.etot_edit.text()),
            "forc_conv_thr": _to_float(self.forc_edit.text()),
            "press": self.press_spin.value(),
            "temperature": self.temp_spin.value(),
            "dt": self.dt_spin.value(),
            "functional": self.functional_combo.currentText(),
            "ecutwfc": self.ecutwfc_spin.value(),
            "ecutrho_auto": self.ecutrho_auto_check.isChecked(),
            "ecutrho": self.ecutrho_spin.value(),
            "occupations": self.occupations_combo.currentText(),
            "smearing": self.smearing_combo.currentText(),
            "degauss": self.degauss_spin.value(),
            "nspin": self.nspin_check.isChecked(),
            "nspin_from_molecule": self._nspin_from_molecule,
            "starting_magnetization": self.magnetization_spin.value(),
            "vdw": self.vdw_combo.currentText(),
            "assume_isolated": self.isolated_combo.currentText(),
            "conv_thr": _to_float(self.conv_thr_edit.text()),
            "mixing_beta": self.mixing_spin.value(),
            "electron_maxstep": self.maxstep_spin.value(),
            "diagonalization": self.diag_combo.currentText(),
            # Migrated into extra_namelists["SYSTEM"] by apply_settings.
            "extra_system": "",
            "extra_namelists": {
                name: edit.toPlainText()
                for name, edit in self.extra_edits.items()
                if edit.toPlainText().strip()
            },
            "extra_cards": self.extra_cards_edit.toPlainText(),
            "kpoint_mode": self.kmode_combo.currentText(),
            "kmesh": [spin.value() for spin in self.kmesh_spins],
            "kshift": [1 if check.isChecked() else 0 for check in self.kshift_checks],
            "kspacing": self.kspacing_spin.value(),
            "slab_kpoints_c1": self.slab_kpoint_check.isChecked(),
            "nbnd": self.nbnd_spin.value(),
            "tot_charge": self.charge_spin.value(),
            "auto_charge": self.auto_charge_check.isChecked(),
            "pseudo_search_dir": self.pseudo_search_edit.text(),
            "pseudo_files": dict(self._pseudo_files),
            "position_units": self.units_combo.currentText(),
        }
        settings.update(
            {
                "wf_optimize": self.wf_optimize_combo.currentText(),
                **{key: check.isChecked() for key, check in self._wf_step_checks.items()},
                "wf_neb": self.wf_neb_box.isChecked(),
                "wf_neb_start": self.wf_neb_start_edit.text().strip(),
                "wf_neb_end": self.wf_neb_end_edit.text().strip(),
                "wf_neb_images": self.wf_neb_images_spin.value(),
                "wf_neb_climb": self.wf_neb_climb_check.isChecked(),
                "wf_extra": self.wf_extra_edit.toPlainText(),
                "wf_eps_wmax": self.wf_eps_wmax_spin.value(),
                "wf_eps_smear": self.wf_eps_smear_spin.value(),
                "wf_path_points": self.wf_points_spin.value(),
                "wf_nscf_factor": self.wf_factor_spin.value(),
                "wf_qmesh": [spin.value() for spin in self.wf_qmesh_spins],
                "wf_np": self.wf_np_spin.value(),
                "wf_send_upf": self.wf_send_upf_check.isChecked(),
            }
        )
        settings.update(self.structure_panel.read_settings())
        return settings

    # -- preview / output -------------------------------------------------

    def update_preview(self, *_args) -> None:
        if self._updating:
            return
        error = ""
        start_file = self._neb_start_file()
        try:
            if start_file:
                self._cell = path_end.start_cell(
                    start_file,
                    padding=self.structure_panel.padding(),
                    cubic=self.structure_panel.cubic_check.isChecked()
                    and not self.structure_panel.per_axis_check.isChecked(),
                )
            else:
                self._cell = self.structure_panel.build_cell()
        except (ValueError, OSError) as exc:
            self._cell = None
            error = str(exc)
        self._apply_auto_charge()
        settings = self.read_settings()
        self.persistent_settings.update(settings)
        edited = self._last_settings is not None and settings != self._last_settings
        self._last_settings = settings
        if edited and self.mark_modified is not None:
            try:
                self.mark_modified()
            except Exception:  # pragma: no cover - host API guard
                pass

        self.ecutrho_spin.setEnabled(not self.ecutrho_auto_check.isChecked())
        self.smearing_combo.setEnabled(self.occupations_combo.currentText() == "smearing")
        self.degauss_spin.setEnabled(self.occupations_combo.currentText() == "smearing")
        self.magnetization_spin.setEnabled(self.nspin_check.isChecked())

        if self._cell is None:
            if start_file:
                self._show_start_file(error)
            else:
                if self.structure_panel.source_combo.currentText() in MOLECULE_SOURCES and (
                    self._get_molecule is None or self._get_molecule() is None
                ):
                    error += NO_STRUCTURE_HINT
                self.structure_panel.refresh_summary(error=error)
            self._refresh_workflow_tab(settings, workflow.is_workflow(settings), error)
            self._show_text(f"! {error}")
            self._show_warnings([])
            self.save_button.setEnabled(False)
            return

        if start_file:
            # Not a structure of the panel, which would show it in the 3D view.
            self._show_start_file(f"{len(self._cell.atoms)} atoms, {formula(self._cell)}")
        else:
            self.structure_panel.refresh_summary(self._cell)
        is_workflow = workflow.is_workflow(settings)
        self._refresh_workflow_tab(settings, is_workflow)
        check = self._checked_settings(settings)
        try:
            content = self._content(settings)
        except ValueError as exc:
            self._show_text(f"! Invalid input: {exc}")
            self._show_warnings(writer.validate(self._cell, check))
            self.save_button.setEnabled(False)
            return
        self._show_text(content)
        messages = writer.validate(self._cell, check)
        if is_workflow:
            messages += workflow.warnings(self._cell, settings)
        messages += self._drawn_charge_warnings(settings)
        messages += pseudos.functional_warnings(
            self._pseudo_files, self.pseudo_search_edit.text().strip(), self._input_dft()
        )
        self._show_warnings(messages)
        self.save_button.setEnabled(True)

    def _neb_start_file(self) -> str:
        """The file the reaction path starts from, or "" for the structure of the panel."""
        return self.wf_neb_start_edit.text().strip() if self.wf_neb_box.isChecked() else ""

    def _show_start_file(self, text: str) -> None:
        self.structure_panel.summary_label.setText(
            "The reaction path starts from the file on the Workflow tab, not from this tab.<br>"
            + escape(text)
        )

    def _show_text(self, text: str) -> None:
        """Set the preview; the same text again must not scroll it back to the top."""
        if text != self.preview.toPlainText():
            self.preview.setPlainText(text)

    def event(self, event) -> bool:
        """Coming back from the main window: write the molecule as it is now."""
        handled = super().event(event)
        if (
            event.type() == QEvent.Type.WindowActivate
            and getattr(self, "_last_settings", None) is not None
            and self.isVisible()  # a closed dialog must not draw into the host
        ):
            self.update_preview()
        return handled

    def forget_molecule(self) -> None:
        """Another document is being opened: drop the old molecule, rebuild afterwards.

        The host calls the plugins before it restores the molecule, so the rebuild has
        to wait until it is done.
        """
        self.structure_panel.forget_source_molecule()
        QTimer.singleShot(0, self, self._refresh_after_load)

    def _refresh_after_load(self) -> None:
        if self.isVisible():
            self._last_settings = None  # loading is not an edit
            self.update_preview()

    @staticmethod
    def _checked_settings(settings) -> dict:
        """What validate() should look at: a workflow's optimisation, or else its scf."""
        if workflow.is_workflow(settings):
            optimize = workflow.options(settings)["wf_optimize"]
            return {**settings, "calculation": "scf" if optimize == "None" else optimize}
        return settings

    def _content(self, settings) -> str:
        """The preview text: the input, or every file of the workflow."""
        if workflow.is_workflow(settings):
            return workflow.preview(workflow.build_workflow(self._cell, settings))
        return writer.build_input(self._cell, settings)

    def _refresh_workflow_tab(self, settings, is_workflow: bool, error: str = "") -> None:
        self.calc_combo.setEnabled(not is_workflow)
        self.calc_combo.setToolTip(
            "Set by the Workflow tab while a workflow is chosen." if is_workflow else ""
        )
        self.save_button.setText("Save Workflow..." if is_workflow else "Save Input...")
        neb = self.wf_neb_box.isChecked()
        for check in self._wf_step_checks.values():
            check.setEnabled(not neb)
        self.wf_extra_edit.setEnabled(not neb)
        wants_path = self.wf_bands_check.isChecked() or self.wf_phonon_disp_check.isChecked()
        if self._cell is not None:
            path = kpath.path_for(self._cell)
            tag = "" if path.standard else " (generic; check it)"
            self.wf_path_label.setText(f"{path.lattice}: {path.text()}{tag}")
        else:
            self.wf_path_label.setText("")
        self.wf_path_label.setEnabled(wants_path)
        self.wf_points_spin.setEnabled(wants_path)
        wants_epsilon = self.wf_epsilon_check.isChecked()
        self.wf_factor_spin.setEnabled(
            self.wf_dos_check.isChecked() or self.wf_pdos_check.isChecked() or wants_epsilon
        )
        self.wf_eps_wmax_spin.setEnabled(wants_epsilon)
        self.wf_eps_smear_spin.setEnabled(wants_epsilon)
        for spin in self.wf_qmesh_spins:
            spin.setEnabled(self.wf_phonon_disp_check.isChecked())
        if error:
            self.wf_steps_label.setText(error)
            return
        if not is_workflow:
            self.wf_steps_label.setText("Single run: the input on the Preview tab.")
            return
        try:
            files = workflow.build_workflow(self._cell, settings)
        except ValueError as exc:
            self.wf_steps_label.setText(str(exc))
            return
        script = files[0].content.splitlines()
        steps = [line[1:].rstrip() for line in script if line.startswith("#   ") and ". " in line]
        self.wf_steps_label.setText(
            f"{files[0].name} runs:\n" + "\n".join(steps)
        )

    def _apply_auto_charge(self) -> None:
        if not self.auto_charge_check.isChecked() or self._cell is None:
            return
        # The molecule open in MoleditPy says nothing about a file, so its structure is written
        # neutral rather than keeping whatever the molecule last put in the box.
        if self._cell.source not in MOLECULE_CELLS or self._neb_start_file():
            charge, multiplicity = 0, 1
        else:
            drawn = self._drawn_charge_and_multiplicity()
            if drawn is None:
                return
            charge, multiplicity = drawn
        blocked = self._updating
        self._updating = True
        try:
            self.charge_spin.setValue(float(charge))
            # An open shell needs spin polarisation to be meaningful.
            if multiplicity > 1 and not self.nspin_check.isChecked():
                self.nspin_check.setChecked(True)
                self._nspin_from_molecule = True
            elif multiplicity == 1 and self._nspin_from_molecule:
                self.nspin_check.setChecked(False)
                self._nspin_from_molecule = False
        finally:
            self._updating = blocked

    def _on_nspin_toggled(self, _checked) -> None:
        if not self._updating:
            if self._nspin_from_molecule:
                self.auto_charge_check.setChecked(False)
            self._nspin_from_molecule = False

    def _on_charge_edited(self, _value) -> None:
        if not self._updating:
            self.auto_charge_check.setChecked(False)

    def _drawn_charge_and_multiplicity(self):
        """(charge, multiplicity) of the drawn molecule in the cell, or None."""
        if (
            self._cell is None
            or self._cell.source not in MOLECULE_CELLS
            or self._neb_start_file()
        ):
            return None
        try:
            return self._cell_charge_and_multiplicity()
        except (ValueError, AttributeError, TypeError, IndexError):
            return None

    def _drawn_charge_warnings(self, settings) -> list:
        """What the drawing says and the input does not."""
        drawn = self._drawn_charge_and_multiplicity()
        if drawn is None:
            return []
        charge, multiplicity = drawn
        typed = writer.typed_system(settings)
        hint = "Tick 'Read the charge and spin from the molecule' on the System tab to use it."
        messages = []
        written = typed.get("tot_charge", settings["tot_charge"])
        if charge and "tot_charge" not in typed and abs(written - charge) > 1e-9:
            messages.append(
                f"The drawn structure has the charge {charge:+d}, but tot_charge = {written:g}. {hint}"
            )
        if multiplicity > 1 and not settings["nspin"] and not {"nspin", "noncolin"} & set(typed):
            count = multiplicity - 1
            messages.append(
                f"The drawn structure has {count} unpaired electron{'s' if count > 1 else ''}, but "
                f"the run is not spin polarised. {hint}"
            )
        return messages

    def _cell_charge_and_multiplicity(self):
        """Summed over the atoms of the cell, so that a supercell holds every copy's charge."""
        # Not the host's molecule, which may be the 3D preview of the supercell.
        molecule = self.structure_panel.source_molecule()
        atoms = [molecule.GetAtomWithIdx(atom.source_index) for atom in self._cell.atoms]
        return molecule_charge_and_multiplicity(
            SimpleNamespace(GetNumAtoms=lambda: len(atoms), GetAtomWithIdx=lambda i: atoms[i])
        )

    def _browse_pseudo_folder(self) -> None:  # pragma: no cover - file dialog
        folder = QFileDialog.getExistingDirectory(
            self, "Choose the folder holding your UPF files", self.pseudo_search_edit.text()
        )
        if folder:
            self.pseudo_search_edit.setText(folder)
            self.scan_pseudo_folder()

    def scan_pseudo_folder(self) -> None:
        folder = self.pseudo_search_edit.text().strip()
        if self._cell is None:
            self.pseudo_status_label.setText("Load a structure first.")
            return
        elements = [element for element, _ in writer.sorted_by_species(self._cell)[1]]
        chosen, missing = pseudos.match_elements(
            elements, folder, self.pseudo_pattern_combo.currentText(), self._input_dft()
        )
        self._pseudo_files = chosen
        available = pseudos.scan_folder(folder)
        self._show_pseudo_choices({element: available[element] for element in chosen})
        if not folder:
            self.pseudo_status_label.setText("Choose a folder to scan for UPF files.")
        elif chosen:
            found = ", ".join(f"{element} -> {name}" for element, name in chosen.items())
            note = f"  |  not found: {', '.join(missing)}" if missing else ""
            self.pseudo_status_label.setText(found + note)
        else:
            self.pseudo_status_label.setText(
                f"No UPF file matched {', '.join(elements)} in that folder."
            )
        self.update_preview()

    def _input_dft(self) -> str:
        """The functional pw.x is told to use, or "" when the UPF files decide."""
        name = self.functional_combo.currentText()
        return "" if name == writer.FUNCTIONALS[0] else name

    def _show_pseudo_choices(self, available) -> None:
        """One selector per element with more than one file in the scanned folder."""
        while self.pseudo_choice_form.rowCount():
            self.pseudo_choice_form.removeRow(0)
        self.pseudo_choice_combos = {}
        for element, names in available.items():
            if len(names) < 2:
                continue
            combo = QComboBox()
            combo.addItems(names)
            combo.setCurrentText(self._pseudo_files[element])
            combo.currentTextChanged.connect(
                lambda name, element=element: self._choose_pseudo(element, name)
            )
            self.pseudo_choice_form.addRow(f"{element}:", combo)
            self.pseudo_choice_combos[element] = combo
        self.pseudo_choice_widget.setVisible(bool(self.pseudo_choice_combos))

    def _choose_pseudo(self, element: str, name: str) -> None:
        self._pseudo_files[element] = name
        self._show_pseudo_status()
        self.update_preview()

    def _show_pseudo_status(self) -> None:
        self.pseudo_status_label.setText(
            ", ".join(f"{element} -> {name}" for element, name in self._pseudo_files.items())
        )

    def _on_pattern_changed(self, pattern: str) -> None:
        """Take the files the new pattern names; keep the others."""
        if self._pseudo_files and not self._updating:
            available = pseudos.scan_folder(self.pseudo_search_edit.text().strip())
            for element in self._pseudo_files:
                wanted = writer.pseudo_filename(element, pattern).lower()
                for name in available.get(element, []):
                    if name.lower() == wanted:
                        self._pseudo_files[element] = name
                        if element in self.pseudo_choice_combos:
                            self.pseudo_choice_combos[element].setCurrentText(name)
            self._show_pseudo_status()
        self.update_preview()

    def _pseudo_destination(self) -> str:
        """pseudo_dir as pw.x will see it: relative to the folder of the input."""
        destination = self.pseudo_dir_edit.text().strip() or "./pseudo"
        if os.path.isabs(destination):
            return destination
        if self._saved_path:
            base = os.path.dirname(os.path.abspath(self._saved_path))
        else:
            base = QFileDialog.getExistingDirectory(
                self, f"Folder of the input ({destination} is looked up from there)"
            )
        return os.path.normpath(os.path.join(base, destination)) if base else ""

    def copy_pseudos(self) -> None:
        if not self._pseudo_files:
            QMessageBox.information(
                self,
                "Quantum ESPRESSO Input Generator",
                "Scan a UPF folder first so there is something to copy.",
            )
            return
        source = self.pseudo_search_edit.text().strip()
        if not os.path.isdir(source):
            QMessageBox.critical(self, PLUGIN_NAME, f"Pseudopotential folder not found:\n{source}")
            return
        destination = self._pseudo_destination()
        if not destination:
            return
        try:
            copied = pseudos.copy_into(self._pseudo_files, source, destination)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Quantum ESPRESSO Input Generator", str(exc))
            return
        QMessageBox.information(
            self,
            "Quantum ESPRESSO Input Generator",
            f"Copied {len(copied)} pseudopotential file(s) into\n{os.path.abspath(destination)}",
        )

    def note_kept_settings(self) -> None:
        """The document was replaced and this open dialog keeps what was set for the old one."""
        settings = self.read_settings()
        defaults = {**writer.default_settings(), **workflow.WORKFLOW_DEFAULTS}
        self._settings_kept = any(
            settings[key] != value for key, value in defaults.items() if key in settings
        )

    def _use_default_settings(self, _link: str = "") -> None:
        self.apply_settings({})
        if self.mark_modified is not None:
            self.mark_modified()

    def _show_warnings(self, messages) -> None:
        if self._settings_kept:
            messages = [
                "These settings (prefix, cutoffs, extra cards, ...) were kept from the project "
                "that was open before. <a href='defaults'>Use the defaults</a>",
                *messages,
            ]
        if not messages:
            self.warning_label.setVisible(False)
            self.warning_label.clear()
            return
        items = "".join(f"<li>{message}</li>" for message in messages)
        self.warning_label.setText(f"<b>Check:</b><ul>{items}</ul>")
        self.warning_label.setVisible(True)

    def copy_preview(self) -> None:
        self.update_preview()
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.preview.toPlainText())

    def save_input(self) -> None:
        self._write_input(announce=True)

    def _saved_is_current(self) -> bool:
        """True when the last written file still holds what the dialog would write."""
        if not self._saved_path or not os.path.isfile(self._saved_path) or self._cell is None:
            return False
        try:
            return self._content(self.read_settings()) == self._saved_content
        except ValueError:
            return False

    def submit_to_cluster(self) -> None:
        """Hand the written input (or workflow) to Job Manager. Writes it first when needed."""
        self.update_preview()
        path = self._saved_path if self._saved_is_current() else self._write_input(announce=False)
        if path is None:
            return  # nothing valid to write, or the save was cancelled
        name = os.path.splitext(os.path.basename(path))[0]
        paths = [path] + list(self._saved_extra_paths)
        if path.endswith(".sh") and name.startswith("run_"):
            name = name[len("run_"):] + " workflow"
        if not cluster_link.submit_to_cluster(self.parent(), paths, name=name):
            QMessageBox.warning(
                self,
                PLUGIN_NAME,
                "Job Manager could not accept the file. Check that the plugin is "
                "installed and enabled.",
            )
            return
        self.close()

    def _write_input(self, announce: bool) -> Optional[str]:
        """Ask for a file name and write the input. The path, or None if nothing was written."""
        self.update_preview()  # nothing tells the dialog that the molecule was edited
        if self._cell is None:
            QMessageBox.warning(
                self, "Quantum ESPRESSO Input Generator", "There is no valid structure to write."
            )
            return None
        settings = self.read_settings()
        if workflow.is_workflow(settings):
            return self._write_workflow(settings, announce)
        try:
            content = writer.build_input(self._cell, settings)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Quantum ESPRESSO input", str(exc))
            return None
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save pw.x input",
            writer.suggested_filename(settings),
            "Quantum ESPRESSO input (*.in);;All files (*)",
        )
        if not path:
            return None
        try:
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
        except OSError as exc:
            QMessageBox.critical(
                self, "Quantum ESPRESSO Input Generator", f"Could not write the file:\n{exc}"
            )
            return None
        self._saved_path = path
        self._saved_content = content
        self._saved_extra_paths = []
        self._settings_kept = False
        if announce:
            QMessageBox.information(
                self, "Quantum ESPRESSO Input Generator", f"Wrote\n{os.path.abspath(path)}"
            )
        return path

    def _confirm(self, question: str) -> bool:
        answer = QMessageBox.question(
            self,
            PLUGIN_NAME,
            question,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _write_workflow(self, settings, announce: bool) -> Optional[str]:
        """Write the run script and every input beside it. The script's path, or None."""
        try:
            files = workflow.build_workflow(self._cell, settings)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Quantum ESPRESSO workflow", str(exc))
            return None
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save the workflow script (the inputs are written beside it)",
            files[0].name,
            "Bash script (*.sh);;All files (*)",
        )
        if not path:
            return None
        elements = [element for element, _ in writer.sorted_by_species(self._cell)[1]]
        unscanned = [element for element in elements if element not in self._pseudo_files]
        if settings.get("wf_send_upf") and unscanned and not self._confirm(
            f"No UPF file is chosen for {', '.join(unscanned)}, so none is copied or sent, and "
            "pseudo_dir is './'. Press Scan on the Control tab first, or put the files beside the "
            "inputs yourself.\n\nWrite the workflow anyway?"
        ):
            return None
        folder = os.path.dirname(os.path.abspath(path))
        # The file dialog has asked about the script only.
        changed = [item.name for item in files[1:] if _differs(os.path.join(folder, item.name), item.content)]
        if changed and not self._confirm(
            "These inputs exist already and were changed since, or belong to another run:\n\n"
            + "\n".join(changed)
            + "\n\nOverwrite them?"
        ):
            return None
        written = []
        try:
            for index, item in enumerate(files):
                target = path if index == 0 else os.path.join(folder, item.name)
                with open(target, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(item.content)
                written.append(target)
        except OSError as exc:
            QMessageBox.critical(
                self, "Quantum ESPRESSO Input Generator", f"Could not write the file:\n{exc}"
            )
            return None
        upfs = []
        if settings.get("wf_send_upf") and self._pseudo_files:
            source = self.pseudo_search_edit.text().strip()
            try:
                pseudos.copy_into(self._pseudo_files, source, folder)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(
                    self, "Quantum ESPRESSO Input Generator", f"Could not copy the UPF files:\n{exc}"
                )
            upfs = [
                os.path.join(folder, name)
                for name in self._pseudo_files.values()
                if os.path.isfile(os.path.join(folder, name))
            ]
        self._saved_path = path
        self._saved_content = workflow.preview(files)
        self._saved_extra_paths = written[1:] + upfs
        self._settings_kept = False
        if announce:
            names = "\n".join(os.path.basename(item) for item in written)
            QMessageBox.information(
                self,
                "Quantum ESPRESSO Input Generator",
                f"Wrote {len(written)} files in\n{folder}\n\n{names}\n\n"
                f"Run it there with: bash {os.path.basename(path)}",
            )
        return path


def _differs(path: str, content: str) -> bool:
    """True when a file is there and holds something else."""
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read() != content
    except (OSError, UnicodeDecodeError):
        return True


def _to_float(text):
    """The number typed, or the text itself, which the writer refuses with a message."""
    try:
        return float(str(text).replace("d", "e").replace("D", "e"))
    except (TypeError, ValueError):
        return text
