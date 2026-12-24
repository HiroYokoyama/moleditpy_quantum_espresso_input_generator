"""Quantum ESPRESSO (pw.x) Input Generator plugin for MoleditPy."""

import logging
import os
from .writer import default_settings
from .workflow import WORKFLOW_DEFAULTS

PLUGIN_NAME = "Quantum ESPRESSO Input Generator"
PLUGIN_VERSION = "0.20.0"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Generate Quantum ESPRESSO pw.x inputs from the current molecule "
    "(in a vacuum box) or from a CIF crystal structure, with supercells, "
    "k-point meshes and pseudopotential filename patterns, and multi-step "
    "workflows (relax, bands, DOS, PDOS, phonons) run by one script."
)
PLUGIN_CATEGORY = "Export"
PLUGIN_TAGS = ["DFT", "Generator"]
PLUGIN_DEPENDENCIES = ["numpy", "pyvista", "rdkit"]
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"

SETTINGS_FILE = os.path.join(os.path.dirname(__file__), "settings.json")
WINDOW_ID = "qe_input_generator_dialog"

# The dialog reads the plugin metadata when it is imported.
from . import main_dialog
from .structure_panel import find_cif_viewer_widget

_context = None
_dialog_opened = False  # or settings were loaded: there is something to save


def get_default_settings():
    settings = default_settings()
    settings.update({key: list(value) if isinstance(value, list) else value for key, value in WORKFLOW_DEFAULTS.items()})
    return settings


current_settings = get_default_settings()


def _open_dialog(mw):
    """Open the dialog."""
    global _dialog_opened

    if _context is not None:
        mw = _context.get_main_window()

    if _context is not None:
        existing = _context.get_window(WINDOW_ID)
        if existing is not None and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return

    def _get_molecule():
        try:
            if _context is not None:
                return _context.current_molecule
        except Exception as exc:  # pragma: no cover - host API guard
            logging.warning("%s: could not read the molecule: %s", PLUGIN_NAME, exc)
        return getattr(mw, "current_mol", None)

    def _mark_modified():
        if _context is not None:
            try:
                _context.mark_project_modified()
            except Exception:  # pragma: no cover - host API guard
                pass

    def _get_cif_viewer():
        return find_cif_viewer_widget(mw)

    _dialog_opened = True
    dlg = main_dialog.QeInputDialog(
        parent=mw,
        persistent_settings=current_settings,
        get_molecule=_get_molecule,
        mark_modified=_mark_modified,
        get_cif_viewer=_get_cif_viewer,
        context=_context,
    )
    if _context is not None:
        _context.register_window(WINDOW_ID, dlg)
    dlg.show()



def run(main_window):
    """Entry point for the host's automatic Plugins-menu item (manual 7.1).

    Safe alongside the entry registered in initialize(): that one goes to
    the Export menu, while a module exposing ``run`` is listed under Plugins, so the
    two do not collide.
    """
    _open_dialog(main_window)

def initialize(context):
    global _context
    _context = context

    def show_dialog():
        _open_dialog(context.get_main_window())

    context.add_export_action("Quantum ESPRESSO Input (pw.x)...", show_dialog)

    def save_state():
        if not _dialog_opened:
            return {}
        return {"settings": dict(current_settings)}

    def load_state(data):
        global _dialog_opened
        if not isinstance(data, dict):
            return
        saved = data.get("settings")
        if isinstance(saved, dict):
            # From the defaults: a key an older project lacks must not keep the value
            # of the project opened before.
            current_settings.clear()
            # Such an older project wrote the charge it shows.
            current_settings.update({**get_default_settings(), "auto_charge": False, **saved})
            _dialog_opened = True
            dlg = context.get_window(WINDOW_ID)
            if dlg is not None:
                try:
                    # A closed dialog stays registered. It must not draw its old
                    # molecule into the project being opened.
                    if dlg.isVisible():
                        dlg.forget_molecule()
                        dlg.apply_settings(current_settings)
                except Exception as exc:  # pragma: no cover - host API guard
                    logging.warning("%s: could not apply loaded state: %s", PLUGIN_NAME, exc)

    def handle_reset():
        global _dialog_opened
        dlg = context.get_window(WINDOW_ID)
        if dlg is not None and dlg.isVisible():
            # An open dialog keeps its settings: the user may still be editing.
            # The molecule belonged to the document that was closed.
            try:
                dlg.forget_molecule()
                dlg.note_kept_settings()
            except Exception as exc:  # pragma: no cover - host API guard
                logging.warning("%s: could not reset the dialog: %s", PLUGIN_NAME, exc)
            return
        current_settings.clear()
        current_settings.update(get_default_settings())
        _dialog_opened = False

    context.register_save_handler(save_state)
    context.register_load_handler(load_state)
    context.register_document_reset_handler(handle_reset)
