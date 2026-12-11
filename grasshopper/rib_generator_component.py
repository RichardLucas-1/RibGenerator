"""Grasshopper Python 3 host adapter for the flat RibGenerator pipeline.

Configure the component with these Item Access inputs:

``surface`` (Surface), ``u_count`` (Integer), ``v_count`` (Integer),
``rib_width`` (Number), and ``rib_height`` (Number).

Configure two outputs named ``u_ribs`` and ``v_ribs``. Grasshopper previews
the returned Rhino Breps directly; this script deliberately does not bake
geometry into the active Rhino document.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _find_project_root(path: object) -> Path | None:
    """Find the nearest ancestor containing RibGenerator's Python package."""

    for candidate in Path(path).resolve().parents:
        if (candidate / "python").is_dir():
            return candidate
    return None


def _locate_project_root() -> Path:
    """Locate the repository from a synced script or the saved GH document."""

    script_path = globals().get("__file__")
    if script_path and not str(script_path).lower().startswith("rhinocode:"):
        candidate = _find_project_root(script_path)
        if candidate is not None:
            return candidate

    try:
        import Grasshopper

        document_path = Grasshopper.Instances.ActiveCanvas.Document.FilePath
    except (AttributeError, ImportError) as exc:
        raise RuntimeError(
            "RibGenerator project root could not be located from this script."
        ) from exc

    if document_path:
        candidate = _find_project_root(document_path)
        if candidate is not None:
            return candidate
    raise RuntimeError(
        "Save the Grasshopper definition somewhere inside the RibGenerator repository."
    )


PROJECT_ROOT = _locate_project_root()
PYTHON_DIR = PROJECT_ROOT / "python"
if not PYTHON_DIR.is_dir():
    raise RuntimeError(
        "RibGenerator python directory was not found next to the "
        "Grasshopper component script."
    )
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from main import generate_ribs


u_ribs, v_ribs = generate_ribs(
    surface=surface,
    u_count=u_count,
    v_count=v_count,
    rib_width=rib_width,
    rib_height=rib_height,
)
