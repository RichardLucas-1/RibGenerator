# RibGenerator

RibGenerator is a research tool for generating parametric stiffening ribs on planar and curved geometry. It runs in Rhino 8 and Grasshopper on Windows. It can build solid ribs from STEP parts, generate rib midsurfaces for shell models, and export geometry for finite-element analysis.

## Requirements

| Software | Use |
| --- | --- |
| Rhino 8 for Windows, including Grasshopper and Rhino's Python 3 runtime | Open the Grasshopper definition, generate ribs, and export geometry |
| Abaqus | Optional modal, static, and buckling analysis |
| ANSYS 2024 R2 | Optional honeycomb panel analysis in Workbench and Mechanical |
| CPython with pytest, NumPy, and Matplotlib | Optional development tests and plots |

## Quick start in Grasshopper

1. Clone or download this repository. Keep the `grasshopper`, `experiments`, and `python` directories together under the repository root.
2. Start Rhino and run `Grasshopper`. Open [`grasshopper/RibGenerator_Main.gh`](grasshopper/RibGenerator_Main.gh).
3. In **Group 5 — 3D Solid Ribs** (`3D 实体筋`), select your STEP file and click **Load Part** (`加载零件`). Pick the face to reinforce.
4. Enter the rib width, height, spacing, and direction. Click **Generate Solid Ribs** (`生成实体筋`).
5. In the status panel, check for a single solid (`单一实体=True`) and zero naked edges (`裸边 0`). Click **Export STEP** (`导出 STEP`) to save the result.

Groups 1–4 cover midsurface workflows. Group 6 builds honeycomb sandwich panels. The [Grasshopper guide](grasshopper/MAIN_GH_GUIDE.md) documents the Chinese interface labels and additional controls.

## Open the Rhino window directly

In Rhino's command line, run the following command with your own repository path.

```text
_-ScriptEditor _Run "D:\RibGenerator\experiments\rhino_open_part_ribs_window.py"
```

The window provides separate tabs for solid ribs, midsurfaces, and honeycomb panels. Run [`tools/rhino/install_window_alias.py`](tools/rhino/install_window_alias.py) once inside Rhino if you want to open the window with the `RibWindow` command.

## Optional CAE tools

- **Abaqus** is discovered through `PATH` or `RIBGEN_ABAQUS`. Set `RIBGEN_ABAQUS` to the full path of `abaqus.bat` on Windows if the launcher cannot find it.
- **ANSYS 2024 R2** is discovered through `AWP_ROOT242` or `RIBGEN_ANSYS`. Set `RIBGEN_ANSYS` to the `v242` installation directory if needed.
- Restart Rhino after changing environment variables. If Grasshopper cannot locate the source tree, open the definition from its original `grasshopper` directory or set `RIBGEN_ROOT` to the repository root.

The default materials, loads, and constraints are research examples. Set them for your own analysis and check the resulting geometry and mesh before using solver results.

## Run tests and inspect sweep inputs

Run these commands from the repository root in a regular CPython environment. These checks do not launch Rhino, Abaqus, or ANSYS.

```powershell
python -m pip install pytest numpy matplotlib
python -m pytest -q
python -m experiments.honeycomb_curvature_sweep experiments/honeycomb_sweeps/curvature_h10.json --list
python -m experiments.honeycomb_curvature_sweep experiments/honeycomb_sweeps/curvature_wall06.json --list
```

The two presets vary the honeycomb core height (10 mm) and wall thickness (0.6 mm) independently. Each lists 24 cases.

## Repository layout

| Path | Contents |
| --- | --- |
| [`python/`](python/) | Geometry and path contracts, the core implementation, and Rhino adapters |
| [`experiments/`](experiments/) | Rib generation, desktop windows, honeycomb geometry, analysis scripts, and case configurations |
| [`grasshopper/`](grasshopper/) | Main Grasshopper definition and component source |
| [`examples/`](examples/) and [`tools/`](tools/) | Example scripts and developer tools |
| [`tests/`](tests/) | CPython tests that run from this source snapshot |

Bring your own STEP model for the Quick Start. Historical experiments may need CAD inputs or solver outputs from the development workspace. The existing end-user packaging utility also expects its original STEP sample to be supplied locally.

[Source manifest](SOURCE_MANIFEST.json) records the imported files and their SHA-256 hashes.
