# RibGenerator

RibGenerator is a Python and Rhino 8 toolkit for generating stiffening ribs on planar and curved geometry. It includes a flat U/V rib generator, solid rib geometry for Brep faces, and geometry utilities for honeycomb cell layouts.

## Geometry examples

![Curved gray panel with an orange rib grid and a straight blue rib](docs/images/wave-panel-ribs.png)

*Solid rib grid on a synthetic wave-shaped panel. The blue rib has a straight top and crosses the regular ribs.*

| Elliptical lightening holes | Hexagonal honeycomb core |
| --- | --- |
| ![Flat plate with intersecting ribs and elliptical holes](docs/images/elliptical-lightening-holes.png) | ![Hexagonal cell walls on a rectangular lower face sheet](docs/images/hexagonal-honeycomb.png) |
| The holes are distributed along the rib webs of a flat plate. | The upper face sheet is hidden to show the cell walls. |

## Quick start in Grasshopper

1. Clone or download this repository. Open **Rhino 8** and start Grasshopper.
2. Save a new Grasshopper definition inside the downloaded repository. Add a **Python 3 Script** component.
3. Paste the contents of [`grasshopper/rib_generator_component.py`](grasshopper/rib_generator_component.py) into the component.
4. Configure the following inputs with **Item Access**. The input surface should be planar and parallel to World XY.

   | Input | Type hint | Example |
   | --- | --- | --- |
   | `surface` | Surface | A planar rectangular surface |
   | `u_count` | Integer | 3 |
   | `v_count` | Integer | 4 |
   | `rib_width` | Number | 2.0 |
   | `rib_height` | Number | 5.0 |

5. Rename the geometry outputs to `u_ribs` and `v_ribs`. Connect the surface and input values. Grasshopper previews the rib Breps. Use the component's **Bake** command if you want to add the output to the Rhino document.

## Generate solid ribs on a Brep face

Run this example in Rhino 8's Python 3 ScriptEditor. Replace the repository path, select a closed polysurface, and enter the zero-based Brep face index. Use a millimetre Rhino document for these sample dimensions.

~~~python
import sys

import Rhino
import rhinoscriptsyntax as rs
import scriptcontext as sc

sys.path.insert(0, r"D:\RibGenerator")

from experiments.part_ribs import RibSpec
from experiments.part_ribs_curved import build_any


def main():
    object_id = rs.GetObject("Select a closed polysurface", rs.filter.polysurface)
    if object_id is None:
        return
    part = rs.coercebrep(object_id)
    if part is None or not part.IsSolid:
        raise ValueError("Select a closed solid Brep.")
    face_index = rs.GetInteger("Face index (zero-based)", 0, 0, part.Faces.Count - 1)
    if face_index is None:
        return
    spec = RibSpec(width=2.0, height=5.0, spacing=25.0)
    reinforced_brep, report, rib_solids = build_any(Rhino, part, face_index, spec)
    sc.doc.Objects.AddBrep(reinforced_brep)
    sc.doc.Views.Redraw()
    print(f"Generated {len(rib_solids)} rib solids.")
    print(report)


main()
~~~

Rhino adds the reinforced Brep alongside the original. Select the new object and use Rhino's **Export** command if you need a STEP file.

## Run the Python tests

From the repository root, run:

```powershell
python -m pip install pytest
python -m pytest -q
```

The included tests exercise the shared geometry and data contracts in CPython. Rhino geometry operations require a Rhino 8 session.

## Repository layout

| Path | Contents |
| --- | --- |
| [`python/`](python/) | Geometry contracts, surface sampling, local frames, rib paths, and Rhino adapters |
| [`experiments/`](experiments/) | General-purpose solid rib and honeycomb cell geometry |
| [`grasshopper/`](grasshopper/) | The flat rib generator's Python 3 component |
| [`tests/`](tests/) | Standalone CPython tests |

This public snapshot contains general-purpose geometry code. It excludes vendor-specific modules, internal study cases, solver runs, and validation records. [Source manifest](SOURCE_MANIFEST.json)

