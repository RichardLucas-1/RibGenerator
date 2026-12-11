"""Explicit Rhino document output for generated rib geometry."""

from __future__ import annotations

from typing import Any


ObjectIdNetwork = tuple[list[object], list[object]]


def _is_empty_object_id(object_id: object) -> bool:
    """Recognize Rhino's empty System.Guid without importing RhinoCommon."""

    if object_id is None:
        return True

    empty = getattr(type(object_id), "Empty", None)
    if empty is not None and object_id == empty:
        return True

    return str(object_id) == "00000000-0000-0000-0000-000000000000"


def add_ribs_to_document(
    rib_geometries: tuple[list[Any], list[Any]],
    document: Any,
) -> ObjectIdNetwork:
    """Add U/V rib Breps in family order and request one viewport redraw.

    The caller supplies the document explicitly. If an addition fails, ribs
    added earlier in the sequence remain in the document.
    """

    if document is None:
        raise ValueError("document must not be None.")

    objects = getattr(document, "Objects", None)
    add_brep = getattr(objects, "AddBrep", None)
    views = getattr(document, "Views", None)
    redraw = getattr(views, "Redraw", None)
    if not callable(add_brep) or not callable(redraw):
        raise ValueError(
            "document must provide Objects.AddBrep() and Views.Redraw()."
        )

    try:
        u_geometries, v_geometries = rib_geometries
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "rib_geometries must be a two-family (U, V) geometry network."
        ) from exc

    object_ids: ObjectIdNetwork = ([], [])
    for family, geometries, family_ids in (
        ("U", u_geometries, object_ids[0]),
        ("V", v_geometries, object_ids[1]),
    ):
        for index, geometry in enumerate(geometries):
            try:
                object_id = add_brep(geometry)
            except Exception as exc:
                raise RuntimeError(
                    f"Rhino document failed to add {family} rib {index}."
                ) from exc
            if _is_empty_object_id(object_id):
                raise RuntimeError(
                    f"Rhino document returned an empty object id for "
                    f"{family} rib {index}."
                )
            family_ids.append(object_id)

    redraw()
    return object_ids
