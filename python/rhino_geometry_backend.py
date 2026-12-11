"""RhinoCommon geometry backend primitives for RibGenerator V0.3-B2."""

from __future__ import annotations

from typing import Mapping, Sequence

import Rhino

from rib import Vector3D
from surface import Point3D


def _point3d(point: Point3D) -> object:
    """Convert one Core point to a RhinoCommon ``Point3d``."""

    try:
        x, y, z = point
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Point3D must contain exactly three coordinates; got {point!r}.") from exc

    try:
        return Rhino.Geometry.Point3d(float(x), float(y), float(z))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Failed to create Rhino Point3d from {point!r}.") from exc


def _vector3d(vector: Vector3D) -> object:
    """Convert one Core vector to a RhinoCommon ``Vector3d``."""

    try:
        x, y, z = vector
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Vector3D must contain exactly three coordinates; got {vector!r}."
        ) from exc

    try:
        return Rhino.Geometry.Vector3d(float(x), float(y), float(z))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Failed to create Rhino Vector3d from {vector!r}.") from exc


class RhinoGeometryBackend:
    """Implement the V0.3-B2 subset of the frozen GeometryBackend protocol."""

    def make_polyline(self, points: Sequence[Point3D]) -> object:
        """Create a valid RhinoCommon polyline curve in the supplied point order."""

        try:
            rhino_points = [_point3d(point) for point in points]
        except TypeError as exc:
            raise ValueError("points must be an ordered collection of Point3D values.") from exc

        if len(rhino_points) < 2:
            raise ValueError("A Rhino polyline requires at least two points.")

        try:
            polyline = Rhino.Geometry.PolylineCurve(rhino_points)
        except Exception as exc:
            raise RuntimeError("RhinoCommon failed to create the polyline curve.") from exc

        if polyline is None or not bool(getattr(polyline, "IsValid", False)):
            raise RuntimeError("RhinoCommon returned an invalid polyline curve.")
        return polyline

    def translate(self, geometry: object, vector: Vector3D) -> object:
        """Translate a duplicate, leaving the supplied Rhino geometry unchanged."""

        geometry_base = getattr(Rhino.Geometry, "GeometryBase", None)
        if geometry_base is None or not isinstance(geometry, geometry_base):
            raise TypeError("geometry must be a Rhino.Geometry.GeometryBase instance.")

        rhino_vector = _vector3d(vector)
        try:
            duplicate = geometry.Duplicate()
        except Exception as exc:
            raise RuntimeError("RhinoCommon failed to duplicate the geometry.") from exc

        if duplicate is None:
            raise RuntimeError("RhinoCommon returned no geometry from Duplicate().")

        try:
            transform = Rhino.Geometry.Transform.Translation(rhino_vector)
            transformed = duplicate.Transform(transform)
        except Exception as exc:
            raise RuntimeError("RhinoCommon failed to translate the geometry copy.") from exc

        if not transformed:
            raise RuntimeError("RhinoCommon rejected the translation transform.")
        return duplicate

    def extrude(self, geometry: object, direction: Vector3D) -> object:
        """Extrude a Curve to a Surface or a Surface to an uncapped Brep."""

        rhino_vector = _vector3d(direction)

        if isinstance(geometry, Rhino.Geometry.Curve):
            try:
                surface = Rhino.Geometry.Surface.CreateExtrusion(
                    geometry, rhino_vector
                )
            except Exception as exc:
                raise RuntimeError(
                    "RhinoCommon failed to extrude the curve."
                ) from exc

            if surface is None:
                raise RuntimeError(
                    "RhinoCommon returned no surface from curve extrusion."
                )
            if not isinstance(surface, Rhino.Geometry.Surface):
                raise RuntimeError(
                    "RhinoCommon curve extrusion returned an unexpected geometry type."
                )
            if not bool(getattr(surface, "IsValid", False)):
                raise RuntimeError(
                    "RhinoCommon curve extrusion returned an invalid surface."
                )
            return surface

        if isinstance(geometry, Rhino.Geometry.Surface):
            try:
                brep = Rhino.Geometry.Brep.CreateFromSurface(geometry)
            except Exception as exc:
                raise RuntimeError(
                    "RhinoCommon failed to convert the surface to a Brep."
                ) from exc

            if brep is None:
                raise RuntimeError(
                    "RhinoCommon returned no Brep from the surface."
                )
            if not isinstance(brep, Rhino.Geometry.Brep):
                raise RuntimeError(
                    "RhinoCommon surface conversion returned an unexpected geometry type."
                )
            if not bool(getattr(brep, "IsValid", False)):
                raise RuntimeError(
                    "RhinoCommon surface conversion returned an invalid Brep."
                )

            faces = brep.Faces
            if int(faces.Count) != 1:
                raise RuntimeError(
                    "Surface extrusion requires conversion to exactly one BrepFace."
                )

            origin = Rhino.Geometry.Point3d(0.0, 0.0, 0.0)
            endpoint = Rhino.Geometry.Point3d(
                rhino_vector.X, rhino_vector.Y, rhino_vector.Z
            )
            try:
                path_curve = Rhino.Geometry.LineCurve(origin, endpoint)
                result = faces[0].CreateExtrusion(path_curve, False)
            except Exception as exc:
                raise RuntimeError(
                    "RhinoCommon failed to extrude the surface face."
                ) from exc

            if result is None:
                raise RuntimeError(
                    "RhinoCommon returned no Brep from surface extrusion."
                )
            if not isinstance(result, Rhino.Geometry.Brep):
                raise RuntimeError(
                    "RhinoCommon surface extrusion returned an unexpected geometry type."
                )
            if not bool(getattr(result, "IsValid", False)):
                raise RuntimeError(
                    "RhinoCommon surface extrusion returned an invalid Brep."
                )
            return result

        raise TypeError(
            "extrude() supports only Rhino.Geometry.Curve or Rhino.Geometry.Surface."
        )

    def inspect(self, geometry: object) -> Mapping[str, object]:
        """Return plain, non-mutating Rhino geometry diagnostics."""

        geometry_base = getattr(Rhino.Geometry, "GeometryBase", None)
        if geometry_base is None or not isinstance(geometry, geometry_base):
            raise TypeError("geometry must be a Rhino.Geometry.GeometryBase instance.")

        bounding_box = geometry.GetBoundingBox(True)
        bounding_box_valid = bool(
            bounding_box is not None
            and getattr(bounding_box, "IsValid", False)
        )
        diagnostics: dict[str, object] = {
            "geometry_type": type(geometry).__name__,
            "valid": bool(getattr(geometry, "IsValid", False)),
            "bounding_box_valid": bounding_box_valid,
            "bounding_box_min": None,
            "bounding_box_max": None,
        }

        if bounding_box_valid:
            diagnostics["bounding_box_min"] = (
                float(bounding_box.Min.X),
                float(bounding_box.Min.Y),
                float(bounding_box.Min.Z),
            )
            diagnostics["bounding_box_max"] = (
                float(bounding_box.Max.X),
                float(bounding_box.Max.Y),
                float(bounding_box.Max.Z),
            )

        if isinstance(geometry, Rhino.Geometry.Brep):
            diagnostics.update(
                face_count=int(geometry.Faces.Count),
                edge_count=int(geometry.Edges.Count),
                is_solid=bool(geometry.IsSolid),
            )

        return diagnostics
