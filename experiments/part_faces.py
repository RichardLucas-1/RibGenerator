"""Real-part input for 3D ribs: read a STEP part, keep its solid, describe its faces.

Unlike gh_file_surface.read_file (which copies single faces), the parent Brep is
kept so ribs can later be united with the actual part. STEP is read with Rhino's
standard JoinSurfaces=True so a MANIFOLD_SOLID_BREP arrives as the closed solid
it describes; no repair or healing is performed, a non-solid part is reported.
"""
from dataclasses import dataclass, field
from pathlib import Path

PLANE_TOL = 1e-6  # mm, planarity test of a face's underlying surface


@dataclass(frozen=True)
class Part:
    path: str
    breps: tuple
    faces: tuple   # (brep_index, face_index, info dict) sorted by area, largest first
    details: dict = field(default_factory=dict)


def read_part(rt, path):
    doc = rt.RhinoDoc.CreateHeadless(None)
    if doc is None:
        raise RuntimeError('无法创建独立读取文档')
    try:
        doc.ModelUnitSystem = rt.UnitSystem.Millimeters
        options = rt.FileIO.FileStpReadOptions()
        options.JoinSurfaces = True
        if not rt.FileIO.FileStp.Read(str(path), doc, options):
            raise RuntimeError('Rhino 未能读取 STEP 文件：' + str(path))
        breps, seen = [], []

        def collect(geometry, xform):
            seen.append(type(geometry).__name__)
            if isinstance(geometry, rt.Geometry.Extrusion):
                geometry = geometry.ToBrep()
            if isinstance(geometry, rt.Geometry.Brep):
                copy = geometry.DuplicateBrep()
                if xform is not None and not copy.Transform(xform):
                    raise RuntimeError('块实例变换失败')
                breps.append(copy)

        def expand(definition, xform, depth=0):
            # A product structure can nest blocks (assembly -> sub-assembly -> part): follow every level,
            # composing the instance transforms.
            if depth > 32:
                raise RuntimeError('块嵌套层数过多')
            for inner in definition.GetObjects():
                if isinstance(inner, rt.DocObjects.InstanceObject):
                    expand(inner.InstanceDefinition, xform * inner.InstanceXform, depth + 1)
                else:
                    collect(inner.Geometry, xform)

        for obj in doc.Objects:
            if isinstance(obj, rt.DocObjects.InstanceObject):
                # CATIA product structure arrives as a block instance: use its definition geometry.
                expand(obj.InstanceDefinition, obj.InstanceXform)
            else:
                collect(obj.Geometry, None)
        if not breps:
            raise ValueError('文件里没有 Brep 几何；读到的对象类型：' + str(seen))
    finally:
        doc.Dispose()
    faces = []
    for bi, brep in enumerate(breps):
        for face in brep.Faces:
            faces.append((bi, face.FaceIndex, describe(rt, face)))
    faces.sort(key=lambda row: -row[2]['area_mm2'])
    details = dict(brep_count=len(breps), solids=[bool(b.IsSolid) for b in breps],
        valid=[bool(b.IsValid) for b in breps], face_count=len(faces),
        volume_mm3=[(rt.Geometry.VolumeMassProperties.Compute(b).Volume if b.IsSolid else None) for b in breps])
    return Part(str(path), tuple(breps), tuple(faces), details)


def describe(rt, face):
    s = face.UnderlyingSurface()
    single = face.DuplicateFace(False)
    mass = rt.Geometry.AreaMassProperties.Compute(single)
    box = single.GetBoundingBox(True)
    centroid = mass.Centroid if mass is not None else box.Center
    area_value = mass.Area if mass is not None else single.GetArea()
    ok, u, v = face.ClosestPoint(centroid)
    normal = face.NormalAt(u, v)
    planar, plane = s.TryGetPlane(PLANE_TOL)
    kind = 'PLANE' if planar else type(s).__name__
    if not planar:
        cyl_ok, _ = s.TryGetCylinder(1e-6) if hasattr(s, 'TryGetCylinder') else (False, None)
        kind = 'CYLINDER' if cyl_ok else kind
    inner = sum(1 for l in face.Loops if l.LoopType == rt.Geometry.BrepLoopType.Inner)
    return dict(kind=kind, area_mm2=area_value, centroid=[centroid.X, centroid.Y, centroid.Z],
        normal=[normal.X, normal.Y, normal.Z], trimmed=not face.IsSurface, inner_loops=inner,
        bbox_size=[box.Max.X - box.Min.X, box.Max.Y - box.Min.Y, box.Max.Z - box.Min.Z],
        reversed=bool(face.OrientationIsReversed))


def summary(part, top=10):
    rows = []
    for rank, (bi, fi, info) in enumerate(part.faces[:top]):
        rows.append(dict(rank=rank, brep=bi, face=fi, kind=info['kind'], area_mm2=round(info['area_mm2'], 2),
            holes=info['inner_loops'], trimmed=info['trimmed'], normal=[round(x, 4) for x in info['normal']],
            size=[round(x, 2) for x in info['bbox_size']]))
    kinds = {}
    for _, _, info in part.faces:
        kinds[info['kind']] = kinds.get(info['kind'], 0) + 1
    return dict(file=Path(part.path).name, **part.details, kinds=kinds, largest_faces=rows)
