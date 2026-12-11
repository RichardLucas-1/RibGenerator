"""Build stiffener layouts with separate parameters per region."""

from dataclasses import dataclass, replace
import math

from experiments import part_ribs, part_ribs_curved, part_ribs_paths
from experiments.part_ribs import CAD_TOL, RibError, need

JOINS = {0: 'FRAME', 1: 'EXTEND'}


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True)
class ZoneSpec:
    angle: float = 45.
    spacing: float = 20.
    grid: bool = True
    join: int = 0
    each: tuple = ()
    width: float = 0.
    height: float = 0.

    def __post_init__(self):
        for name in ('angle', 'spacing'):
            need(finite(getattr(self, name)), '分区' + name + ' 必须是有限数值')
        need(self.spacing > 0, '分区筋间距必须为正')
        for name, what in (('width', '筋厚'), ('height', '筋高')):
            need(finite(getattr(self, name)) and getattr(self, name) >= 0, '分区{}须为 ≥ 0 的有限数值（0 表示与主筋相同）'.format(what))
        if isinstance(self.each, tuple):
            object.__setattr__(self, 'each', tuple(tuple(i) + (None, None) if isinstance(i, tuple) and len(i) == 4 else i
                                                   for i in self.each))
        need(isinstance(self.grid, bool), '分区网格必须是布尔值')
        need(self.join in JOINS and not isinstance(self.join, bool), '分区连接方式须为 0（边框筋）/ 1（延伸到主筋）')
        need(isinstance(self.each, tuple), '分区单独设置须为元组')
        seen = set()
        for item in self.each:
            need(isinstance(item, tuple) and len(item) == 6, '分区单独设置每项须为（分区编号, 方向角, 间距, 网格, 筋厚, 筋高）')
            no, angle, spacing, grid, width, height = item
            need(isinstance(no, int) and not isinstance(no, bool) and no >= 1, '分区编号须为 ≥ 1 的整数')
            need(no not in seen, '分区单独设置中第 {} 个分区重复'.format(no))
            seen.add(no)
            need(angle is None or finite(angle), '第 {} 个分区的方向角必须是有限数值'.format(no))
            need(spacing is None or finite(spacing) and spacing > 0, '第 {} 个分区的筋间距必须为正'.format(no))
            need(grid is None or isinstance(grid, bool), '第 {} 个分区的网格设置须为布尔值'.format(no))
            for v, what in ((width, '筋厚'), (height, '筋高')):
                need(v is None or finite(v) and v > 0, '第 {} 个分区的{}必须为正'.format(no, what))
            need(any(v is not None for v in item[1:]), '第 {} 个分区的单独设置是空的'.format(no))

    def zone(self, no):
        for k, angle, spacing, grid, width, height in self.each:
            if k == no:
                return (float(self.angle if angle is None else angle), float(self.spacing if spacing is None else spacing),
                        self.grid if grid is None else grid, True)
        return float(self.angle), float(self.spacing), self.grid, False

    def size(self, no, width, height):
        w, h = self.width or width, self.height or height
        for k, angle, spacing, grid, ow, oh in self.each:
            if k == no:
                w, h = ow or w, oh or h
        return float(w), float(h)

    def sized(self, no, spec):
        w, h = self.size(no, spec.width, spec.height)
        return spec if (w, h) == (spec.width, spec.height) else replace(spec, width=w, height=h)

    def own_heights(self):
        out = [(None, self.height)] if self.height else []
        return out + [(k, oh) for k, angle, spacing, grid, ow, oh in self.each if oh]

    def check_count(self, n):
        missing = sorted(item[0] for item in self.each if item[0] > n)
        need(not missing, '分区单独设置中的分区 {} 不存在（只有 {} 个分区，编号见视图标签“区1”“区2”…）'.format(
            '、'.join(str(k) for k in missing), n))


GRID_WORDS = {'网格': True, '双向': True, '两向': True, '单向': False, '一向': False}
NAMED = (('angle', ('方向角', '角度', '方向', '角')), ('spacing', ('间距', '筋距')), ('width', ('筋厚', '厚度', '筋宽', '厚', '宽')),
         ('height', ('筋高', '高度', '高')))
WHAT = dict(angle='方向角', spacing='间距', width='筋厚', height='筋高')
ORDER = ('angle', 'spacing', 'width', 'height')
TIMES = ('×', 'x', 'X', '*')


def size_pair(tok):
    for t in TIMES:
        if t in tok:
            a, _, b = tok.partition(t)
            try:
                return float(a), float(b)
            except ValueError:
                return None
    return None


def parse_zone_settings(text):
    if text is None or not str(text).strip():
        return ()
    t = str(text)
    for a, b in (('；', ';'), ('\r', ';'), ('\n', ';'), ('：', ':'), ('～', '-'), ('~', '-'), ('，', ','), ('、', ','),
                 ('＝', '='), ('°', ' '), ('度', ' ')):
        t = t.replace(a, b)
    out, seen = [], set()
    for entry in (e.strip() for e in t.split(';')):
        if not entry:
            continue
        need(':' in entry, '分区单独设置“{}”应写成 分区编号: 方向角, 间距, 单向/网格, 厚 筋厚, 高 筋高（如 2: 30, 12, 单向, 厚 6）'.format(entry))
        head, body = entry.split(':', 1)
        nos = part_ribs.parse_numbers(head, '分区编号')
        need(nos, '分区单独设置“{}”缺少分区编号'.format(entry))
        values = dict(angle=None, spacing=None, grid=None, width=None, height=None)
        order = list(ORDER)
        key = None
        for tok in body.replace(',', ' ').replace('=', ' ').replace('mm', ' ').replace('MM', ' ').split():
            pair = size_pair(tok)
            if pair is not None:
                need(key is None, '分区单独设置“{}”的{}后面缺少数值'.format(entry, WHAT.get(key)))
                for k, v in zip(('width', 'height'), pair):
                    need(values[k] is None, '分区单独设置“{}”的{}写了两次'.format(entry, WHAT[k]))
                    values[k] = v
                order = []
                continue
            if tok in GRID_WORDS:
                need(key is None, '分区单独设置“{}”的{}后面缺少数值'.format(entry, WHAT.get(key)))
                need(values['grid'] is None, '分区单独设置“{}”的网格写了两次'.format(entry))
                values['grid'] = GRID_WORDS[tok]
                continue
            named = next(((k, tok[len(w):]) for k, ws in NAMED for w in ws if tok.startswith(w)), None)
            if named is not None:
                need(key is None, '分区单独设置“{}”的{}后面缺少数值'.format(entry, WHAT.get(key)))
                key, tok = named
                if not tok:
                    continue
            if tok == '-' and key is None:
                need(order, '分区单独设置“{}”的数值太多（依次只有方向角、间距、筋厚、筋高四个）'.format(entry))
                order.pop(0)
                continue
            try:
                v = float(tok)
            except ValueError:
                raise RibError('分区单独设置“{}”中的“{}”无法识别（可写数字、方向角、间距、厚、高、6×8、单向、网格）'.format(entry, tok))
            need(math.isfinite(v), '分区单独设置“{}”中的“{}”不是有限数值'.format(entry, tok))
            if key is None:
                need(order, '分区单独设置“{}”的数值太多（依次只有方向角、间距、筋厚、筋高四个）'.format(entry))
                key = order[0]
            need(values[key] is None, '分区单独设置“{}”的{}写了两次'.format(entry, WHAT[key]))
            values[key] = v
            if key in order:
                order = order[order.index(key) + 1:]
            key = None
        need(key is None, '分区单独设置“{}”的{}后面缺少数值'.format(entry, WHAT.get(key)))
        for k in ('spacing', 'width', 'height'):
            need(values[k] is None or values[k] > 0, '分区单独设置“{}”的{}必须为正'.format(entry, WHAT[k]))
        need(any(v is not None for v in values.values()), '分区单独设置“{}”没有写任何设置'.format(entry))
        for no in nos:
            need(no not in seen, '分区单独设置中第 {} 个分区写了两次'.format(no))
            seen.add(no)
            out.append((no, values['angle'], values['spacing'], values['grid'], values['width'], values['height']))
    return tuple(sorted(out))


def zone_offsets(lo, hi, spacing):
    need(spacing > 0, '分区筋间距必须为正')
    k0, k1 = int(math.ceil(lo / spacing)), int(math.floor(hi / spacing))
    return [k * spacing for k in range(k0, k1 + 1) if lo + 1e-9 < k * spacing < hi - 1e-9]


def nearest_beyond(ts, a, b, eps=1e-6):
    below = [t for t in ts if t < a - eps]
    above = [t for t in ts if t > b + eps]
    return (max(below) if below else None, min(above) if above else None)



def zone_lines(rt, region, plane, frame, angle, spacing, grid):
    from experiments.part_ribs_regions import inside_stretches
    amp = rt.Geometry.AreaMassProperties.Compute(region)
    c = plane.ClosestPoint(amp.Centroid)
    reach = 2 * region.GetBoundingBox(True).Diagonal.Length + 10.
    out = []
    for fam, turn in (('Z', 0.), ('Y', 90.))[:2 if grid else 1]:
        f = rt.Geometry.Plane(c, frame.XAxis, frame.YAxis)
        f.Rotate(math.radians(angle + turn), f.ZAxis)
        ts = []
        for i in range(400):
            ok, s, t = f.ClosestParameter(region.PointAt(region.Domain.ParameterAt(i / 400.)))
            ts.append(t)
        for v in zone_offsets(min(ts), max(ts), spacing):
            o = f.Origin + f.YAxis * v
            for a, b in inside_stretches(rt, plane, [region], o, f.XAxis, reach):
                out.append((fam, o, rt.Geometry.Vector3d(f.XAxis), a, b))
    return out


def main_segments(rt, report):
    p = lambda xyz: rt.Geometry.Point3d(*xyz)
    return [rt.Geometry.Line(p(r['start']), p(r['end'])) for r in report['ribs']]


def extended(rt, o, along, a, b, targets, reach):
    line = rt.Geometry.Line(o + along * (a - reach), o + along * (b + reach))
    hits = []
    for m, kind in targets:
        ok, ta, tb = rt.Geometry.Intersect.Intersection.LineLine(line, m, CAD_TOL, True)
        if ok and line.PointAt(ta).DistanceTo(m.PointAt(tb)) < CAD_TOL:
            hits.append(((line.PointAt(ta) - o) * along, kind))
    lo, hi = nearest_beyond([t for t, _ in hits], a, b)
    kind = lambda t: None if t is None else min(hits, key=lambda h: abs(h[0] - t))[1]
    return (lo if lo is not None else a - reach, hi if hi is not None else b + reach, kind(lo), kind(hi))


def frame_solid(rt, part, plane, region, spec, name):
    outer = inner = None
    for d in (spec.width / 2, -spec.width / 2):
        off = region.Offset(plane, d, CAD_TOL, rt.Geometry.CurveOffsetCornerStyle.Sharp)
        need(off is not None and len(off) == 1 and off[0].IsClosed, name + '：边框筋轮廓偏移失败（分区太小或拐角太急）')
        if off[0].Contains(region.PointAtStart, plane, CAD_TOL) == rt.Geometry.PointContainment.Inside:
            outer = off[0]
        else:
            inner = off[0]
    need(outer is not None and inner is not None, name + '：边框筋内外轮廓无法确定')
    band = rt.Geometry.Brep.CreatePlanarBreps([outer, inner], CAD_TOL)
    need(band is not None and len(band) == 1 and band[0].Faces.Count == 1, name + '：边框筋截面构造失败')
    n = plane.ZAxis
    bad = 0
    for i in range(48):
        t = region.Domain.ParameterAt((i + .5) / 48.)
        p = region.PointAt(t)
        side = rt.Geometry.Vector3d.CrossProduct(n, region.TangentAt(t))
        side.Unitize()
        for j in (-.45, .45):
            bad += not part_ribs.inside(rt, part, p + side * (spec.width * j) - n * (spec.embed / 2))
    need(not bad, name + '：边框筋有 {} 处悬空（分区须画在所选面内、不跨孔）'.format(bad))
    b = band[0]
    b.Translate(n * -spec.embed)
    o = b.GetBoundingBox(True).Center
    solid = b.Faces[0].CreateExtrusion(rt.Geometry.LineCurve(o, o + n * (spec.embed + spec.height)), True)
    need(solid is not None and solid.IsValid and solid.IsSolid, name + '：边框筋实体构造失败')
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    return solid


def check_spacing(zspec, n, width):
    for no in range(1, n + 1):
        spacing, w = zspec.zone(no)[1], zspec.size(no, width, 1.)[0]
        need(spacing >= w - 1e-9, '第 {} 个分区：筋间距 {:g} mm 小于筋厚 {:g} mm，相邻分区筋会重叠；请加大间距或减小筋厚'.format(
            no, spacing, w))


def zone_sizes(zspec, n, width, height, limit=None):
    if limit is not None:
        high = [(k, h) for k, h in zspec.own_heights() if h > limit + 1e-9 and (k is None or k <= n)]
        need(not high, '“筋高不超过外壁”已打开：{} 超过外壁限高 {:.2f} mm'.format(
            '、'.join(('分区默认筋高 {:g} mm' if k is None else '第 ' + str(k) + ' 个分区筋高 {:g} mm').format(h) for k, h in high), limit))
    out = []
    for no in range(1, n + 1):
        w, h = zspec.size(no, width, height)
        out.append((w, h, (w, h) != (float(width), float(height))))
    return out


def layout(rt, part, face_index, spec, zones, zspec):
    need(zones, '没有分区曲线')
    need(not spec.double_sided, '分区布局暂不能与双面同时使用')
    zspec.check_count(len(zones))
    check_spacing(zspec, len(zones), spec.width)
    face, frame = part_ribs_paths.face_plane(rt, part, face_index)
    plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
    regs = part_ribs.keepout_curves(rt, zones, plane, '分区')
    used = part_ribs_curved.resolved_angle(rt, part, face_index, spec)[0].angle
    stretches, rows = [], []
    for k, reg in enumerate(regs):
        angle, spacing, grid, own = zspec.zone(k + 1)
        lines = zone_lines(rt, reg, plane, frame, used + angle, spacing, grid)
        need(lines, '第 {} 个分区内没有可以布的筋（分区太小或间距 {:g} mm 太大）'.format(k + 1, spacing))
        stretches += [(k, s) for s in lines]
        rows.append(dict(zone=k + 1, angle_deg=used + angle, spacing_mm=spacing, grid=grid, own=own, lines=len(lines)))
    stops = [rt.Geometry.Line(o + along * a, o + along * b) for k, (fam, o, along, a, b) in stretches] if zspec.join == 1 else []
    return plane, frame, regs, stretches, stops, rows


def zone_curves(rt, plane, regs, stretches, report, zspec):
    mains = [(m, 'MAIN') for m in main_segments(rt, report)] if zspec.join == 1 else []
    inside = [(k, rt.Geometry.Line(o + along * a, o + along * b)) for k, (fam, o, along, a, b) in stretches]
    reach = 2 * sum(r.GetBoundingBox(True).Diagonal.Length for r in regs) + 1e4
    curves, labels, joined = [], [], []
    for k, (fam, o, along, a, b) in stretches:
        if zspec.join == 1:
            a, b, ja, jb = extended(rt, o, along, a, b, mains + [(m, 'ZONE') for j, m in inside if j != k], reach)
            joined.append((ja, jb))
        curves.append(rt.Geometry.LineCurve(o + along * a, o + along * b))
        labels.append('{}{}.{}'.format(fam, k + 1, len(curves)))
    return curves, labels, joined


def build_zones(rt, part, face_index, spec, zones, zspec, paths=(), keepout=(), preview=False):
    need(isinstance(part, rt.Geometry.Brep) and part.IsValid and part.IsSolid, '零件必须是有效的封闭实体')
    need(0 <= face_index < part.Faces.Count, '面编号超出范围')
    if not part_ribs_curved.is_planar(part.Faces[face_index]):
        from experiments.part_ribs_zones_curved import build_zones_curved
        return build_zones_curved(rt, part, face_index, spec, zones, zspec, paths, keepout, preview)
    plane, frame, regs, stretches, stops, per_zone = layout(rt, part, face_index, spec, zones, zspec)
    base, report, solids = part_ribs_curved.build_any(rt, part, face_index, spec, keepout=list(keepout) + list(zones),
                                                      preview=preview, stops=stops)
    curves, labels, joined = zone_curves(rt, plane, regs, stretches, report, zspec)
    local = part_ribs_paths.local_spec(rt, part, face_index, spec, report)
    limit = part_ribs_paths.wall_limit(rt, part, face_index, spec, report) if zspec.own_heights() else None
    sizes = zone_sizes(zspec, len(regs), local.width, local.height, limit)
    for z, (w, h, own) in zip(per_zone, sizes):
        z.update(width_mm=w, height_mm=h, own_size=own)
    curve_sizes = [(sizes[k][0], sizes[k][1]) if sizes[k][2] else None for k, st in stretches]
    main_angle = per_zone[0]['angle_deg'] - zspec.zone(1)[0]
    row = dict(regions=len(regs), join=JOINS[zspec.join], angle_deg=main_angle + zspec.angle, spacing_mm=zspec.spacing,
               grid=zspec.grid, width_mm=zspec.width or local.width, height_mm=zspec.height or local.height,
               per_zone=per_zone, own_settings=[z['zone'] for z in per_zone if z['own']],
               zone_lines=len(curves), main_ends_on_zone_ribs=sum(r.get('ends', []).count('ZONE') for r in report['ribs']),
               main_ends_at_zone_boundary=sum(r.get('ends', []).count('KEEPOUT') for r in report['ribs']),
               zone_ends_on_main_ribs=sum(e == 'MAIN' for ends in joined for e in ends),
               zone_ends_on_other_zones=sum(e == 'ZONE' for ends in joined for e in ends))
    if preview:
        shown = list(solids) + [c for c in curves] + ([r.DuplicateCurve() for r in regs] if zspec.join == 0 else [])
        return None, dict(report, zones=row), shown
    paths = [c for c in (paths or []) if c is not None]
    frames = []
    if zspec.join == 0:
        frames = [frame_solid(rt, part, plane, reg, local, '第 {} 个分区'.format(k + 1)) for k, reg in enumerate(regs)]
        vol = lambda b: part_ribs.volume(rt, b)
        before, v0 = base, vol(base)
        base = part_ribs_curved.single_solid(rt, rt.Geometry.Brep.CreateBooleanUnion([before] + frames, CAD_TOL), '分区边框筋布尔并集')
        rows = [dict(rib='F{}'.format(k + 1), solid=s) for k, s in enumerate(frames)]
        actual = vol(base)
        expected, note = part_ribs_curved.checked_volume(rt, before, v0, actual, rows, vol, same_family=True)
        row.update(frames=len(frames), frame_volume_check=note, frame_volume_relative_error=abs(actual - expected) / actual)
        need(row['frame_volume_relative_error'] <= 1e-6, '分区边框筋体积校核不通过（相对误差 {:.2e}）'.format(row['frame_volume_relative_error']))
    result, report, solids = part_ribs_paths.add_local(rt, part, face_index, list(paths) + curves, spec, base, report, solids,
                                                       labels=['P{}'.format(k + 1) for k in range(len(paths))] + labels,
                                                       sizes=[None] * len(paths) + curve_sizes)
    zone = [r for r in report['paths']['ribs'] if r['rib'][0] in 'ZY']
    row.update(user_paths=len(paths), ribs_built=len(zone), free_ends=sum(r['ends'].count('FREE') for r in zone),
               wall_ends=sum(r['ends'].count('WALL') for r in zone), open_ends=sum(r['ends'].count('OPEN') for r in zone),
               dropped=[x for x in report['paths']['dropped'] if x[0] in 'ZY'],
               rejected=[x for x in report['paths']['rejected'] if x[0] in 'ZY'])
    report['zones'] = row
    return result, report, list(frames) + list(solids)
