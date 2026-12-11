"""Machinable solid ribs on a planar face of a real solid part (3D stage, planar faces first).

Ribs are straight rectangular bars standing on the chosen face, perpendicular to
it, laid out as parallel lines or a grid in the face plane. Each centre line is
clipped to the face's real material region (holes and outer boundary). At each
end of a clipped segment:
  * if a wall of the part continues beyond the end (material just outside the end,
    above the face), the rib is extended by `embed` into that wall, so it joins it;
  * otherwise (a hole or a free edge) the rib stops `clearance` short of the edge.
Every rib also extends `embed` below the face into the part, so the union never
relies on coincident faces; that hidden part lies inside existing material, so
the united shape equals ribs standing exactly on the face. Segments that become
shorter than `min_length` are dropped and reported, never silently.
"""
from dataclasses import dataclass, field, replace
import math
import re

CAD_TOL = .001


class RibError(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise RibError(message)


def kind_of(names):
    """What added ribs are called, from their names: D... densification, Z... / Y... zone ribs, else local ribs."""
    first = {str(n)[:1] for n in names}
    return '加密筋' if first == {'D'} else '分区筋' if first <= {'Z', 'Y'} else '局部筋'


def cut_by_clearance(row):
    """True when a dropped row was cut back or broken to keep the clearance from a hole or free edge (clearance_split's
    side_cuts, part_ribs_curved.rib_rows' side_stretches or an open end's end_cut_mm)."""
    return row.get('status') == 'DROPPED_TOO_SHORT' and bool(
        row.get('side_cuts') or row.get('side_stretches') or any(x > 0 for x in row.get('end_cut_mm') or ()))


def no_ribs_message(rows, spec):
    n = sum(1 for r in rows if cut_by_clearance(r)) if spec.clearance > 0 else 0
    text = '没有可生成的筋段（全部过短或面上没有筋线）'
    if n:
        text += '：其中 {} 段是为了离孔边或自由边保持留距 {:g} mm 截短后不足最短长度 {:g} mm，可减小留距或筋宽'.format(
            n, spec.clearance, spec.min_length)
    return text


def probes_hold(probes, what=None):
    bad = probes.get('failures') or []
    names = sorted({str(f['rib']) for f in bad})
    need(not bad, '{}筋顶检查不通过：{} 根筋（{}{}）筋顶附近缺材料或高出设定高度，生成结果与设定不符；请换一个间距、方向或区域'.format(
        what or kind_of(names), len(names), '、'.join(names[:4]), ' 等' if len(names) > 4 else ''))


@dataclass(frozen=True)
class RibSpec:
    width: float = 4.          # mm, rib thickness
    height: float = 10.        # mm above the face
    spacing: float = 30.       # mm between parallel ribs (used when count is 0)
    count: int = 0             # ribs per family; 0 = use spacing
    angle: float = 0.          # deg, first family direction in the face frame
    grid: bool = False         # add the perpendicular family
    clearance: float = 4.      # mm kept from holes / free edges
    embed: float = .5          # mm into the part (below face and into walls)
    min_length: float = 8.     # mm, shorter exposed segments are dropped
    spacing_b: float = 0.      # mm between ribs of the second (grid) family; 0 = same as spacing
    offset_a: float = 0.       # mm, first family shifted across its direction; 0 = centred on the face
    offset_b: float = 0.       # mm, the same for the second family
    positions_a: tuple = ()    # mm, explicit first-family rib positions from the face centre (+ offset_a); replace spacing
    positions_b: tuple = ()    # mm, the same for the second family
    double_sided: bool = False  # also rib the opposite parallel face on the same lines (planar faces)
    hole_rings: bool = False   # ring rib around each through-hole of the face; ribs run into the ring
    ring_width: float = 0.     # mm, ring wall thickness; 0 = rib width
    avoid_holes: bool = False  # move rib lines sideways so they pass through-holes at >= clearance, unbroken
    cap_to_wall: bool = False  # rib top no higher than the lowest wall around the face, minus wall_gap
    wall_gap: float = 0.       # mm the rib top stays below that wall top (cap_to_wall)
    wall_layout: int = 0       # 0 none, 1 shift whole families clear of walls, 2 divide between walls evenly
    auto_angle: bool = False   # first family along the face's longest straight edge (angle is added to it)
    merge_coplanar: bool = False  # planar face: rib the region of connected faces in the same plane as one face
    width_b: float = 0.        # mm, thickness of the second (grid) family; 0 = width
    height_b: float = 0.       # mm, height of the second (grid) family; 0 = height
    sizes: tuple = ()          # ((rib number, width or 0, height or 0), ...): per-rib sizes, numbers as listed in the status
    cross_angle: float = 90.   # deg from the first family to the second (grid); not 90 = diamond grid
    third: bool = False        # grid: a third family at 2 x cross_angle (cross_angle 60 = triangle / isogrid)
    removed: tuple = ()        # rib numbers not built (the other ribs keep their numbers)
    mesh_ready: bool = False   # curved grid: tops whose crossings leave edges < 1 mm go onto the common offset surface

    def __post_init__(self):
        for name in ('width', 'height', 'spacing', 'clearance', 'embed', 'min_length', 'spacing_b', 'offset_a', 'offset_b'):
            v = getattr(self, name)
            need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v), name + ' 必须是有限数值')
        need(self.width > 0 and self.height > 0 and self.spacing > 0, '筋宽、筋高、间距必须为正')
        need(self.spacing_b >= 0, '第二方向间距须 ≥ 0（0 表示与第一方向相同）')
        for name in ('width_b', 'height_b'):
            v = getattr(self, name)
            need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0,
                 name + ' 必须是 ≥ 0 的有限数值（0 表示与第一方向相同）')
        need(isinstance(self.cross_angle, (int, float)) and not isinstance(self.cross_angle, bool) and math.isfinite(self.cross_angle)
             and 5. <= self.cross_angle <= 175., '两组筋的夹角须在 5°～175° 之间')
        need(isinstance(self.third, bool), 'third 必须是布尔值')
        need(isinstance(self.mesh_ready, bool), 'mesh_ready 必须是布尔值')
        need(not self.third or self.grid, '第三组筋需要先打开网格筋')
        need(not self.third or abs(math.sin(math.radians(2 * self.cross_angle))) > .05,
             '三组筋时夹角不能接近 90°（第三组会与第一组平行）；三角形网格用 60°')
        need(self.classic() or not (self.wall_layout or self.avoid_holes),
             '斜交 / 三角形网格暂不能与“贴墙处理”或“筋线让开孔”同时使用')
        need(isinstance(self.removed, tuple) and all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in self.removed)
             and len(set(self.removed)) == len(self.removed), '删除的筋编号须为不重复的 ≥ 1 整数')
        need(isinstance(self.sizes, tuple), 'sizes 必须是元组')
        seen = set()
        for item in self.sizes:
            need(isinstance(item, tuple) and len(item) == 3, 'sizes 每项须为 (编号, 筋厚, 筋高)')
            no, w, h = item
            need(isinstance(no, int) and not isinstance(no, bool) and no >= 1, '筋编号须为 ≥ 1 的整数：{}'.format(no))
            need(no not in seen, '第 {} 根筋的尺寸重复指定'.format(no))
            seen.add(no)
            for v, what in ((w, '筋厚'), (h, '筋高')):
                need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0,
                     '第 {} 根筋的{}须为 ≥ 0 的有限数值'.format(no, what))
            need(w > 0 or h > 0, '第 {} 根筋没有给出筋厚或筋高'.format(no))
        for name, second in (('positions_a', False), ('positions_b', True)):
            v = getattr(self, name)
            need(isinstance(v, tuple) and all(isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p)
                                              for p in v), name + ' 必须是有限数值组成的元组')
            s = sorted(v)
            need(all(b - a >= self.size(second)[0] for a, b in zip(s, s[1:])), '同一方向两条筋的位置相距小于筋宽，筋会重叠')
        need(all(isinstance(getattr(self, k), bool) for k in ('double_sided', 'hole_rings', 'avoid_holes', 'cap_to_wall',
                                                               'auto_angle', 'merge_coplanar')),
             'double_sided / hole_rings / avoid_holes / cap_to_wall / auto_angle / merge_coplanar 必须是布尔值')
        need(isinstance(self.wall_layout, int) and not isinstance(self.wall_layout, bool) and self.wall_layout in (0, 1, 2),
             '贴墙处理须为 0（不处理）/ 1（整体平移）/ 2（按墙等分）')
        need(self.wall_layout != 2 or not (self.positions_a or self.positions_b or self.count),
             '按墙等分按间距排筋，不能与位置列表或筋数同时使用')
        need(isinstance(self.wall_gap, (int, float)) and not isinstance(self.wall_gap, bool) and math.isfinite(self.wall_gap)
             and self.wall_gap >= 0, '筋顶低于外壁的距离须为 ≥ 0 的有限数值')
        need(not (self.hole_rings and self.avoid_holes), '孔边加环与筋线让开孔只能选一种')
        need(isinstance(self.ring_width, (int, float)) and not isinstance(self.ring_width, bool)
             and math.isfinite(self.ring_width) and self.ring_width >= 0, '孔环宽须为 ≥ 0 的有限数值（0 表示与筋宽相同）')
        need(self.embed > CAD_TOL and self.clearance >= 0 and self.min_length > 0, '嵌入深度须 > 0.001 mm，留距和最短长度须 ≥ 0')
        need(isinstance(self.count, int) and not isinstance(self.count, bool) and self.count >= 0, 'count 必须是非负整数')
        need(isinstance(self.angle, (int, float)) and math.isfinite(self.angle), 'angle 必须是有限数值')
        for second in ((False, True) if self.grid else (False,)):
            if self.count or self.positions(second):                # were only refused by the volume check, minutes later
                continue
            sp, w = self.family(second)[0], self.size(second)[0]
            need(sp >= w - 1e-9, '{}筋间距 {:g} mm 小于筋宽 {:g} mm，相邻筋会重叠成一片；请加大间距或减小筋宽'.format(
                '第二方向' if second else '', sp, w))

    def family(self, second):
        """(spacing, offset) of the first family or of the second (grid) family."""
        return (self.spacing_b or self.spacing, self.offset_b) if second else (self.spacing, self.offset_a)

    def positions(self, second):
        """Explicit rib positions of the family, sorted; empty = use spacing."""
        return tuple(sorted(self.positions_b if second else self.positions_a))

    def size(self, second, no=None):
        """(width, height) of a rib: the family's (second family: width_b / height_b, 0 = the first family's), then the
        per-rib size of rib number `no`, where given."""
        w = (self.width_b or self.width) if second else self.width
        h = (self.height_b or self.height) if second else self.height
        for n, ow, oh in self.sizes:
            if n == no:
                w, h = ow or w, oh or h
        return w, h

    def numbers(self):
        """Rib numbers with a per-rib size."""
        return set(n for n, _, _ in self.sizes)

    def classic(self):
        return not self.grid or abs(self.cross_angle - 90.) < 1e-9 and not self.third

    def family_angles(self):
        """{family: angle from the first family in degrees} of the families laid out."""
        if not self.grid:
            return dict(A=0.)
        out = dict(A=0., B=float(self.cross_angle))
        if self.third:
            out['C'] = 2. * self.cross_angle
        return out


def rib_spec(spec, second, no=None):
    """The spec one rib is built with: width and height its own (RibSpec.size), the per-family and per-rib size
    fields cleared (a single rib has one size; explicit layout positions are checked by the layout, not here)."""
    w, h = spec.size(second, no)
    return replace(spec, width=w, height=h, width_b=0., height_b=0., sizes=(), positions_a=(), positions_b=())


def check_numbers(spec, built):
    """Every per-rib size and every removed number must name a rib that was laid out (numbers 1..built)."""
    missing = sorted(n for n in spec.numbers() if n > built)
    need(not missing, '指定尺寸的筋编号 {} 不存在（共 {} 根筋）'.format('、'.join(str(n) for n in missing), built))
    missing = sorted(n for n in spec.removed if n > built)
    need(not missing, '要删除的筋编号 {} 不存在（共 {} 根筋）'.format('、'.join(str(n) for n in missing), built))
    clash = sorted(set(spec.removed) & spec.numbers())
    need(not clash, '第 {} 根筋既被删除又指定了尺寸'.format('、'.join(str(n) for n in clash)))


def drop_removed(kept, spec, label='筋'):
    """(ribs kept, ribs removed by number): RibSpec.removed applied after numbering; removing all is an error."""
    out = [r for r in kept if r['no'] not in spec.removed]
    gone = [r for r in kept if r['no'] in spec.removed]
    for r in gone:
        r['status'] = 'REMOVED'
    need(out or not gone, label + '：全部筋都被删除了')
    return out, gone


def parse_size_list(text, what):
    """'3:6, 7-9:2.5' (also '；' / new lines between items, '：' / '～' / '~' accepted) -> {3: 6., 7: 2.5, 8: 2.5, 9: 2.5}:
    per-rib values by rib number (numbers as listed in the status). Empty -> {}."""
    if text is None or not str(text).strip():
        return {}
    t = str(text)
    for a, b in (('：', ':'), ('～', '-'), ('~', '-'), ('，', ','), ('；', ','), (';', ','), ('、', ','), ('\r', ','), ('\n', ',')):
        t = t.replace(a, b)
    out = {}
    for item in (x.strip() for x in t.split(',')):
        if not item:
            continue
        need(item.count(':') == 1, '{}“{}”格式应为 编号:数值 或 起-止:数值'.format(what, item))
        nums, value = (x.strip() for x in item.split(':'))
        try:
            v = float(value)
            lo, hi = (int(x) for x in nums.split('-')) if '-' in nums else (int(nums), int(nums))
        except ValueError:
            raise RibError('{}“{}”格式应为 编号:数值 或 起-止:数值'.format(what, item))
        need(math.isfinite(v) and v > 0, '{}“{}”的数值须为正数'.format(what, item))
        need(1 <= lo <= hi and hi - lo < 1000, '{}“{}”的编号须为 ≥ 1 的整数，起 ≤ 止'.format(what, item))
        for n in range(lo, hi + 1):
            need(n not in out, '{}中第 {} 根筋重复指定'.format(what, n))
            out[n] = v
    return out


def parse_numbers(text, what='删除的筋'):
    """'3, 7-9' (also '，' '；' '、' new lines, '～' / '~') -> (3, 7, 8, 9): rib numbers; empty -> ()."""
    if text is None or not str(text).strip():
        return ()
    t = str(text)
    for a, b in (('～', '-'), ('~', '-'), ('，', ','), ('；', ','), (';', ','), ('、', ','), ('\r', ','), ('\n', ',')):
        t = t.replace(a, b)
    out = []
    for item in (x.strip() for x in t.split(',')):
        if not item:
            continue
        try:
            lo, hi = (int(x) for x in item.split('-')) if '-' in item else (int(item), int(item))
        except ValueError:
            raise RibError('{}“{}”应为编号或 起-止'.format(what, item))
        need(1 <= lo <= hi and hi - lo < 1000, '{}“{}”的编号须为 ≥ 1 的整数，起 ≤ 止'.format(what, item))
        for n in range(lo, hi + 1):
            need(n not in out, '{}中第 {} 根筋重复'.format(what, n))
            out.append(n)
    return tuple(out)


def parse_sizes(widths=None, heights=None):
    """RibSpec.sizes from the two per-rib text inputs (thickness and height by rib number)."""
    w, h = parse_size_list(widths, '筋厚（按编号）'), parse_size_list(heights, '筋高（按编号）')
    return tuple((n, w.get(n, 0.), h.get(n, 0.)) for n in sorted(set(w) | set(h)))


SIZE_WORDS = (('width', ('筋厚', '厚度', '筋宽', '厚', '宽')), ('height', ('筋高', '高度', '高')))


def parse_rib_sizes(text):
    """One text for per-rib sizes, written like the zone settings: '3: 6×12; 7-9: 厚 2.5; 5: 高 16' (also '3: 6, 12' =
    thickness, height; the older '3:6, 7-9:2.5' still reads as thicknesses) -> RibSpec.sizes ((no, width, height), ...),
    0 = the family's size. Entries split at ';' / '；' / new lines, or at a ',' that is followed by 'number:'."""
    if text is None or not str(text).strip():
        return ()
    t = str(text)
    for a, b in (('；', ';'), ('\r', ';'), ('\n', ';'), ('：', ':'), ('～', '-'), ('~', '-'), ('，', ','), ('、', ','),
                 ('＝', '=')):
        t = t.replace(a, b)
    what = dict(width='筋厚', height='筋高')
    out = {}
    for entry in (e.strip() for e in re.split(r';|,(?=\s*\d+(?:\s*-\s*\d+)?\s*:)', t)):
        if not entry:
            continue
        need(':' in entry, '单独筋尺寸“{}”应写成 编号: 筋厚×筋高（如 3: 6×12；7-9: 厚 2.5；5: 高 16）'.format(entry))
        head, body = entry.split(':', 1)
        nos = parse_numbers(head, '单独筋尺寸的编号')
        need(nos, '单独筋尺寸“{}”缺少筋编号'.format(entry))
        values, order, key = dict(width=None, height=None), ['width', 'height'], None
        for tok in body.replace(',', ' ').replace('=', ' ').replace('mm', ' ').replace('MM', ' ').split():
            pair = None
            for sep in ('×', 'x', 'X', '*'):
                if sep in tok:
                    a, _, b = tok.partition(sep)
                    try:
                        pair = float(a), float(b)
                    except ValueError:
                        raise RibError('单独筋尺寸“{}”中的“{}”应为 筋厚×筋高，如 6×12'.format(entry, tok))
                    break
            if pair is not None:
                need(key is None, '单独筋尺寸“{}”的{}后面缺少数值'.format(entry, what.get(key)))
                for k, v in zip(('width', 'height'), pair):
                    need(values[k] is None, '单独筋尺寸“{}”的{}写了两次'.format(entry, what[k]))
                    values[k] = v
                order = []
                continue
            named = next(((k, tok[len(w):]) for k, ws in SIZE_WORDS for w in ws if tok.startswith(w)), None)
            if named is not None:
                need(key is None, '单独筋尺寸“{}”的{}后面缺少数值'.format(entry, what.get(key)))
                key, tok = named
                if not tok:
                    continue
            try:
                v = float(tok)
            except ValueError:
                raise RibError('单独筋尺寸“{}”中的“{}”无法识别（可写 6×12、厚 6、高 12 或数字）'.format(entry, tok))
            if key is None:
                need(order, '单独筋尺寸“{}”的数值太多（依次只有筋厚、筋高两个）'.format(entry))
                key = order[0]
            need(values[key] is None, '单独筋尺寸“{}”的{}写了两次'.format(entry, what[key]))
            values[key] = v
            if key in order:
                order = order[order.index(key) + 1:]
            key = None
        need(key is None, '单独筋尺寸“{}”的{}后面缺少数值'.format(entry, what.get(key)))
        need(any(v is not None for v in values.values()), '单独筋尺寸“{}”没有写筋厚或筋高'.format(entry))
        for k, v in values.items():
            need(v is None or math.isfinite(v) and v > 0, '单独筋尺寸“{}”的{}必须为正数'.format(entry, what[k]))
        for n in nos:
            need(n not in out, '单独筋尺寸中第 {} 根筋重复指定'.format(n))
            out[n] = (values['width'] or 0., values['height'] or 0.)
    return tuple((n, w, h) for n, (w, h) in sorted(out.items()))


def rib_count(report):
    """Ribs of a build report in the order the status numbers them (part_rib_holes.rib_webs): the regular ribs
    (both sides of a double-sided build; extra ribs of a curved densification included), then the local ribs."""
    if not report:
        return 0
    last = [report.get('last_no') or 0] + [s.get('last_no') or 0 for s in report.get('sides') or []] + [
        (report.get('paths') or {}).get('last_no') or 0]
    n = sum(len(s['ribs']) for s in report['sides']) if report.get('sides') else len(report.get('ribs', ()))
    return max(last + [n + (len(report['paths']['ribs']) if report.get('paths') else 0)])


TALLER = .2  # mm: a rib this much taller than the rib it ends at passes through it (their tops are not near each other)


def parallel_gaps(rows, label):
    """Neighbouring parallel rib lines must stay apart by at least half the sum of their widths. rows: dicts with
    'line' = (family, offset) and 'spec'; checked only where a rib has a size of its own (the regular layout is checked
    by the spacing / position rules as before)."""
    by_line = {}
    for r in rows:
        fam, v = r['line']
        by_line.setdefault(fam, {}).setdefault(round(v, 9), []).append(r)
    for fam, lines in by_line.items():
        vs = sorted(lines)
        for a, b in zip(vs, vs[1:]):
            ra, rb = lines[a], lines[b]
            if not any(r.get('resized') for r in ra + rb):
                continue
            wa, wb = max(r['spec'].width for r in ra), max(r['spec'].width for r in rb)
            need(b - a >= (wa + wb) / 2 - 1e-9, '{}：相邻两条平行筋中心距 {:.2f} mm 小于两筋半厚之和 {:.2f} mm，筋会重叠（{} 与 {}）'.format(
                label, b - a, (wa + wb) / 2, ra[0]['rib'], rb[0]['rib']))


def offsets(extent_min, extent_max, spec, second=False):
    """Signed offsets (across the rib direction) of parallel centre lines: explicit positions from
    the extent's midpoint (+ family offset), or a rib at the midpoint shifted by the family offset
    then every family spacing. Count mode (without positions) ignores spacing and offset."""
    span = extent_max - extent_min
    need(span > 0, '面在该方向上没有宽度')
    if spec.positions(second):
        centre = (extent_min + extent_max) / 2 + spec.family(second)[1]
        return [centre + p for p in spec.positions(second) if extent_min < centre + p < extent_max]
    if spec.count:
        step = span / (spec.count + 1)
        return [extent_min + step * (i + 1) for i in range(spec.count)]
    spacing, shift = spec.family(second)
    centre = (extent_min + extent_max) / 2 + shift
    k0, k1 = int(math.ceil((extent_min - centre) / spacing)), int(math.floor((extent_max - centre) / spacing))
    return [centre + k * spacing for k in range(k0, k1 + 1) if extent_min < centre + k * spacing < extent_max]


def dominant_angle(segments, points=(), step=.5):
    """Direction (deg, in (-90, 90]) of the longest straight boundary edge, given as (dx, dy, length) in
    the face frame; without one, the long side of the smallest-area bounding rectangle of the boundary
    points (x, y), searched every `step` degrees. None when neither gives a direction."""
    def fold(a):
        a = (a + 90.) % 180. - 90.
        return 90. if abs(a + 90.) < 1e-9 else a
    straight = [s for s in segments if s[2] > CAD_TOL]
    if straight:
        dx, dy, _ = max(straight, key=lambda s: s[2])
        return fold(math.degrees(math.atan2(dy, dx)))
    if len(points) < 3:
        return None
    best = None
    for k in range(int(round(180. / step))):
        a = math.radians(k * step)
        c, s = math.cos(a), math.sin(a)
        us = [x * c + y * s for x, y in points]
        vs = [-x * s + y * c for x, y in points]
        w, h = max(us) - min(us), max(vs) - min(vs)
        if best is None or w * h < best[0] - 1e-12:
            best = (w * h, k * step if w >= h else k * step + 90.)
    return fold(best[1])


def suggested_spec(size, wall_height=None, narrow=None, **kw):
    need(isinstance(size, (int, float)) and math.isfinite(size) and size > 0, '面尺寸必须为正')
    width = min(6., max(.8, size / 25.))
    if narrow is not None:
        need(isinstance(narrow, (int, float)) and math.isfinite(narrow) and narrow > 0, '面窄处宽度必须为正')
        width = max(.8, min(width, narrow / 4.))
    width = round(width, 2)
    height = min(25., max(2 * width, size / 8.))
    if wall_height is not None and wall_height > 1.:  # a rib needs more than 2 x the 0.5 mm embedding
        height = min(height, wall_height)
    return RibSpec(**dict(dict(width=width, height=round(height, 2), spacing=round(min(200., max(4 * width, size / 4.)), 2),
                               clearance=width, min_length=round(2 * width, 2)), **kw))


def outside_positions(extent_min, extent_max, spec, second=False):
    """Explicit positions that fall outside the face's extent (reported, not built)."""
    centre = (extent_min + extent_max) / 2 + spec.family(second)[1]
    return [p for p in spec.positions(second) if not extent_min < centre + p < extent_max]


# ---------------- Rhino part (rt = Rhino module) ----------------

def face_frame(rt, part, face_index, angle):
    """(face, frame) of a planar face given by its index in part, or as a BrepFace (a merged region)."""
    face = part.Faces[face_index] if isinstance(face_index, int) else face_index
    ok, plane = face.UnderlyingSurface().TryGetPlane(1e-6)
    need(ok, '首版只支持平面：所选面不是平面')
    box = face.DuplicateFace(False).GetBoundingBox(True)
    c = box.Center
    ok, u, v = face.ClosestPoint(c)
    n = face.NormalAt(u, v)  # NormalAt honours face orientation: outward for a closed solid
    ref = rt.Geometry.Vector3d.XAxis if abs(n.X) < .9 else rt.Geometry.Vector3d.YAxis
    x = ref - (ref * n) * n
    x.Unitize()
    frame = rt.Geometry.Plane(plane.ClosestPoint(c), x, rt.Geometry.Vector3d.CrossProduct(n, x))
    need(abs(frame.ZAxis * n - 1.) < 1e-9, '局部坐标系法向与面外法向不一致')
    frame.Rotate(math.radians(angle), frame.ZAxis)
    return face, frame


def boundary_angle(rt, face, origin, x_axis, y_axis):
    """dominant_angle of the face's outer boundary seen in the plane (origin, x_axis, y_axis): its straight
    edges (BrepEdge.IsLinear) and, as the fallback, 200 points along it."""
    segments = []
    for trim in face.OuterLoop.Trims:
        edge = trim.Edge
        if edge is not None and edge.IsLinear(1e-6):
            d = edge.PointAtEnd - edge.PointAtStart
            segments.append((d * x_axis, d * y_axis, math.hypot(d * x_axis, d * y_axis)))
    crv = face.OuterLoop.To3dCurve()
    points = [((p - origin) * x_axis, (p - origin) * y_axis)
              for p in (crv.PointAt(crv.Domain.ParameterAt(i / 200.)) for i in range(200))]
    return dominant_angle(segments, points)


def face_short_side(rt, face):
    """Short side of a face (mm): for a plane the smaller extent in its own plane, else sqrt(area)."""
    dup = face.DuplicateFace(False)
    ok, plane = face.UnderlyingSurface().TryGetPlane(1e-6)
    if not ok:
        return math.sqrt(rt.Geometry.AreaMassProperties.Compute(dup).Area)
    box = dup.GetBoundingBox(plane)
    return min(box.Max.X - box.Min.X, box.Max.Y - box.Min.Y)


def face_narrow_width(rt, face):
    """Narrow width of a face (mm): 2 x area / length of all its loops (holes and seams included). The width of a
    long strip or a narrow ring, half the side of a square, the radius of a disc."""
    loops = sum(loop.To3dCurve().GetLength() for loop in face.Loops)
    need(loops > 0, '面边界长度为零')
    return 2. * rt.Geometry.AreaMassProperties.Compute(face.DuplicateFace(False)).Area / loops


def outward_normal(face):
    """Face normal (honouring orientation, so outward for a closed solid) at the point nearest its box centre."""
    ok, u, v = face.ClosestPoint(face.DuplicateFace(False).GetBoundingBox(True).Center)
    return face.NormalAt(u, v)


def coplanar_region(rt, part, face_index):
    """(BrepFace, face indices): the faces connected to face_index through shared edges that lie in its
    plane with the same outward normal (a pocket floor split into several faces), joined into one planar
    face of a new Brep; the part's own face when there is no such neighbour."""
    face = part.Faces[face_index]
    ok, plane = face.UnderlyingSurface().TryGetPlane(1e-6)
    need(ok, '相连共面面合并只适用于平面')
    n = outward_normal(face)
    region, todo = [face_index], [face_index]
    while todo:
        for ei in part.Faces[todo.pop()].AdjacentEdges():
            for fj in part.Edges[ei].AdjacentFaces():
                if fj in region:
                    continue
                g = part.Faces[fj]
                okg, pg = g.UnderlyingSurface().TryGetPlane(1e-6)
                if okg and abs(plane.DistanceTo(pg.Origin)) < CAD_TOL and outward_normal(g) * n > 1 - 1e-9:
                    region.append(fj)
                    todo.append(fj)
    if len(region) == 1:
        return face, region
    joined = rt.Geometry.Brep.JoinBreps([part.Faces[i].DuplicateFace(False) for i in region], CAD_TOL)
    need(joined is not None and len(joined) == 1, '相连共面面没有拼成一块（得到 {} 块）'.format(0 if joined is None else len(joined)))
    merged = joined[0]
    merged.MergeCoplanarFaces(CAD_TOL)
    need(merged.Faces.Count == 1 and merged.IsValid, '相连共面面合并后不是单一平面（{} 个面）'.format(merged.Faces.Count))
    if outward_normal(merged.Faces[0]) * n < 0:
        merged.Flip()
    area = lambda b: rt.Geometry.AreaMassProperties.Compute(b).Area
    total = sum(area(part.Faces[i].DuplicateFace(False)) for i in region)
    need(abs(area(merged) - total) <= 1e-6 * total, '相连共面面合并后面积改变')
    return merged.Faces[0], sorted(region)


def local_extent(rt, face, frame):
    pts = []
    for loop in face.Loops:
        crv = loop.To3dCurve()
        for i in range(400):
            p = crv.PointAt(crv.Domain.ParameterAt(i / 400))
            ok, s, t = frame.ClosestParameter(p)
            pts.append((s, t))
    return min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts)


def inside(rt, part, point):
    return part.IsPointInside(point, CAD_TOL, True)


def centre_points(curve, step=.5, lo=24, hi=2000):
    """[[x, y, z]] along a rib's centre line, evenly by length, at most `step` mm apart (lo..hi points): recorded in the
    report of ribs along curves, so that post-processing (part_rib_holes) can rebuild the line."""
    n = int(min(hi, max(lo, math.ceil(curve.GetLength() / step) + 1)))
    out = []
    for i in range(n):
        p = curve.PointAtNormalizedLength(i / (n - 1.))
        out.append([p.X, p.Y, p.Z])
    return out


def volume(rt, brep):
    """Volume only (no centroid or moments: those were most of the time of every check). A solid whose volume Rhino
    cannot compute (an invalid Boolean result) is an error, never a crash."""
    props = rt.Geometry.VolumeMassProperties.Compute(brep, True, False, False, False)
    need(props is not None, '无法计算体积：Rhino 的布尔运算返回了不合法的实体，请换一个间距、偏移或夹角')
    return props.Volume


def end_kind(rt, part, frame, point, outward, spec):
    """WALL if material continues just beyond the end above the face, else OPEN."""
    probe = point + outward * (spec.embed / 2) + frame.ZAxis * min(spec.height / 2, 1.)
    return 'WALL' if inside(rt, part, probe) else 'OPEN'


def side_hit(rt, loops, o, along, across, side, t_end, reach):
    """Along-coordinate (from o) where the rib's long side (across * side) crosses the face boundary,
    nearest the centre line's end t_end and within reach of it; None if there is none."""
    p0 = o + across * side
    line = rt.Geometry.LineCurve(p0 - along * 1e5, p0 + along * 1e5)
    best = None
    for c in loops:
        hits = rt.Geometry.Intersect.Intersection.CurveCurve(line, c, CAD_TOL, CAD_TOL)
        for i in range(hits.Count if hits is not None else 0):
            t = (hits[i].PointA - o) * along
            if abs(t - t_end) <= reach and (best is None or abs(t - t_end) < abs(best - t_end)):
                best = t
    return best


END_SAMPLES = 9  # points across the rib width where a wall end follows the wall foot
END_SPREAD = 8   # x width: how far apart along the rib those points may end (very oblique walls)


def end_sides(spec):
    half = spec.width / 2
    return [-half + spec.width * i / (END_SAMPLES - 1) for i in range(END_SAMPLES)]


def fitted_end(rt, part, frame, loops, o, along, across, t_end, direction, spec):
    """Along-coordinates, at END_SAMPLES points across the width, where a rib running into a wall
    stops: each embed past the point where that line meets the wall foot. So the end follows an
    oblique wall, a curved wall or a pocket corner and leaves no gap. None (keep the square end)
    when a point finds no wall foot near the end, the points end more than END_SPREAD widths apart,
    or one of them does not end up inside the wall."""
    half = spec.width / 2
    reach = END_SPREAD * spec.width
    out = []
    for side in end_sides(spec):
        # The outermost points look 0.05 mm inside the rib: a side lying exactly on a wall face running
        # on beyond the end (a wall curving away into a straight one) would only touch it, never cross.
        inset = max(-(half - .05), min(half - .05, side))
        t = side_hit(rt, loops, o, along, across, inset, t_end, reach)
        if t is None:
            return None
        corner = t + direction * spec.embed
        probe = o + along * (corner - direction * spec.embed / 2) + across * inset + frame.ZAxis * min(spec.height / 2, 1.)
        if not inside(rt, part, probe):
            return None
        out.append(corner)
    return tuple(out) if max(out) - min(out) <= reach else None


def family_layout(rt, frame, spec, mirror=False):
    """[(family, its frame, along axis, family spec)]: the first family along frame X; the plain grid's second family
    along frame Y (the original layout); otherwise each further family along the X axis of the frame turned by its
    angle (RibSpec.family_angles), its lines then measured along that frame's Y. mirror: the frame of the opposite
    side of a double-sided build (its Y axis reversed), where the same directions lie at minus those angles. The third
    family takes the second's spacing and size, centred (no offset or position list)."""
    out = [('A', frame, 0, spec)]
    if not spec.grid:
        return out
    if spec.classic():
        return out + [('B', frame, 1, spec)]
    for fam, angle in sorted(spec.family_angles().items())[1:]:
        f = rt.Geometry.Plane(frame)
        f.Rotate(math.radians(-angle if mirror else angle), f.ZAxis)
        out.append((fam, f, 0, spec if fam == 'B' else replace(spec, positions_b=(), offset_b=0.)))
    return out


def keepout_curves(rt, curves, plane, what='禁布区'):
    """Keep-out region curves projected onto the face plane: closed, not self-intersecting, of some area."""
    out = []
    for k, c in enumerate(curves or ()):
        name = '第 {} 个{}'.format(k + 1, what)
        need(isinstance(c, rt.Geometry.Curve), name + '：不是曲线')
        p = rt.Geometry.Curve.ProjectToPlane(c, plane)
        need(p is not None and p.IsValid and p.IsClosed, name + '：必须是闭合曲线')
        need(rt.Geometry.Intersect.Intersection.CurveSelf(p, CAD_TOL).Count == 0, name + '：曲线自交')
        amp = rt.Geometry.AreaMassProperties.Compute(p)
        need(amp is not None and amp.Area > CAD_TOL, name + '：面积为 0')
        out.append(p)
    return out


def keepout_cuts(rt, plane, regions, row):
    """Along-coordinates (from the row's frame origin) of the stretches of a straight row's centre line inside a
    keep-out region."""
    c = row.get('corners')
    o = c['o'] if c else row['start']
    along = row['along']
    ta, tb = (row['start'] - o) * along, (row['end'] - o) * along
    line = rt.Geometry.LineCurve(o + along * (ta - 1.), o + along * (tb + 1.))
    out = []
    for reg in regions:
        hits = rt.Geometry.Intersect.Intersection.CurveCurve(line, reg, CAD_TOL, CAD_TOL)
        ts = sorted(set([ta, tb] + [round((hits[i].PointA - o) * along, 9) for i in range(hits.Count if hits is not None else 0)
                                    if ta < (hits[i].PointA - o) * along < tb]))
        for a, b in zip(ts, ts[1:]):
            if b - a > 1e-9 and reg.Contains(o + along * ((a + b) / 2), plane, CAD_TOL) == rt.Geometry.PointContainment.Inside:
                out.append((a, b))
    return out


def stop_cuts(rt, row, cuts, stops):
    """(cuts, along-coordinates of the stops used): each keep-out stretch shortened to the first and last stop line (a
    zone rib's centre segment) crossing the rib inside it, so the rib runs on into the zone up to that zone rib. A stretch
    crossed by one stop line only is dropped (the rib runs straight through the zone across that one rib); a stretch
    crossed by none stays (the rib stops at the zone boundary)."""
    if not stops:
        return cuts, set()
    c = row.get('corners')
    o = c['o'] if c else row['start']
    along = row['along']
    out, used = [], set()
    for a, b in cuts:
        seg = rt.Geometry.Line(o + along * a, o + along * b)
        ts = []
        for s in stops:
            ok, ta, tb = rt.Geometry.Intersect.Intersection.LineLine(seg, s, CAD_TOL, True)
            if ok and seg.PointAt(ta).DistanceTo(s.PointAt(tb)) < CAD_TOL:
                ts.append(a + ta * (b - a))
        if not ts:
            out.append((a, b))
        elif max(ts) - min(ts) > 1e-6:
            out.append((min(ts), max(ts)))
            used |= {round(min(ts), 9), round(max(ts), 9)}
    return out, used


def split_at_keepout(rt, row, cuts, spec, stopped=()):
    """Pieces of a straight row outside the keep-out stretches: a kept end keeps its kind and fit, a new end is
    'KEEPOUT' (square, exactly at the region boundary), or 'ZONE' at a stop (stop_cuts: on a zone rib's centre line).
    [row] when no stretch meets it."""
    if not cuts:
        return [row]
    c = row.get('corners')
    o = c['o'] if c else row['start']
    along = row['along']
    ta, tb = (row['start'] - o) * along, (row['end'] - o) * along
    out = []
    kind = lambda t: 'ZONE' if round(t, 9) in stopped else 'KEEPOUT'
    for k, (a, b) in enumerate(subtract_intervals((ta, tb), cuts)):
        keep_a, keep_b = abs(a - ta) < 1e-9, abs(b - tb) < 1e-9
        ends = [row['ends'][0] if keep_a else kind(a), row['ends'][1] if keep_b else kind(b)]
        exposed = (b - a) - sum(spec.embed for e, kept in zip(ends, (keep_a, keep_b)) if kept and e == 'WALL')
        piece = dict(row, rib='{}.k{}'.format(row['rib'], k), ends=ends, exposed_length_mm=exposed,
                     status='OK' if exposed >= spec.min_length else 'DROPPED_TOO_SHORT', start=o + along * a, end=o + along * b)
        if c:
            piece['corners'] = dict(c, start=c['start'] if keep_a else (a,) * END_SAMPLES, end=c['end'] if keep_b else (b,) * END_SAMPLES)
            piece['end_fit'] = [row['end_fit'][0] if keep_a else 'CLEARANCE', row['end_fit'][1] if keep_b else 'CLEARANCE']
        out.append(piece)
    row['status'] = 'SPLIT_AT_KEEPOUT'
    return out


def segments(rt, part, face, frame, along_axis, offset, spec, label, loops=None, family=None):
    """Clip one centre line (local direction along_axis, at local offset) to the face. With the
    face's boundary loops, wall ends get their two sides fitted to the wall (row['corners'])."""
    across = frame.YAxis if along_axis == 0 else frame.XAxis
    along = frame.XAxis if along_axis == 0 else frame.YAxis
    big = 1e5
    o = frame.Origin + across * offset
    line = rt.Geometry.LineCurve(o - along * big, o + along * big)
    ok, overlaps, points = rt.Geometry.Intersect.Intersection.CurveBrepFace(line, face, CAD_TOL)
    need(ok, label + ': CurveBrepFace 求交失败')
    rows = []
    for k, crv in enumerate(overlaps or []):
        a, b = crv.PointAtStart, crv.PointAtEnd
        if (b - a) * along < 0:
            a, b = b, a
        kinds = (end_kind(rt, part, frame, a, -along, spec), end_kind(rt, part, frame, b, along, spec))
        s0 = -spec.embed if kinds[0] == 'WALL' else spec.clearance
        s1 = -spec.embed if kinds[1] == 'WALL' else spec.clearance
        length = a.DistanceTo(b)
        exposed = length - (0. if kinds[0] == 'WALL' else spec.clearance) - (0. if kinds[1] == 'WALL' else spec.clearance)
        row = dict(rib='{}.s{}'.format(label, k), ends=list(kinds), face_length_mm=length, exposed_length_mm=exposed,
                   start=a + along * s0, end=b - along * s1, along=along, across=across, spec=spec,
                   line=(family or ('B' if along_axis == 1 else 'A'), offset), face_t=((a - o) * along, (b - o) * along))
        row['status'] = 'DROPPED_TOO_SHORT' if exposed < spec.min_length else 'OK'
        if loops is not None and row['status'] == 'OK':
            ta, tb = (row['start'] - o) * along, (row['end'] - o) * along
            fit = [fitted_end(rt, part, frame, loops, o, along, across, (a - o) * along, -1, spec) if kinds[0] == 'WALL' else None,
                   fitted_end(rt, part, frame, loops, o, along, across, (b - o) * along, 1, spec) if kinds[1] == 'WALL' else None]
            row['end_fit'] = ['FITTED' if f else ('FALLBACK_SQUARE' if kd == 'WALL' else 'CLEARANCE') for f, kd in zip(fit, kinds)]
            row['corners'] = dict(o=o, sides=end_sides(spec), start=fit[0] or (ta,) * END_SAMPLES,
                                  end=fit[1] or (tb,) * END_SAMPLES)
        rows.append(row)
    return rows


def refit(rt, part, frame, loops, row, spec):
    """The row rebuilt for another rib size: wall ends fitted again (the fit samples the width), the
    rest of the row (ends, clearance cuts, hole splits) kept. Sets row['spec'] and row['resized']."""
    c = row.get('corners')
    if c is not None:
        o, along, across = c['o'], row['along'], row['across']
        new, fit = dict(c, sides=end_sides(spec)), list(row['end_fit'])
        for k, (key, direction) in enumerate((('start', -1), ('end', 1))):
            if row['ends'][k] != 'WALL' or fit[k] == 'CLEARANCE':
                continue  # a square end: the same along-coordinate across the width
            f = fitted_end(rt, part, frame, loops, o, along, across, row['face_t'][k], direction, spec)
            square = ((row['start'] if k == 0 else row['end']) - o) * along
            new[key] = f or (square,) * END_SAMPLES
            fit[k] = 'FITTED' if f else 'FALLBACK_SQUARE'
        row.update(corners=new, end_fit=fit)
    row.update(spec=spec, resized=True)
    return row


def rib_solid(rt, frame, row, spec):
    c = row.get('corners')
    if c and (max(c['start']) - min(c['start']) > 1e-9 or max(c['end']) - min(c['end']) > 1e-9):
        return fitted_rib_solid(rt, frame, row, spec)
    a, b, along = row['start'], row['end'], row['along']
    # Width axis = n x along, so the box's Z (along x width) is always the outward face normal n.
    width_axis = rt.Geometry.Vector3d.CrossProduct(frame.ZAxis, along)
    plane = rt.Geometry.Plane(a, along, width_axis)
    need(plane.ZAxis * frame.ZAxis > 1 - 1e-9, row['rib'] + ': 筋的高度方向不是面外法向')
    box = rt.Geometry.Box(plane, rt.Geometry.Interval(0., a.DistanceTo(b)),
                          rt.Geometry.Interval(-spec.width / 2, spec.width / 2),
                          rt.Geometry.Interval(-spec.embed, spec.height))
    brep = box.ToBrep()
    need(brep is not None and brep.IsValid and brep.IsSolid, row['rib'] + ': 筋实体构造失败')
    return brep


def fitted_rib_solid(rt, frame, row, spec):
    """Rib whose ends follow the walls: footprint with parallel long sides (width exactly spec.width),
    each end a polyline through its END_SAMPLES points, extruded along the face normal from -embed to height."""
    c, along, across, n = row['corners'], row['along'], row['across'], frame.ZAxis
    at = lambda t, side: c['o'] + along * t + across * side
    sides = c['sides']
    pts = [at(c['start'][0], sides[0])] + [at(t, side) for t, side in zip(c['end'], sides)] + \
        [at(t, side) for t, side in reversed(list(zip(c['start'], sides)))][:-1]
    profile = rt.Geometry.Brep.CreatePlanarBreps(rt.Geometry.PolylineCurve(pts + [pts[0]]), CAD_TOL)
    need(profile is not None and len(profile) == 1, row['rib'] + ': 贴墙筋端轮廓构造失败')
    base = profile[0]
    base.Translate(n * -spec.embed)
    o = base.GetBoundingBox(True).Center
    solid = base.Faces[0].CreateExtrusion(rt.Geometry.LineCurve(o, o + n * (spec.embed + spec.height)), True)
    need(solid is not None and solid.IsValid and solid.IsSolid, row['rib'] + ': 贴墙筋实体构造失败')
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    return solid


def inside_along(rt, part, origin, direction, ts):
    """inside() for the points origin + direction * t (direction unit), from one intersection of the
    whole line with the part: a point is in material when an odd number of boundary crossings lie
    before it and none within tolerance (as IsPointInside with strictlyIn). Falls back to probing
    each point when the crossings cannot be trusted (an overlap, an odd count after merging
    duplicates at edges, or a check point that disagrees)."""
    reach = part.GetBoundingBox(True).Diagonal.Length
    line = rt.Geometry.LineCurve(origin + direction * (min(ts) - reach), origin + direction * (max(ts) + reach))
    ok, overlaps, pts = rt.Geometry.Intersect.Intersection.CurveBrep(line, part, CAD_TOL)
    crossings = []
    for c in sorted((p - origin) * direction for p in (pts or [])):
        if not crossings or c - crossings[-1] > 1e-6:
            crossings.append(c)
    probe = lambda t: inside(rt, part, origin + direction * t)
    if not ok or (overlaps is not None and len(overlaps)) or len(crossings) % 2:
        return [probe(t) for t in ts]
    out = [sum(1 for c in crossings if c < t) % 2 == 1 and all(abs(t - c) > CAD_TOL for c in crossings) for t in ts]
    mid = len(ts) // 2
    return out if out[mid] == probe(ts[mid]) else [probe(t) for t in ts]


def check_seat(rt, part, frame, row, spec):
    """Embedded bottom must lie in material; exposed body above the face should be empty space.
    The 19 samples of each of the 3 lines along the rib are classified by one line intersection."""
    a, b, along, across = row['start'], row['end'], row['along'], row['across']
    length = a.DistanceTo(b)
    ts = [length * i / 20 for i in range(1, 20)]
    bad_seat, occupied = 0, 0
    for j in (-.45, 0., .45):
        o = a + across * (spec.width * j)
        bad_seat += sum(not x for x in inside_along(rt, part, o - frame.ZAxis * (spec.embed / 2), along, ts))
        occupied += sum(inside_along(rt, part, o + frame.ZAxis * (spec.height / 2), along, ts))
    return dict(seat_points_outside_material=bad_seat, body_points_inside_existing=occupied, samples=57)


def build(rt, part, face_index, spec, frame=None, lines=None, first_no=1, mirror=False, keepout=(), preview=False, stops=()):
    """Return (united Brep, report, rib solids). Raises RibError on invalid input.

    frame / lines (used for the opposite side of a double-sided build): a given face frame (it must
    lie in the face plane with the face's outward normal) and the rib lines as absolute local
    coordinates {'A': [y...], 'B': [x...], 'C': [...]}, instead of the face's own frame and layout;
    mirror: that frame is the opposite side's (family_layout).
    Rib sizes: each family is laid out with its own width and height (RibSpec.size); the ribs kept are
    then numbered from first_no in report order (the numbers the status lists) and a rib with a size of
    its own is fitted and checked again with it (RibSpec.sizes); ribs in RibSpec.removed are then left out.
    keepout: closed curves (projected onto the face plane); the part of a rib's centre line inside one is not built,
    the rib ends square at its boundary, or (stops: zone rib centre segments, rg.Line) runs on to the first / last of
    them inside the region (stop_cuts). preview: stop before the solids: (None, preview report, centre lines).
    """
    need(isinstance(part, rt.Geometry.Brep) and part.IsValid and part.IsSolid, '零件必须是有效的封闭实体')
    face, own = face_frame(rt, part, face_index, spec.angle)
    if frame is not None:
        need(abs(frame.ZAxis * own.ZAxis - 1.) < 1e-9 and abs(own.DistanceTo(frame.Origin)) < CAD_TOL,
             '给定的坐标系不在所选面上或法向不一致')
    frame = frame or own
    x0, x1, y0, y1 = local_extent(rt, face, frame)
    fams = family_layout(rt, frame, spec, mirror)
    avoided = wall_layout = None
    outside = {}
    if lines is None:
        lines = dict(A=offsets(y0, y1, spec), B=[])
        outside['A'] = outside_positions(y0, y1, spec)
        for fam, f, axis, ks in fams[1:]:
            if axis == 1:
                lines[fam], outside[fam] = offsets(x0, x1, ks, second=True), outside_positions(x0, x1, ks, True)
            else:
                e = local_extent(rt, face, f)
                lines[fam], outside[fam] = offsets(e[2], e[3], ks, second=True), outside_positions(e[2], e[3], ks, True)
        if spec.wall_layout:  # whole families first; then single lines still crossing a hole
            lines, wall_layout = layout_against_walls(rt, part, face, frame, lines, (x0, x1, y0, y1), spec)
        if spec.avoid_holes:
            lines, avoided = avoid_hole_lines(rt, part, face, frame, lines, (x0, x1, y0, y1), spec)
    rows = []
    loops = [l.To3dCurve() for l in face.Loops]
    for fam, f, axis, ks in fams:
        for v in lines.get(fam, ()):
            rows += segments(rt, part, face, f, axis, v, rib_spec(ks, fam != 'A'), '{}[{:.1f}]'.format(fam, v), loops, fam)
    plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
    regs = keepout_curves(rt, keepout, plane)
    cut_by_keepout = []
    if regs:
        new = []
        for r in rows:
            if r['status'] == 'OK':
                cuts, stopped = stop_cuts(rt, r, keepout_cuts(rt, plane, regs, r), stops)
                pieces = split_at_keepout(rt, r, cuts, r['spec'], stopped)
            else:
                pieces = [r]
            if pieces != [r]:
                cut_by_keepout.append(r['rib'])
            new += pieces
        rows = new
    split_at_edges, gone = [], []  # gone: rows clearance_split dropped (they leave rows)
    if any(r['status'] == 'OK' and r['spec'].clearance > 0 for r in rows):
        edges = free_edges(rt, part, face.DuplicateFace(False), lambda m: frame.ZAxis, spec)
        new = []
        for r in rows:
            pieces = clearance_split(rt, r, edges, r['spec']) if r['status'] == 'OK' else [r]
            if r['status'] == 'SPLIT_AT_EDGES':
                split_at_edges.append(r['rib'])
            if not pieces:
                gone.append(r)
            new += pieces
        rows = new
    kept = [r for r in rows if r['status'] == 'OK']
    need(kept, no_ribs_message(rows + gone, spec))
    final, holes = [], None
    for r in kept:
        r['seat'] = check_seat(rt, part, frame, r, r['spec'])
        if not r['seat']['seat_points_outside_material']:
            final.append(r)
            continue
        r['status'] = 'REJECTED_OVERHANG'
        # A rib grazing a through-hole (its side over the hole, its centre line not) is broken at that hole,
        # clearance away from where the rib body would meet it, instead of being dropped whole.
        if holes is None:
            plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
            holes = [c for c in inner_loops(rt, face) if is_through_hole(rt, part, c, plane, spec)]
        good = []
        for piece in split_at_holes(rt, r, holes, r['spec']):
            piece['seat'] = check_seat(rt, part, frame, piece, piece['spec'])
            if not piece['seat']['seat_points_outside_material']:
                good.append(piece)
        if good:
            r['status'] = 'SPLIT_AT_HOLES'
            final += good
    kept = final
    need(kept, '所有筋段都悬空于孔或边缘之外')
    resize(rt, part, frame, loops, kept, spec, first_no)
    last_no = kept[-1]['no']
    kept, gone = drop_removed(kept, spec)
    common = dict(face_index=face_index, normal=[frame.ZAxis.X, frame.ZAxis.Y, frame.ZAxis.Z], last_no=last_no,
                  frame_origin=[frame.Origin.X, frame.Origin.Y, frame.Origin.Z],
                  lines=dict((k, list(v)) for k, v in lines.items()), families=spec.family_angles(),
                  removed=[dict(no=r['no'], rib=r['rib']) for r in gone],
                  keepout=dict(regions=len(regs), ribs_cut=cut_by_keepout) if regs else None,
                  dropped=[r['rib'] for r in rows if r['status'] == 'DROPPED_TOO_SHORT'],
                  rejected=[r['rib'] for r in rows if r['status'] == 'REJECTED_OVERHANG'])
    if preview:
        return None, dict(common, route='PREVIEW', preview=True, spec=spec.__dict__, ribs_built=len(kept),
                          ribs=[dict(rib=r['rib'], no=r['no'], width_mm=r['spec'].width, height_mm=r['spec'].height, ends=r['ends'],
                                     line=list(r['line']),
                                     start=[r['start'].X, r['start'].Y, r['start'].Z], end=[r['end'].X, r['end'].Y, r['end'].Z])
                                for r in kept]), [rt.Geometry.LineCurve(r['start'], r['end']) for r in kept]
    solids = [rib_solid(rt, frame, r, r['spec']) for r in kept]
    united = rt.Geometry.Brep.CreateBooleanUnion([part] + solids, CAD_TOL)
    need(united is not None and len(united) == 1, '布尔并集没有得到单一实体（得到 {} 个）'.format(0 if united is None else len(united)))
    result = united[0]
    vol = lambda b: volume(rt, b)
    pairs = crossing_pairs(rt, kept) if any(lines.get(k) for k in ('B', 'C')) else []
    crossings = len(pairs)
    occupied = sum(r['seat']['body_points_inside_existing'] for r in kept)
    expected = vol(part) + sum(r['spec'].width * r['spec'].height * r['exposed_length_mm'] for r in kept) - sum(
        overlap_area(a, b) * min(a['spec'].height, b['spec'].height) for a, b in pairs)
    actual = vol(result)
    probes = top_probes(rt, result, frame, kept, spec, solids)
    report = dict(common, top_probes=probes,
        positions_outside=dict(dict(A=[], B=[]), **outside) if outside else dict(A=outside_positions(y0, y1, spec),
                                                                                  B=outside_positions(x0, x1, spec, True) if spec.grid else []),
        hole_avoid=avoided, wall_layout=wall_layout,
        spec=spec.__dict__, segments_total=len(rows),
        ribs_built=len(kept), crossings=crossings,
        split_at_holes=[r['rib'] for r in rows if r['status'] == 'SPLIT_AT_HOLES'], split_at_edges=split_at_edges,
        ends_cut_at_edges=[r['rib'] for r in rows if r['status'] == 'ENDS_CUT_AT_EDGES'],
        ends={'WALL': sum(r['ends'].count('WALL') for r in kept), 'OPEN': sum(r['ends'].count('OPEN') for r in kept)},
        part_volume_mm3=vol(part), result_volume_mm3=actual, expected_volume_mm3=expected,
        volume_relative_error=abs(actual - expected) / actual, ribs_touching_existing_material=occupied,
        result_is_solid=bool(result.IsSolid), result_valid=bool(result.IsValid),
        naked_edges=sum(1 for e in result.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked),
        wall_ends_fitted=sum(1 for r in kept for e, c in zip(r.get('end_fit', []), ('start', 'end'))
                             if e == 'FITTED' and max(r['corners'][c]) - min(r['corners'][c]) > 1e-9),
        wall_ends_square_fallback=sum(r.get('end_fit', []).count('FALLBACK_SQUARE') for r in kept),
        resized=[dict(no=r['no'], rib=r['rib'], width_mm=r['spec'].width, height_mm=r['spec'].height) for r in kept if r.get('resized')],
        ribs=[dict(rib=r['rib'], no=r['no'], width_mm=r['spec'].width, height_mm=r['spec'].height, line=list(r['line']),
                   ends=r['ends'], exposed_length_mm=r['exposed_length_mm'], end_fit=r.get('end_fit'),
                   start=[r['start'].X, r['start'].Y, r['start'].Z], end=[r['end'].X, r['end'].Y, r['end'].Z],
                   along=[r['along'].X, r['along'].Y, r['along'].Z], across=[r['across'].X, r['across'].Y, r['across'].Z],
                   corners=dict(o=[r['corners']['o'].X, r['corners']['o'].Y, r['corners']['o'].Z], sides=list(r['corners']['sides']),
                                start=list(r['corners']['start']), end=list(r['corners']['end'])) if r.get('corners') else None)
              for r in kept])
    probes_hold(probes, '规则筋')
    return result, report, solids


def subtract_intervals(span, cuts):
    """Parts of the interval span = (a, b) outside every (c0, c1) in cuts, in order."""
    out = [span]
    for c0, c1 in sorted(cuts):
        nxt = []
        for a, b in out:
            if c1 <= a or c0 >= b:
                nxt.append((a, b))
                continue
            if c0 > a:
                nxt.append((a, c0))
            if c1 < b:
                nxt.append((c1, b))
        out = nxt
    return out


def hole_cut(rt, curve, o, along, across, half, clearance, step=.2):
    """(t0, t1): along-coordinates (from o) that the ends of a rib of half-width `half` must stay out of so that
    every point of the hole curve is at least `clearance` from the rib (straight-line distance, corners
    included); None when the hole never comes that close to the rib line. From points every `step` mm
    along the hole (at least 400) and its crossings with the rib's two sides."""
    n = max(400, int(curve.GetLength() / step))
    d = curve.Domain
    pts = [curve.PointAt(d.ParameterAt(i / float(n))) for i in range(n)]
    for side in (-half, half):
        p0 = o + across * side
        hits = rt.Geometry.Intersect.Intersection.CurveCurve(
            rt.Geometry.LineCurve(p0 - along * 1e5, p0 + along * 1e5), curve, CAD_TOL, CAD_TOL)
        pts += [hits[i].PointA for i in range(hits.Count if hits is not None else 0)]
    lo = hi = None
    for p in pts:
        lateral = max(0., abs((p - o) * across) - half)
        if lateral >= clearance and not (clearance == 0 and lateral == 0):  # clearance 0: the hole points over the rib
            continue
        reach = math.sqrt(clearance * clearance - lateral * lateral)
        t = (p - o) * along
        lo = t - reach if lo is None else min(lo, t - reach)
        hi = t + reach if hi is None else max(hi, t + reach)
    return None if lo is None else (lo, hi)



EDGE_STEP = .1  # mm between free-edge samples beside a rib (as part_ribs_curved.END_STEP)
EDGE_COARSE = .5  # share of (width / 2 + clearance) between the first, coarse points along a free edge
SPLIT_TOL = 1e-6  # mm: a cut reaching less than this into a rib is none (a square end meets the boundary there)


def clearance_spans(samples, half, clearance):
    """Sorted (lo, hi) stretches along a rib that its body of half-width `half` must stay out of so that each boundary
    sample (along, across) is at least `clearance` from it: along +- sqrt(c^2 - lateral^2), lateral the sample's
    distance beyond the rib's side (straight-line distance, corners included; as hole_cut)."""
    out = []
    for along, across in samples:
        lateral = max(0., abs(across) - half)
        if lateral < clearance:
            r = math.sqrt(clearance * clearance - lateral * lateral)
            out.append((along - r, along + r))
    return sorted(out)


def free_edges(rt, part, dup, normal, spec):
    """The naked edges of dup (a face duplicated alone: its boundary) that are free - a hole or an open rim, not the
    foot of a wall: no material just beyond the edge's middle and above the face, probed as end_kind probes a rib end.
    normal(point): the face's outward normal there."""
    out = []
    for e in dup.Edges:
        if e.Valence != rt.Geometry.EdgeAdjacency.Naked:
            continue
        ok, t = e.NormalizedLengthParameter(.5)
        t = t if ok else e.Domain.Mid
        m = e.PointAt(t)
        n = normal(m)
        side = rt.Geometry.Vector3d.CrossProduct(e.TangentAt(t), n)
        need(side.Unitize(), '面边界方向求取失败')
        step = .2
        if dup.ClosestPoint(m + side * step).DistanceTo(m + side * step) < step / 2:
            side = -side  # point away from the face
        if not inside(rt, part, m + side * (spec.embed / 2) + n * min(spec.height / 2, 1.)):
            out.append(e)
    return out


def edge_points_near(rt, edge, target, near, planes=()):
    """Points of a free edge within about `near` of the curve target (a rib's centre line): [] when the edge stays
    farther (Curve.ClosestPoints). The stretches of edge near target are found from points every EDGE_COARSE x near,
    then sampled every EDGE_STEP on a grid aligned to the edge's arc length (the same part moved gives the same points:
    robustness I8), plus the edge's crossings with the planes there (a rib's side planes)."""
    ok, pa, pb = edge.ClosestPoints(target)
    if not ok or pa.DistanceTo(pb) >= near:
        return []
    total = edge.GetLength()
    n = max(2, int(math.ceil(total / (EDGE_COARSE * near))))
    step = total / n
    windows = []
    for i in range(n + 1):
        ok, t = edge.LengthParameter(step * i)
        if not ok:
            continue
        q = edge.PointAt(t)
        okp, tp = target.ClosestPoint(q)
        if okp and target.PointAt(tp).DistanceTo(q) < near + step:
            windows.append((step * (i - 1), step * (i + 1)))
    pts = []
    for lo, hi in merge_intervals(windows):
        lo, hi = max(0., math.floor(lo / EDGE_STEP) * EDGE_STEP), min(total, math.ceil(hi / EDGE_STEP) * EDGE_STEP)
        ok0, t0 = edge.LengthParameter(lo)
        ok1, t1 = edge.LengthParameter(hi)
        need(ok0 and ok1, '面边界弧长定位失败')
        sub = edge.DuplicateCurve() if hi - lo >= total - 1e-9 else edge.Trim(t0, t1)
        need(sub is not None, '面边界截取失败')
        ts = sub.DivideByCount(max(2, int(round(sub.GetLength() / EDGE_STEP))), True)
        pts += [sub.PointAt(x) for x in ts] if ts is not None else []
        for plane in planes:
            hits = rt.Geometry.Intersect.Intersection.CurvePlane(sub, plane, CAD_TOL)
            pts += [hits[i].PointA for i in range(hits.Count if hits is not None else 0)]
    return pts


def clearance_split(rt, row, edges, spec):
    """Pieces of a straight rib row whose body keeps the clearance from the free edges (free_edges) beside and ahead
    of it; [row] when it already does. A kept end keeps its kind and fitted corners; a new end is OPEN and square.
    The row itself is then marked SPLIT_AT_EDGES when it is broken (a cut inside it), ENDS_CUT_AT_EDGES when only an end
    goes back (an open end meeting the boundary at an angle: the piece keeps the row's name), DROPPED_TOO_SHORT when no
    piece is long enough."""
    half, c = spec.width / 2, spec.clearance
    if c <= 0 or not edges:
        return [row]
    corners = row.get('corners')
    o = corners['o'] if corners else row['start']
    along, across = row['along'], row['across']
    ta, tb = (row['start'] - o) * along, (row['end'] - o) * along
    line = rt.Geometry.LineCurve(o + along * ta, o + along * tb)
    planes = [rt.Geometry.Plane(o + across * side, across) for side in (-half, half)]
    samples = []
    for e in edges:
        samples += [((q - o) * along, (q - o) * across) for q in edge_points_near(rt, e, line, half + c, planes)]
    cuts = [(lo, hi) for lo, hi in merge_intervals(clearance_spans(samples, half, c))
            if hi > ta + SPLIT_TOL and lo < tb - SPLIT_TOL]
    cuts = [(lo, hi) for lo, hi in cuts if not (lo <= ta and hi < ta + SPLIT_TOL) and not (hi >= tb and lo > tb - SPLIT_TOL)]
    keep = subtract_intervals((ta, tb), cuts)
    if keep == [(ta, tb)]:
        return [row]
    broken = len(keep) > 1 or any(lo > ta and hi < tb for lo, hi in cuts)
    out = []
    for k, (a, b) in enumerate(keep):
        keep_a, keep_b = abs(a - ta) < 1e-9, abs(b - tb) < 1e-9
        ends = [row['ends'][0] if keep_a else 'OPEN', row['ends'][1] if keep_b else 'OPEN']
        exposed = (b - a) - sum(spec.embed for e, kept in zip(ends, (keep_a, keep_b)) if kept and e == 'WALL')
        if exposed < spec.min_length:
            continue
        piece = dict(row, rib='{}.h{}'.format(row['rib'], k) if broken else row['rib'], ends=ends, exposed_length_mm=exposed,
                     status='OK', start=o + along * a, end=o + along * b)
        if corners:
            piece['corners'] = dict(corners, start=corners['start'] if keep_a else (a,) * END_SAMPLES,
                                    end=corners['end'] if keep_b else (b,) * END_SAMPLES)
            piece['end_fit'] = [row['end_fit'][0] if keep_a else 'CLEARANCE', row['end_fit'][1] if keep_b else 'CLEARANCE']
        out.append(piece)
    row['status'] = ('SPLIT_AT_EDGES' if broken else 'ENDS_CUT_AT_EDGES') if out else 'DROPPED_TOO_SHORT'
    row['side_cuts'] = [[round(lo, 3), round(hi, 3)] for lo, hi in cuts]
    return out


def split_at_holes(rt, row, holes, spec):
    """Pieces of a straight rib row whose body stays at least clearance from every through-hole (hole_cut).
    A kept original end keeps its kind and fitted corners; a new end is OPEN and square."""
    c = row.get('corners')
    o = c['o'] if c else row['start']
    along, across = row['along'], row['across']
    ta, tb = (row['start'] - o) * along, (row['end'] - o) * along
    cuts = []
    for h in holes:
        cut = hole_cut(rt, h, o, along, across, spec.width / 2, spec.clearance)
        if cut is not None:
            cuts.append(cut)
    out = []
    for k, (a, b) in enumerate(subtract_intervals((ta, tb), cuts)):
        keep_a, keep_b = abs(a - ta) < 1e-9, abs(b - tb) < 1e-9
        if keep_a and keep_b:
            continue  # no hole meets this rib: splitting cannot help
        ends = [row['ends'][0] if keep_a else 'OPEN', row['ends'][1] if keep_b else 'OPEN']
        exposed = (b - a) - sum(spec.embed for e, kept in zip(ends, (keep_a, keep_b)) if kept and e == 'WALL')
        if exposed < spec.min_length:
            continue
        piece = dict(row, rib='{}.h{}'.format(row['rib'], k), ends=ends, exposed_length_mm=exposed, status='OK',
                     start=o + along * a, end=o + along * b)
        if c:
            piece['corners'] = dict(c, start=c['start'] if keep_a else (a,) * END_SAMPLES, end=c['end'] if keep_b else (b,) * END_SAMPLES)
            piece['end_fit'] = [row['end_fit'][0] if keep_a else 'CLEARANCE', row['end_fit'][1] if keep_b else 'CLEARANCE']
        out.append(piece)
    return out


def resize(rt, part, frame, loops, kept, spec, first_no=1):
    """Number the kept ribs from first_no (report order) and refit / check again every rib whose own size
    (RibSpec.sizes) differs from its family's. A resized rib that no longer sits on material is an error."""
    for i, r in enumerate(kept):
        r['no'] = first_no + i
        own = rib_spec(spec, r['line'][0] != 'A', r['no'])
        if (own.width, own.height) == (r['spec'].width, r['spec'].height):
            continue
        refit(rt, part, frame, loops, r, own)
        r['seat'] = check_seat(rt, part, frame, r, own)
        need(not r['seat']['seat_points_outside_material'],
             '第 {} 根筋（{}）改为筋厚 {:g}、筋高 {:g} 后悬空于孔或边缘之外，请减小筋厚'.format(r['no'], r['rib'], own.width, own.height))
    parallel_gaps(kept, '筋尺寸')


def other_rib(rt, point, solids, skip):
    """True when point lies in one of the rib solids other than solids[skip] (a taller crossing rib)."""
    for k, s in enumerate(solids or ()):
        if k != skip and s.GetBoundingBox(True).Contains(point) and s.IsPointInside(point, CAD_TOL, True):
            return True
    return False


def top_probes(rt, result, frame, kept, spec, solids=None):
    """Per rib at 1/4, 1/2, 3/4 of its length: 0.25 mm below the top is material, 0.25 mm above is not,
    unless (solids given, one per kept rib) that point lies in another rib (a taller rib crossing there)."""
    bad = []
    for k, r in enumerate(kept):
        a, b, along = r['start'], r['end'], r['along']
        h = r['spec'].height if 'spec' in r else spec.height
        for q in (.25, .5, .75):
            p = a + (b - a) * q
            below = p + frame.ZAxis * (h - .25)
            above = p + frame.ZAxis * (h + .25)
            if not inside(rt, result, below) or inside(rt, result, above) and not other_rib(rt, above, solids, k):
                bad.append(dict(rib=r['rib'], q=q))
    return dict(checked=3 * len(kept), failures=bad)


def crossing_pairs(rt, kept):
    """(rib, rib) pairs of different families whose centre segments cross."""
    out = []
    for i, ra in enumerate(kept):
        la = rt.Geometry.Line(ra['start'], ra['end'])
        for rb in kept[i + 1:]:
            if rb['rib'][0] == ra['rib'][0]:
                continue
            lb = rt.Geometry.Line(rb['start'], rb['end'])
            ok, ta, tb = rt.Geometry.Intersect.Intersection.LineLine(la, lb, CAD_TOL, True)
            if ok:
                out.append((ra, rb))
    return out


def footprint(row):
    """The rib's footprint on the face, as its corner points in order: the square ends, or the ends fitted to a wall
    (the polygon of fitted_rib_solid)."""
    c, along, across = row.get('corners'), row['along'], row['across']
    if c:
        at = lambda t, side: c['o'] + along * t + across * side
        return [at(t, s) for t, s in zip(c['end'], c['sides'])] + [at(t, s) for t, s in reversed(list(zip(c['start'], c['sides'])))]
    a, b, half = row['start'], row['end'], row['spec'].width / 2
    return [a - across * half, b - across * half, b + across * half, a + across * half]


def square_ended(row):
    c = row.get('corners')
    return not c or (max(c['start']) - min(c['start']) <= 1e-9 and max(c['end']) - min(c['end']) <= 1e-9)


def clipped_area(subject, clipper):
    """Area of the 2D polygon subject ((x, y) points) inside the convex polygon clipper (Sutherland-Hodgman)."""
    sign = 1. if polygon_area(clipper) >= 0 else -1.
    out = list(subject)
    for i in range(len(clipper)):
        (x0, y0), (x1, y1) = clipper[i], clipper[(i + 1) % len(clipper)]
        side = lambda p: sign * ((x1 - x0) * (p[1] - y0) - (y1 - y0) * (p[0] - x0))
        src, out = out, []
        for j in range(len(src)):
            p, q = src[j], src[(j + 1) % len(src)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                k = sp / (sp - sq)
                out.append((p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k))
        if not out:
            return 0.
    return abs(polygon_area(out))


def polygon_area(pts):
    return sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts))) / 2.


def overlap_area(a, b):
    if not square_ended(b) and square_ended(a):
        a, b = b, a
    o, u, v = a['start'], a['along'], a['across']
    flat = lambda pts: [((p - o) * u, (p - o) * v) for p in pts]
    return clipped_area(flat(footprint(a)), flat(footprint(b)))


def count_crossings(rt, kept, spec=None):
    return len(crossing_pairs(rt, kept))


# ---------------- hole rings (option hole_rings) ----------------
# A ring rib stands around each through-hole of the face: its inner wall continues the hole wall,
# its thickness is ring_width, its height and embedding are the ribs'. Rings are united with the
# part first; the chosen face then has the ring footprints as inner loops, so ribs are clipped at
# the ring's outside and, finding material (the ring) beyond their end, run into it (WALL ends).
# Inner loops that are not holes (the foot of a wall or boss standing on the face) get no ring.

def inner_loops(rt, face):
    return [loop.To3dCurve() for loop in face.Loops if loop.LoopType == rt.Geometry.BrepLoopType.Inner]


def beside(rt, curve, plane, t, distance, inside_loop):
    """The point `distance` from curve(t), in the plane, inside the loop or outside it."""
    p = curve.PointAt(t)
    side = rt.Geometry.Vector3d.CrossProduct(plane.ZAxis, curve.TangentAt(t))
    side.Unitize()
    for q in (p + side * distance, p - side * distance):
        if (curve.Contains(q, plane, CAD_TOL) == rt.Geometry.PointContainment.Inside) == inside_loop:
            return q
    raise RibError('孔边内外方向无法确定')


def is_through_hole(rt, part, curve, plane, spec, samples=8):
    """No material just inside the loop, just below the face, all the way round."""
    d = curve.Domain
    return not any(inside(rt, part, beside(rt, curve, plane, d.ParameterAt((i + .5) / samples), .5, True)
                          - plane.ZAxis * (spec.embed / 2)) for i in range(samples))


def ring_region(rt, curve, plane, width):
    """Planar annulus between the hole loop and its outward offset by width."""
    outer = None
    for d in (width, -width):
        out = curve.Offset(plane, d, CAD_TOL, rt.Geometry.CurveOffsetCornerStyle.Sharp)
        if out is not None and len(out) == 1 and out[0].IsClosed and \
                out[0].Contains(curve.PointAtStart, plane, CAD_TOL) == rt.Geometry.PointContainment.Inside:
            outer = out[0]
    need(outer is not None, '孔边环外轮廓偏移失败')
    region = rt.Geometry.Brep.CreatePlanarBreps([outer, curve], CAD_TOL)
    need(region is not None and len(region) == 1 and region[0].Faces.Count == 1, '孔边环截面构造失败')
    return region[0]


def ring_solid(rt, region, n, spec):
    r = region.DuplicateBrep()
    r.Translate(n * -spec.embed)
    o = r.GetBoundingBox(True).Center
    solid = r.Faces[0].CreateExtrusion(rt.Geometry.LineCurve(o, o + n * (spec.embed + spec.height)), True)
    need(solid is not None and solid.IsValid and solid.IsSolid, '孔边环实体构造失败')
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    return solid


def face_after_union(rt, before, united, plane):
    """Index of the face of `united` that is what is left of `before` (same plane and side), found by
    interior sample points of the original face."""
    du, dv = before.Domain(0), before.Domain(1)
    pts = [before.PointAt(du.ParameterAt(i / 16.), dv.ParameterAt(j / 16.)) for i in range(1, 16) for j in range(1, 16)
           if before.IsPointOnFace(du.ParameterAt(i / 16.), dv.ParameterAt(j / 16.)) == rt.Geometry.PointFaceRelation.Interior]
    best = None
    for f in united.Faces:
        ok, pl = f.UnderlyingSurface().TryGetPlane(1e-6)
        if not ok or abs(pl.DistanceTo(plane.Origin)) > CAD_TOL:
            continue
        ok, u, v = f.ClosestPoint(plane.Origin)
        if f.NormalAt(u, v) * plane.ZAxis < 1 - 1e-9:
            continue
        hits = 0
        for p in pts:
            ok, u, v = f.ClosestPoint(p)
            hits += ok and f.PointAt(u, v).DistanceTo(p) < CAD_TOL and \
                f.IsPointOnFace(u, v) == rt.Geometry.PointFaceRelation.Interior
        if hits and (best is None or hits > best[0]):
            best = (hits, f.FaceIndex)
    need(best is not None, '加孔环后找不到原来的面')
    return best[1]


def add_hole_rings(rt, part, face_index, spec):
    """(part with rings, index of the chosen face in it, report, ring solids)."""
    face, frame = face_frame(rt, part, face_index, 0.)
    plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
    width = spec.ring_width or spec.width
    rows, solids, area = [], [], 0.
    for k, curve in enumerate(inner_loops(rt, face)):
        row = dict(loop=k, length_mm=curve.GetLength())
        rows.append(row)
        if not is_through_hole(rt, part, curve, plane, spec):
            row['status'] = 'FEATURE_FOOT'  # foot of a wall/boss standing on the face: no ring
            continue
        region = ring_region(rt, curve, plane, width)
        d = curve.Domain
        bad = sum(not inside(rt, part, beside(rt, curve, plane, d.ParameterAt((i + .5) / 24), width / 2, False)
                             - plane.ZAxis * (spec.embed / 2)) for i in range(24))
        if bad:
            row.update(status='REJECTED_OVERHANG', seat_points_outside_material=bad)  # this hole is just avoided
            continue
        a = rt.Geometry.AreaMassProperties.Compute(region).Area
        row.update(status='OK', ring_area_mm2=a)
        area += a
        solids.append(ring_solid(rt, region, plane.ZAxis, spec))
    report = dict(width_mm=width, loops=rows, rings_built=len(solids),
                  feature_feet=sum(1 for r in rows if r['status'] == 'FEATURE_FOOT'),
                  rejected=sum(1 for r in rows if r['status'] == 'REJECTED_OVERHANG'))
    if not solids:
        return part, face_index, report, []
    united = rt.Geometry.Brep.CreateBooleanUnion([part] + solids, CAD_TOL)
    need(united is not None and len(united) == 1 and united[0].IsSolid, '孔边环与零件并集没有得到单一实体')
    vol = lambda b: volume(rt, b)
    expected, actual = vol(part) + area * spec.height, vol(united[0])
    report.update(expected_volume_mm3=expected, result_volume_mm3=actual,
                  volume_relative_error=abs(actual - expected) / actual)  # ring area x height when nothing overlaps
    return united[0], face_after_union(rt, face, united[0], plane), report, solids



def merge_intervals(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def avoid_positions(values, forbidden, lo, hi, width):
    """(new sorted positions, moves, skipped) for one family. forbidden: (a, b) bands a line centre
    must not lie strictly inside; lo / hi: the face extent across the lines."""
    bands = merge_intervals(forbidden)
    planned, skipped = [], []
    for v in values:
        band = next(((a, b) for a, b in bands if a < v < b), None)
        if band is None:
            planned.append((v, v))
            continue
        ends = [e for e in band if lo < e < hi]
        if not ends:
            skipped.append(dict(position=v, reason='NO_ROOM_IN_FACE'))
            continue
        planned.append((v, min(ends, key=lambda e: abs(e - v))))
    kept = [t for v, t in planned if t == v]
    moves = []
    for v, t in sorted((p for p in planned if p[1] != p[0]), key=lambda p: abs(p[1] - p[0])):
        if any(abs(t - k) < width for k in kept):
            skipped.append(dict(position=v, moved_to=t, reason='TOO_CLOSE_TO_ANOTHER_RIB'))
            continue
        kept.append(t)
        moves.append(dict(position=v, moved_to=t, shift=t - v))
    return sorted(kept), moves, skipped


def hole_bands(rt, part, face, frame, spec):
    """Forbidden bands of line centres for family A (positions along frame y) and B (along x)."""
    plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
    half = spec.width / 2 + spec.clearance
    bands = dict(A=[], B=[])
    holes = 0
    for curve in inner_loops(rt, face):
        if not is_through_hole(rt, part, curve, plane, spec):
            continue  # foot of a standing wall/boss: ribs run into it as usual
        holes += 1
        st = [frame.ClosestParameter(curve.PointAt(curve.Domain.ParameterAt(i / 400.)))[1:] for i in range(401)]
        xs, ys = [p[0] for p in st], [p[1] for p in st]
        bands['A'].append((min(ys) - half, max(ys) + half))
        bands['B'].append((min(xs) - half, max(xs) + half))
    return bands, holes


def avoid_hole_lines(rt, part, face, frame, lines, extent, spec):
    x0, x1, y0, y1 = extent
    bands, holes = hole_bands(rt, part, face, frame, spec)
    out, report = {}, dict(through_holes=holes)
    for fam, lo, hi in (('A', y0, y1), ('B', x0, x1)):
        out[fam], moves, skipped = avoid_positions(lines[fam], bands[fam], lo, hi, spec.width)
        report[fam] = dict(moved=moves, skipped=skipped)
    return out, report


# ---------------- walls around the face (options cap_to_wall, wall_layout) ----------------
# A wall is material standing on the face's boundary: along the outer loop and along inner loops
# that are not through-holes (frames, bosses). Free edges and holes have none.

def wall_loops(rt, part, face, frame, spec):
    plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
    return [l.To3dCurve() for l in face.Loops
            if l.LoopType == rt.Geometry.BrepLoopType.Outer or not is_through_hole(rt, part, l.To3dCurve(), plane, spec)]


def on_face(rt, face, point):
    ok, u, v = face.ClosestPoint(point)
    return ok and face.PointAt(u, v).DistanceTo(point) < CAD_TOL and \
        face.IsPointOnFace(u, v) == rt.Geometry.PointFaceRelation.Interior


def column_top(rt, part, q, n, reach, step=.5):
    """Height above q (along n) where the material standing at q ends; None without material at q.

    The top T is found once, where a line from q + 0.1 n upward first leaves the part; the walk and
    bisection below then run on "inside at height h" = h < T - tolerance (what IsPointInside answers
    on that column), so the value is the same as probing every step, at one intersection per sample."""
    if not inside(rt, part, q + n * .1):
        return None
    ok, overlaps, pts = rt.Geometry.Intersect.Intersection.CurveBrep(
        rt.Geometry.LineCurve(q + n * .1, q + n * reach), part, CAD_TOL)
    tops = sorted(h for h in ((p - q) * n for p in (pts or [])) if h > .1 + CAD_TOL) if ok else []
    top = tops[0] if tops else reach
    solid_at = lambda h: h < top - CAD_TOL
    lo = .1
    while lo + step < reach and solid_at(lo + step):
        lo += step
    hi = min(lo + step, reach)
    while hi - lo > .005:
        mid = (lo + hi) / 2
        if solid_at(mid):
            lo = mid
        else:
            hi = mid
    return lo  # still in material, so never above the real top


def measure_walls(rt, part, face_index, spec, samples=80):
    """Heights above the face of the walls along its boundary (just outside it, 0.3 mm away)."""
    face, frame = face_frame(rt, part, face_index, 0.)
    n = frame.ZAxis
    reach = part.GetBoundingBox(True).Diagonal.Length
    heights = []
    for curve in wall_loops(rt, part, face, frame, spec):
        for i in range(samples):
            t = curve.Domain.ParameterAt((i + .5) / samples)
            side = rt.Geometry.Vector3d.CrossProduct(n, curve.TangentAt(t))
            side.Unitize()
            p = curve.PointAt(t)
            q = p + side * .3
            if on_face(rt, face, q):
                q = p - side * .3
            h = column_top(rt, part, q, n, reach)
            if h is not None:
                heights.append(h)
    if not heights:
        return dict(samples=0)
    heights.sort()
    return dict(samples=len(heights), min_mm=heights[0], max_mm=heights[-1], median_mm=heights[len(heights) // 2])


def capped_height(spec, walls):
    """Rib height that keeps the rib top at least wall_gap below the lowest wall (never raised)."""
    need(walls.get('samples'), '所选面周围没有外壁，无法按外壁限制筋高')
    height = walls['min_mm'] - spec.wall_gap
    need(height > 2 * spec.embed, '外壁高度 {:.2f} mm 减去 {:.2f} mm 后太矮，放不下筋'.format(walls['min_mm'], spec.wall_gap))
    return min(spec.height, height)


PARALLEL_COS = math.cos(math.radians(25.))  # a wall within 25 deg of the rib direction runs along it


def slit_gap(rt, face, frame, along_axis, v, walls, spec, samples=60, stop_below=None):
    """Smallest distance from the rib's long sides to a wall running along the rib (wall direction within
    25 deg of the rib's), for the line at local offset v, over the whole length of its pieces on the face;
    inf without one. From each sample a short line goes sideways (width / 2 + clearance each way) and only
    the wall crossings found there count, so walls across the rib (the ones it runs into, met by the fitted
    ends) are ignored even right next to a corner."""
    across = frame.YAxis if along_axis == 0 else frame.XAxis
    along = frame.XAxis if along_axis == 0 else frame.YAxis
    o = frame.Origin + across * v
    line = rt.Geometry.LineCurve(o - along * 1e5, o + along * 1e5)
    ok, pieces, pts = rt.Geometry.Intersect.Intersection.CurveBrepFace(line, face, CAD_TOL)
    need(ok, '贴墙检查求交失败')
    reach = spec.width / 2 + spec.clearance
    best = float('inf')
    for piece in pieces or []:
        length = piece.GetLength()
        for i in range(samples + 1):
            p = piece.PointAtLength(length * i / samples)
            probe = rt.Geometry.LineCurve(p - across * reach, p + across * reach)
            for c in walls:
                if not c.ClosestPoint(p, reach + CAD_TOL)[0]:
                    continue  # this wall is farther than the probe reaches: no crossing possible
                hits = rt.Geometry.Intersect.Intersection.CurveCurve(probe, c, CAD_TOL, CAD_TOL)
                for k in range(hits.Count if hits is not None else 0):
                    ok, t = c.ClosestPoint(hits[k].PointB)
                    if abs(c.TangentAt(t) * along) >= PARALLEL_COS:
                        best = min(best, abs((hits[k].PointA - p) * across) - spec.width / 2)
                        if stop_below is not None and best < stop_below:
                            return best  # already too close: the caller only asks "at least clearance?"
    return best


# ---------------- whole families against walls (option wall_layout) ----------------
# 1 SHIFT: the whole family moves by one offset (spacing unchanged) to the position nearest the
#   original where no line lies in a wall band; failing that, the fewest lines in a band.
# 2 DIVIDE: the family divides the space between the two outermost walls (the face extent across
#   the ribs) into equal pockets, the pockets next to the walls included; pocket + width is the
#   spacing as close to the requested one as a whole number of pockets allows.
# A wall band is the set of line-centre positions whose rib would come closer than clearance to a
# wall running along the ribs (within 25 deg), or overlap it.
WALL_MODES = {1: 'SHIFT', 2: 'DIVIDE'}


def wall_bands(rt, face, frame, walls, spec, step=.5):
    """Per family ('A' positions along frame y, 'B' along x), merged bands of forbidden line centres:
    from width/2 behind a wall foot running along the ribs to width/2 + clearance into the face."""
    bands = dict(A=[], B=[])
    for c in walls:
        for t in c.DivideByLength(step, True) or []:
            p, tangent = c.PointAt(t), c.TangentAt(t)
            ok, x, y = frame.ClosestParameter(p)
            for fam, along, coord, across in (('A', frame.XAxis, y, frame.YAxis), ('B', frame.YAxis, x, frame.XAxis)):
                if abs(tangent * along) < PARALLEL_COS:
                    continue
                side = 1 if on_face(rt, face, p + across * .3) else (-1 if on_face(rt, face, p - across * .3) else 0)
                if side:
                    a, b = coord - side * spec.width / 2, coord + side * (spec.width / 2 + spec.clearance)
                    bands[fam].append((min(a, b), max(a, b)))
    return dict((k, merge_intervals(v)) for k, v in bands.items())


def margin(v, bands):
    """Distance from a line centre to the nearest band edge; negative inside a band."""
    best = float('inf')
    for a, b in bands:
        if a < v < b:
            return -min(v - a, b - v)
        best = min(best, abs(v - a), abs(v - b))
    return best


def shifted_layout(lines_at, bands, spacing, step=.05):
    """(shift, lines, clear) for a whole family: lines_at(shift) gives its lines; the shift nearest 0
    (|shift| <= spacing / 2) with no line in a band, else the one with fewest lines in bands and the
    largest worst margin."""
    best = None
    k_max = int(spacing / 2 / step)
    for k in sorted(range(-k_max, k_max + 1), key=lambda k: (abs(k), k)):
        d = k * step
        lines = lines_at(d)
        ms = [margin(v, bands) for v in lines]
        bad = sum(1 for m in ms if m < 0)
        if not bad:
            return d, lines, True
        key = (-bad, min(ms))
        if best is None or key > best[0]:
            best = (key, d, lines)
    return best[1], best[2], False


def divided_positions(w1, w2, width, spacing):
    """(line centres, pocket, spacing used): w1..w2 (the walls) split into equal pockets with ribs of
    width between them, pocket + width as close to spacing as a whole number of pockets allows."""
    n = max(1, int(round((w2 - w1 + width) / spacing)))
    pocket = (w2 - w1 - (n - 1) * width) / n
    need(pocket > 0, '两墙之间放不下这么多筋')
    return [w1 + pocket + width / 2 + k * (pocket + width) for k in range(n - 1)], pocket, pocket + width


def layout_against_walls(rt, part, face, frame, lines, extent, spec):
    """Lines of each family laid out against the walls (spec.wall_layout), and a report with the
    resulting smallest gap of a rib to a wall running along it (slit_gap) for every line."""
    x0, x1, y0, y1 = extent
    walls = wall_loops(rt, part, face, frame, spec)
    wb = wall_bands(rt, face, frame, walls, spec)
    hb = hole_bands(rt, part, face, frame, spec)[0] if spec.avoid_holes else dict(A=[], B=[])
    out, report = dict(lines), dict(mode=WALL_MODES[spec.wall_layout], walls=len(walls))
    for fam, axis, lo, hi, second in (('A', 0, y0, y1, False), ('B', 1, x0, x1, True)):
        if not lines[fam]:
            continue
        spacing = spec.family(second)[0]
        if spec.wall_layout == 1:
            key = 'offset_b' if second else 'offset_a'
            at = lambda d, key=key, lo=lo, hi=hi, second=second: offsets(
                lo, hi, replace(spec, **{key: getattr(spec, key) + d}), second)
            shift, new, clear = shifted_layout(at, merge_intervals(wb[fam] + hb[fam]), spacing)
            row = dict(shift_mm=shift, clear_of_bands=clear)
        else:
            new, pocket, used = divided_positions(lo, hi, spec.width, spacing)
            row = dict(pocket_mm=pocket, spacing_used_mm=used, walls_at=[lo, hi])
        gaps = [slit_gap(rt, face, frame, axis, v, walls, spec) for v in new]
        row.update(lines=len(new), too_close=sum(1 for g in gaps if g < spec.clearance - 1e-9),
                   min_gap_mm=min(gaps) if gaps else None)
        out[fam], report[fam] = new, row
    return out, report

