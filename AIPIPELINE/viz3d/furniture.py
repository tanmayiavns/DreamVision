"""Rule-based furniture placement for the 3D viewer.  Put in AIPIPELINE/viz3d/.

ResPlan contains no furniture, so this is illustrative: simple heuristics place items
by room type and size. Every item must lie fully inside its room, items never overlap
(except rugs, and chairs tucked under tables), and nothing blocks a door; tall items
also keep clear of windows.

Each item is a dict {k: kind, x, y: centre (m), w, d: size along / across the item,
ry: rotation about the vertical axis for three.js, room: room index}. In the item's
own frame +z is the FRONT (the side facing the room) and -z is the back (the wall).
"""
import math
from collections import namedtuple

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

Placed = namedtuple("Placed", "fp cx cy n")


# ------------------------------------------------------------------- geometry --
def footprint(cx, cy, w, d, n):
    """Rectangle w (along the wall) x d (away from it), front direction n."""
    u = (n[1], -n[0])
    hw, hd = w / 2, d / 2
    return Polygon([(cx - u[0] * hw - n[0] * hd, cy - u[1] * hw - n[1] * hd),
                    (cx + u[0] * hw - n[0] * hd, cy + u[1] * hw - n[1] * hd),
                    (cx + u[0] * hw + n[0] * hd, cy + u[1] * hw + n[1] * hd),
                    (cx - u[0] * hw + n[0] * hd, cy - u[1] * hw + n[1] * hd)])


def edges(poly):
    """[(p, q, length, tangent, inward normal)] for every wall segment of a room."""
    pts = list(poly.exterior.coords)[:-1]
    out = []
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        if L < 0.3:
            continue
        t = ((q[0] - p[0]) / L, (q[1] - p[1]) / L)
        for n in ((-t[1], t[0]), (t[1], -t[0])):
            mid = ((p[0] + q[0]) / 2 + n[0] * 0.15, (p[1] + q[1]) / 2 + n[1] * 0.15)
            if poly.contains(Point(mid)):
                out.append((p, q, L, t, n))
                break
    return out


def frange(a, b, step):
    x = a
    while x <= b + 1e-9:
        yield x
        x += step


class RoomCtx:
    def __init__(self, idx, rtype, poly, door_zone, win_zone, doors):
        self.idx, self.type, self.poly = idx, rtype, poly
        self.outer = poly.buffer(0.001)
        self.door_zone, self.win_zone, self.doors = door_zone, win_zone, doors
        self.edges = edges(poly)
        self.items, self.occupied = [], []

    def record(self, kind, cx, cy, w, d, n):
        return {"k": kind, "x": round(cx, 3), "y": round(cy, 3), "w": round(w, 3), "d": round(d, 3),
                "ry": round(math.atan2(n[0], -n[1]), 4), "room": self.idx}

    def fits(self, fp, tall=False):
        if not self.outer.contains(fp):
            return False
        if fp.intersects(self.door_zone) or (tall and fp.intersects(self.win_zone)):
            return False
        small = fp.buffer(-0.01)
        return not any(small.intersects(o) for o in self.occupied)

    def commit(self, kind, cx, cy, w, d, n, solid=True):
        fp = footprint(cx, cy, w, d, n)
        self.items.append(self.record(kind, cx, cy, w, d, n))
        if solid:
            self.occupied.append(fp)
        return Placed(fp, cx, cy, n)

    def front_rect(self, cx, cy, w, d, n, depth):
        return footprint(cx + n[0] * (d / 2 + depth / 2), cy + n[1] * (d / 2 + depth / 2), w, depth, n)

    def free_front(self, cx, cy, w, d, n, depth=1.0):
        rect = self.front_rect(cx, cy, w, d, n, depth)
        free = rect.intersection(self.poly)
        for o in self.occupied:
            free = free.difference(o)
        return free.area / rect.area if rect.area else 0.0

    def against_wall(self, kind, w, d, *, tall=False, align="center", front=0.0, avoid=None,
                     near=None, edge_ok=None, prefer_long=True, solid=True):
        """Best valid placement of an item with its back to a wall, or None."""
        best, best_score = None, -1e9
        for p, q, L, t, n in self.edges:
            if L < w + 0.1 or (edge_ok and not edge_ok(n, L)):
                continue
            lo, hi = w / 2 + 0.04, L - w / 2 - 0.04
            if hi < lo:
                continue
            if align == "corner":
                offs = [lo, hi]
            elif align == "start":
                offs = [lo]
            else:
                offs = sorted({round(L / 2, 3)} | {round(min(hi, max(lo, s)), 3) for s in frange(lo, hi, 0.25)},
                              key=lambda s: abs(s - L / 2))[:12]
            for s in offs:
                cx = p[0] + t[0] * s + n[0] * (d / 2 + 0.03)
                cy = p[1] + t[1] * s + n[1] * (d / 2 + 0.03)
                fp = footprint(cx, cy, w, d, n)
                if not self.fits(fp, tall):
                    continue
                if front:
                    rect = self.front_rect(cx, cy, w, d, n, front)
                    if self.poly.intersection(rect).area < 0.6 * rect.area:
                        continue
                score = 3 * self.free_front(cx, cy, w, d, n)
                score += 0.25 * min(L, 6) if prefer_long else 0
                score -= 0.4 * abs(s - L / 2) / L if align == "center" else 0
                if avoid is not None and not avoid.is_empty:
                    score += 0.4 * min(fp.distance(avoid), 4)
                if near is not None:
                    score -= 0.6 * min(math.hypot(cx - near[0], cy - near[1]), 6)
                if score > best_score:
                    best, best_score = (cx, cy, n), score
        if best is None:
            return None
        return self.commit(kind, best[0], best[1], w, d, best[2], solid)

    def run_along(self, modules):
        """Contiguous run of (kind, w, d) modules along one wall; all or nothing."""
        best, best_key = None, None
        for p, q, L, t, n in self.edges:
            for direction in (1, -1):
                s, placed, ok = (0.03 if direction == 1 else L - 0.03), [], True
                for kind, w, d in modules:
                    c = s + direction * w / 2
                    if c - w / 2 < -1e-6 or c + w / 2 > L + 1e-6:
                        ok = False
                        break
                    cx = p[0] + t[0] * c + n[0] * (d / 2 + 0.03)
                    cy = p[1] + t[1] * c + n[1] * (d / 2 + 0.03)
                    fp = footprint(cx, cy, w, d, n)
                    if not self.fits(fp, tall=(kind == "fridge")) or any(fp.buffer(-0.01).intersects(o) for _, o, *_ in placed):
                        ok = False
                        break
                    placed.append((kind, fp, cx, cy, w, d, n))
                    s += direction * w
                if ok and placed:
                    key = (L, self.free_front(placed[0][2], placed[0][3], placed[0][4], placed[0][5], n, 1.0))
                    if best_key is None or key > best_key:
                        best, best_key = placed, key
        if not best:
            return False
        for kind, fp, cx, cy, w, d, n in best:
            self.commit(kind, cx, cy, w, d, n)
        return True


# ------------------------------------------------------------------ room types --
def furnish_bedroom(r, big):
    a = r.poly.area
    bw, bd = (1.6, 2.0) if (a >= 12 or big and a >= 10) else ((1.4, 1.9) if a >= 9 else (0.9, 1.9))
    bed = r.against_wall("bed", bw, bd, front=0.7)
    if bed is None:
        bw, bd = 0.9, 1.9
        bed = r.against_wall("bed", bw, bd, front=0.4)
    if bed:
        n = bed.n
        walk = footprint(bed.cx + n[0] * (bd / 2 + 0.3), bed.cy + n[1] * (bd / 2 + 0.3), bw, 0.6, n)
        r.occupied.append(walk)                                   # keep the walkway at the foot of the bed free
    # the wardrobe matters more than the nightstands, so it is placed first
    for width in ([1.8, 1.2, 0.9] if a >= 11 else [1.2, 0.9]):      # shrink / ignore windows if the wall is busy
        if any(r.against_wall("wardrobe", width, 0.6, tall=tall, align="corner", front=front,
                              avoid=bed.fp if bed else None, prefer_long=False)
               for front in (0.5, 0.0) for tall in (True, False)):
            break
    if bed:
        u = (n[1], -n[0])
        for sgn in (-1, 1):
            off = sgn * (bw / 2 + 0.28)
            cx = bed.cx + u[0] * off - n[0] * (bd / 2 - 0.2)
            cy = bed.cy + u[1] * off - n[1] * (bd / 2 - 0.2)
            if r.fits(footprint(cx, cy, 0.45, 0.4, n)):
                r.commit("nightstand", cx, cy, 0.45, 0.4, n)
        if a >= 12:
            rug = footprint(bed.cx + n[0] * 0.5, bed.cy + n[1] * 0.5, bw + 0.9, bd + 0.2, n)
            if r.outer.contains(rug):
                r.commit("rug", bed.cx + n[0] * 0.5, bed.cy + n[1] * 0.5, bw + 0.9, bd + 0.2, n, solid=False)
    if a >= 13:
        desk = r.against_wall("desk", 1.2, 0.6, align="center", front=0.8, avoid=bed.fp if bed else None)
        if desk:
            n = desk.n
            r.commit("chair", desk.cx + n[0] * 0.6, desk.cy + n[1] * 0.6, 0.45, 0.45, (-n[0], -n[1]))


def furnish_living(r):
    a = r.poly.area
    sofa = r.against_wall("sofa", 2.1 if a >= 14 else 1.8, 0.9, front=1.6)
    near = None
    if sofa:
        n = sofa.n
        near = (sofa.cx, sofa.cy)
        coffee = (sofa.cx + n[0] * 1.1, sofa.cy + n[1] * 1.1)
        if r.fits(footprint(coffee[0], coffee[1], 1.1, 0.6, n)):
            r.commit("coffee_table", coffee[0], coffee[1], 1.1, 0.6, n)
        rug_c = (sofa.cx + n[0] * 1.45, sofa.cy + n[1] * 1.45)
        if r.outer.contains(footprint(rug_c[0], rug_c[1], 2.4, 1.8, n)):
            r.commit("rug", rug_c[0], rug_c[1], 2.4, 1.8, n, solid=False)
        opposite = lambda en, L: en[0] * n[0] + en[1] * n[1] < -0.9 and L >= 1.4
        other = lambda en, L: not (en[0] * n[0] + en[1] * n[1] > 0.9) and L >= 1.4       # any wall but the sofa's
        for width, ok in ((1.6, opposite), (1.2, opposite), (1.4, other), (1.2, other)):
            if r.against_wall("tv_unit", width, 0.4, edge_ok=ok, near=near, prefer_long=False):
                break
    if a >= 26:
        dining_set(r, near)
    r.against_wall("plant", 0.4, 0.4, tall=True, align="corner", prefer_long=False)


def dining_set(r, avoid_pt):
    zone = r.poly.buffer(-0.9)
    if zone.is_empty:
        return
    minx, miny, maxx, maxy = zone.bounds
    best, best_score = None, -1e9
    for n in ((0.0, 1.0), (1.0, 0.0)):
        for x in frange(minx, maxx, 0.3):
            for y in frange(miny, maxy, 0.3):
                fp = footprint(x, y, 1.8, 2.0, n)
                if not r.fits(fp):
                    continue
                score = min(math.hypot(x - avoid_pt[0], y - avoid_pt[1]), 6) if avoid_pt else 0
                score += 0.2 * min(fp.distance(r.poly.exterior), 2)
                if score > best_score:
                    best, best_score = (x, y, n), score
    if not best:
        return
    x, y, n = best
    r.commit("dining_table", x, y, 1.6, 0.9, n)
    u = (n[1], -n[0])
    for side in (1, -1):
        for off in (-0.4, 0.4):
            cx, cy = x + n[0] * 0.55 * side + u[0] * off, y + n[1] * 0.55 * side + u[1] * off
            r.items.append(r.record("chair", cx, cy, 0.45, 0.45, (-n[0] * side, -n[1] * side)))


def furnish_kitchen(r):
    C, S, ST, F = ("counter", 0.6, 0.6), ("sink", 1.0, 0.6), ("stove", 0.6, 0.6), ("fridge", 0.75, 0.7)
    for modules in ([F, C, S, C, ST, C], [F, S, ST, C], [S, ST, C], [S, ST], [S]):
        if r.run_along(modules):
            break
    if r.poly.area >= 9:
        r.run_along([C, C, C]) or r.run_along([C, C])


def furnish_bathroom(r):
    a = r.poly.area
    if a >= 3.5:
        sw = 0.9 if a >= 4.5 else 0.8
        r.against_wall("shower", sw, sw, align="corner", avoid=r.doors, prefer_long=False)
    wc = r.against_wall("wc", 0.4, 0.7, front=0.5, prefer_long=False) or r.against_wall("wc", 0.4, 0.7)
    r.against_wall("basin", 0.55, 0.45, prefer_long=False) or r.against_wall("basin", 0.45, 0.4)


def furnish_balcony(r):
    if r.poly.area < 3:
        return
    table = r.against_wall("side_table", 0.55, 0.55, align="center", prefer_long=True)
    if table:
        n = table.n
        u = (n[1], -n[0])
        for off in (-0.4, 0.4):
            cx, cy = table.cx + n[0] * 0.65 + u[0] * off, table.cy + n[1] * 0.65 + u[1] * off
            if r.fits(footprint(cx, cy, 0.45, 0.45, (-n[0], -n[1]))):
                r.commit("chair", cx, cy, 0.45, 0.45, (-n[0], -n[1]))
    r.against_wall("plant", 0.4, 0.4, align="corner", prefer_long=False)


# ----------------------------------------------------------------------- API --
def room_names(rooms):
    """['Living room', 'Master bedroom', 'Bedroom 2', 'Bathroom 1', ...] aligned with `rooms`."""
    names = [""] * len(rooms)
    beds = sorted([i for i, (t, _) in enumerate(rooms) if t == "bedroom"], key=lambda i: -rooms[i][1].area)
    for k, i in enumerate(beds):
        names[i] = "Master bedroom" if k == 0 else f"Bedroom {k + 1}"
    counts = {}
    label = {"living": "Living room", "kitchen": "Kitchen", "bathroom": "Bathroom", "balcony": "Balcony"}
    totals = {t: sum(1 for tt, _ in rooms if tt == t) for t in label}
    for i, (t, _) in enumerate(rooms):
        if t in label:
            counts[t] = counts.get(t, 0) + 1
            names[i] = label[t] + (f" {counts[t]}" if totals[t] > 1 else "")
    return [n or rooms[i][0].title() for i, n in enumerate(names)]


def furnish(rooms, doors=None, windows=None):
    """Furniture items for [(room_type, Polygon)]; `doors`/`windows` are shapely geometries or None."""
    doors = doors if doors is not None and not doors.is_empty else Polygon()
    windows = windows if windows is not None and not windows.is_empty else Polygon()
    door_zone, win_zone = doors.buffer(0.75), windows.buffer(0.2)
    big_bed = max((q.area for t, q in rooms if t == "bedroom"), default=0)
    items = []
    for i, (t, q) in enumerate(rooms):
        if q.geom_type != "Polygon" or q.is_empty:
            continue
        r = RoomCtx(i, t, q, door_zone, win_zone, doors)
        try:
            if t == "bedroom":
                furnish_bedroom(r, q.area == big_bed)
            elif t == "living":
                furnish_living(r)
            elif t == "kitchen":
                furnish_kitchen(r)
            elif t == "bathroom":
                furnish_bathroom(r)
            elif t == "balcony":
                furnish_balcony(r)
        except Exception:                        # never let decoration break the export
            r.items = [it for it in r.items]
        items += r.items
    return items
