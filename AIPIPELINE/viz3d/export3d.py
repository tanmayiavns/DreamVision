"""2D layouts -> 3D scene data + a self-contained Three.js viewer (viewer.html).

Put export3d.py, furniture.py and viewer_template.html together in AIPIPELINE/viz3d/.
The generator calls export_viewer() for you.

How the 3D model is built (plan coordinates are metres, +y = north):
  * walls  = plot outline (thickened) minus the rooms minus the open "other" areas.
             The gaps ResPlan leaves between rooms ARE the walls.
  * doors / windows from the dataset cut openings; windows keep a 0.9 m sill and get
    translucent glass, everything keeps a lintel above 2.1 m.
  * furniture is placed by simple rules (furniture.py); the dataset has none.
  * the page (viewer_template.html) adds textures, shadows, room picking, a Vastu
    overlay, a walkthrough mode and image export.
Three.js (r128) is loaded from a CDN, so the viewer needs an internet connection.
"""
import json
import math
from pathlib import Path

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from furniture import furnish, room_names

WALL_H, SILL, HEAD = 3.0, 0.9, 2.1      # wall height, window sill, door/window head (m)
WALL_OUT = 0.15                          # thickness added outside the plot outline (m)
VOID_MIN = 1.5                           # open areas smaller than this become solid (m2)
TEMPLATE = Path(__file__).with_name("viewer_template.html")


def polys(g):
    if g is None or g.is_empty:
        return []
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1e-4]


def rings(g):
    r = lambda pts: [[round(x, 3), round(y, 3)] for x, y in pts]
    return [{"outer": r(q.exterior.coords[:-1]), "holes": [r(h.coords[:-1]) for h in q.interiors]}
            for q in polys(g)]


def union(geoms):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    return unary_union(geoms) if geoms else Polygon()


def entry_and_start(res, plot, vastu):
    """Entrance marker and a first-person start point just inside the front door."""
    door = res.get("door")
    if door is None or door.is_empty:
        return None, None
    c, pc = door.centroid, plot.centroid
    dx, dy = pc.x - c.x, pc.y - c.y
    length = math.hypot(dx, dy) or 1.0
    dx, dy = dx / length, dy / length
    sx, sy = c.x + dx * 1.0, c.y + dy * 1.0
    if not plot.contains(Point(sx, sy)):
        sx, sy = c.x + dx * 0.5, c.y + dy * 0.5
        if not plot.contains(Point(sx, sy)):
            rp = plot.representative_point()
            sx, sy = rp.x, rp.y
    ent = dict((vastu or {}).get("entrance") or {}, x=round(c.x, 3), y=round(c.y, 3))
    return ent, [round(sx, 3), round(sy, 3), round(dx, 3), round(dy, 3)]


def scene_from_result(res, plot, title="layout", info="", vastu=None, north_deg=90.0):
    rooms = res["rooms"]
    room_union = union([q for _, q in rooms])
    open_areas = union([g for g in polys(plot.difference(room_union.buffer(0.2)))
                        if g.area >= VOID_MIN])
    walls = plot.buffer(WALL_OUT).difference(room_union).difference(open_areas)
    all_doors = union([res.get("doors"), res.get("door")])
    windows = union([res.get("windows")])
    openings = union([all_doors, windows])

    names = room_names(rooms)
    rooms_out = []
    for i, (t, q) in enumerate(rooms):
        rg = rings(q)
        if not rg:
            continue
        x0, y0, x1, y1 = q.bounds
        rp = q.representative_point()
        d = dict(rg[0], i=i, type=t, name=names[i], area=round(q.area, 1),
                 c=[round(rp.x, 2), round(rp.y, 2)], size=[round(x1 - x0, 2), round(y1 - y0, 2)])
        v = ((vastu or {}).get("rooms") or {}).get(i)
        if v:
            d["vastu"] = v
        rooms_out.append(d)
    entrance, start = entry_and_start(res, plot, vastu)
    return {
        "title": title, "info": info, "H": WALL_H, "SILL": SILL, "HEAD": HEAD, "north": north_deg,
        "bounds": [round(v, 3) for v in plot.buffer(WALL_OUT).bounds],
        "centre": [round(plot.centroid.x, 3), round(plot.centroid.y, 3)],
        "plot": rings(plot)[0],
        "rooms": rooms_out,
        "voids": rings(open_areas),
        "full": rings(walls.difference(openings)),
        "sill": rings(walls.intersection(windows)),
        "lintel": rings(walls.intersection(openings)),
        "glass": rings(walls.intersection(windows)),
        "furniture": furnish(rooms, all_doors, windows),
        "entrance": entrance, "start": start,
    }


def export_viewer(results, plot, path="viewer.html", vastu_fn=None, north_deg=90.0):
    scenes = []
    for i, r in enumerate(results, 1):
        scenes.append(scene_from_result(
            r, plot, title=f"#{i}  plan {r['id']}",
            info=f"fit {r['fit']:.2f}  |  scale {r['sq']:.2f}  |  Vastu {r['vastu']:.2f}",
            vastu=vastu_fn(r) if vastu_fn else None, north_deg=north_deg))
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(scenes))
    Path(path).write_text(html, encoding="utf-8")
    return path
