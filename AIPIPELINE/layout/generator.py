"""Retrieval generator: plot polygon + requirements -> ranked 2D layouts.

Put in AIPIPELINE/layout/ and run, e.g.:
    python generator.py --width 14 --depth 10 --bedrooms 2
    python generator.py --width 15 --depth 11 --shape L --bedrooms 3 --bathrooms 2

Needs AIPIPELINE/data/resplan/processed/clean_index.json (from resplan_loader.py).
First run builds a cached library of train plans (takes a minute or two).

The plot polygon is the BUILDABLE building outline in metres (not the land with
setbacks). North is up (+y) by default; change with --north.
"""
import argparse
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from resplan_loader import OUT, build_records, load_plans, polys

LIB = OUT / "library.pkl"
SYMS = [(k, m) for m in (False, True) for k in range(4)]   # 4 rotations x mirror
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

# Placeholder Vastu rules: role -> (weight, preferred sectors, acceptable sectors).
# Verify against a reliable Vastu source before treating results as final.
VASTU = {
    "kitchen":        (2.0, {"SE"}, {"NW"}),
    "master_bedroom": (2.0, {"SW"}, {"S", "W"}),
    "bedroom":        (1.0, {"W", "NW"}, {"S", "N"}),
    "living":         (1.0, {"N", "NE", "E"}, {"NW"}),
    "bathroom":       (1.0, {"NW", "W"}, {"S"}),
    "entrance":       (1.5, {"N", "NE", "E"}, set()),
}
# Placeholder minimum areas in m2 (tune as you like).
MIN_AREA = {"living": 9.0, "kitchen": 4.5, "bedroom": 7.5, "bathroom": 1.8}
# Placeholder maximums: reject stretched-out rooms and mislabelled data (e.g. a 15 m2 "bathroom").
MAX_AREA = {"bedroom": 25.0, "bathroom": 8.0, "kitchen": 20.0}
DUP_THRESHOLD = 0.75     # results more similar than this (0..1) count as near-duplicates
MIN_BALCONY = 2.5        # drop balcony slivers left over from clipping
COLORS = {"living": "#f6c667", "kitchen": "#e8846b", "bedroom": "#7bb3e0",
          "bathroom": "#a3d9c9", "balcony": "#cfcfcf"}


# ------------------------------------------------------------ geometry safety --
def valid(g):
    """Repair self-intersecting geometry (some ResPlan rooms are invalid)."""
    return g if g is None or g.is_empty or g.is_valid else make_valid(g)


def safe_op(op, a, b):
    """a.intersection(b) / a.union(b), repairing invalid inputs instead of crashing."""
    try:
        return getattr(a, op)(b)
    except Exception:
        try:
            return getattr(valid(a), op)(valid(b))
        except Exception:
            return Polygon()


# ------------------------------------------------------------------ library --
def build_library(force=False):
    if LIB.exists() and not force:
        with open(LIB, "rb") as f:
            return pickle.load(f)
    with open(OUT / "clean_index.json") as f:
        keep = set(json.load(f)["train"])          # train split only
    plans = [p for p in load_plans() if p["id"] in keep]
    records, _ = build_records(plans)
    lib = []
    for r in records.values():
        r.graph = None                              # keep the cache small
        x0, y0, x1, y1 = r.boundary.bounds
        lib.append({"rec": r, "w": x1 - x0, "h": y1 - y0,
                    "n_bed": sum(t == "bedroom" for t, _ in r.rooms),
                    "n_bath": sum(t == "bathroom" for t, _ in r.rooms)})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LIB, "wb") as f:
        pickle.dump(lib, f)
    return lib


# ---------------------------------------------------------------- transform --
def make_transform(boundary, plot_bounds, sym):
    """Rotate/mirror a record by `sym`, then stretch its bbox onto the plot bbox."""
    k, mirror = sym
    bx0, by0, bx1, by1 = boundary.bounds
    c = ((bx0 + bx1) / 2, (by0 + by1) / 2)

    def base(g):
        if mirror:
            g = affinity.scale(g, -1, 1, origin=c)
        return affinity.rotate(g, 90 * k, origin=c) if k else g

    x0, y0, x1, y1 = base(boundary).bounds
    px0, py0, px1, py1 = plot_bounds
    sx, sy = (px1 - px0) / (x1 - x0), (py1 - py0) / (y1 - y0)

    def tf(g):
        g = affinity.translate(base(g), -x0, -y0)
        g = affinity.scale(g, sx, sy, origin=(0, 0))
        return affinity.translate(g, px0, py0)
    return tf


def retrieve(lib, plot, n_bed, n_bath=None, top_k=300, scale_range=(0.65, 1.55), syms=SYMS):
    px0, py0, px1, py1 = plot.bounds
    pw, ph = px1 - px0, py1 - py0
    lo, hi = scale_range
    cands = []
    for item in lib:
        if item["n_bed"] != n_bed:
            continue
        if n_bath is not None and not (n_bath <= item["n_bath"] <= n_bath + 1):
            continue
        for sym in syms:
            wr, hr = (item["h"], item["w"]) if sym[0] % 2 else (item["w"], item["h"])
            if not (lo <= pw / wr <= hi and lo <= ph / hr <= hi):
                continue                                   # too much distortion
            tf = make_transform(item["rec"].boundary, plot.bounds, sym)
            b = tf(item["rec"].boundary)
            union = safe_op("union", plot, b).area
            if union > 0:
                iou = safe_op("intersection", plot, b).area / union
                # 1.0 = no stretching; drops as the plan has to be stretched more
                sq = math.exp(-(abs(math.log(pw / wr)) + abs(math.log(ph / hr))))
                cands.append((iou, sq, item, sym, tf))
    cands.sort(key=lambda c: -(c[0] * c[1]))
    return cands[:top_k]


def place(item, tf, plot):
    rooms = []
    for t, g in item["rec"].rooms:
        for q in polys(safe_op("intersection", valid(tf(g)), plot)):
            if q.area >= (MIN_BALCONY if t == "balcony" else 1.0):
                rooms.append((t, q))
    rec = item["rec"]
    doors = tf(rec.doors) if getattr(rec, "doors", None) is not None else None
    windows = tf(rec.windows) if getattr(rec, "windows", None) is not None else None
    door = tf(rec.front_door)
    if not door.is_empty:                     # snap the door onto the real plot outline
        edge = plot.exterior
        door = edge.interpolate(edge.project(door.centroid)).buffer(0.5)
    return rooms, door, doors, windows


# ---------------------------------------------------------------- evaluation --
def hard_issues(rooms, n_bed):
    issues = []
    for t, minimum in MIN_AREA.items():
        areas = [q.area for tt, q in rooms if tt == t]
        if not areas:
            issues.append(f"no {t}")
            continue
        for a in ([max(areas)] if t in ("living", "kitchen") else areas):
            if a < minimum:
                issues.append(f"{t} {a:.1f} m2 < {minimum}")
    for t, maximum in MAX_AREA.items():
        for tt, q in rooms:
            if tt == t and q.area > maximum:
                issues.append(f"{t} {q.area:.0f} m2 > {maximum}")
    if sum(t == "bedroom" for t, _ in rooms) != n_bed:
        issues.append("bedroom count changed")
    return issues


def sector(point, centre, north_deg=90.0):
    dx, dy = point.x - centre.x, point.y - centre.y
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return "C"
    bearing = (north_deg - math.degrees(math.atan2(dy, dx))) % 360
    return SECTORS[int(round(bearing / 45)) % 8]


def vastu_score(rooms, front_door, plot, north_deg=90.0):
    centre = plot.centroid
    beds = [q for t, q in rooms if t == "bedroom"]
    master = max(beds, key=lambda q: q.area) if beds else None
    groups, detail = defaultdict(list), []

    def add(role, geom):
        if role not in VASTU:
            return
        _, pref, ok = VASTU[role]
        sec = sector(geom.centroid, centre, north_deg)
        s = 1.0 if sec in pref else 0.5 if sec in ok else 0.0
        groups[role].append(s)
        detail.append(f"{role}@{sec}")

    for t, q in rooms:
        add("master_bedroom" if q is master else t, q)
    if front_door is not None and not front_door.is_empty:
        add("entrance", front_door)
    num = sum(VASTU[r][0] * (sum(v) / len(v)) for r, v in groups.items())
    den = sum(VASTU[r][0] for r in groups)
    return (num / den if den else 0.0), detail


def similarity(a, b):
    """Mean overlap (IoU) of the living/kitchen/bedroom/bathroom areas of two results."""
    ious = []
    for t in a["sig"]:
        u = safe_op("union", a["sig"][t], b["sig"][t]).area
        ious.append(safe_op("intersection", a["sig"][t], b["sig"][t]).area / u if u else 1.0)
    return sum(ious) / len(ious)


def vastu_rooms(rooms, front_door, plot, north_deg=90.0):
    """Per-room Vastu verdicts for the 3D viewer: {'rooms': {room index: info}, 'entrance': info or None}.
    Uses the same rules as vastu_score (kept separate so the evaluated scorer is untouched)."""
    centre = plot.centroid
    beds = [(i, q) for i, (t, q) in enumerate(rooms) if t == "bedroom"]
    master = max(beds, key=lambda b: b[1].area)[0] if beds else None

    def info(role, geom):
        _, pref, ok = VASTU[role]
        sec = sector(geom.centroid, centre, north_deg)
        return {"role": role, "sector": sec, "verdict": 1.0 if sec in pref else 0.5 if sec in ok else 0.0,
                "ideal": sorted(pref)}

    out = {}
    for i, (t, q) in enumerate(rooms):
        role = "master_bedroom" if i == master else t
        if role in VASTU:
            out[i] = info(role, q)
    entrance = info("entrance", front_door) if front_door is not None and not front_door.is_empty else None
    return {"rooms": out, "entrance": entrance}


def signature(rooms):
    """Union of the living/kitchen/bedroom/bathroom areas, used to compare layouts."""
    return {t: unary_union([valid(q) for tt, q in rooms if tt == t] or [Polygon()])
            for t in ("living", "kitchen", "bedroom", "bathroom")}


def evaluate_candidates(lib, plot, n_bed, n_bath=None, north_deg=90.0, syms=SYMS, top_k=300):
    """Retrieve, place, constraint-check and Vastu-score candidates (no ranking yet)."""
    out = []
    for iou, sq, item, sym, tf in retrieve(lib, plot, n_bed, n_bath, top_k=top_k, syms=syms):
        rooms, fd, doors, windows = place(item, tf, plot)
        if hard_issues(rooms, n_bed):
            continue
        v, detail = vastu_score(rooms, fd, plot, north_deg)
        out.append(dict(id=item["rec"].id, sym=sym, fit=iou, sq=sq, vastu=v, rooms=rooms,
                        door=fd, doors=doors, windows=windows, detail=detail,
                        sig=signature(rooms)))
    return out


def rank(cands, top_n=6, weights=(0.4, 0.2, 0.4), key=None):
    """Best orientation per plan, then a greedy pick that skips near-duplicates.
    weights = (fit, scale quality, Vastu); `key(candidate)` overrides the score."""
    score = key or (lambda r: weights[0] * r["fit"] + weights[1] * r["sq"] + weights[2] * r["vastu"])
    best = {}
    for r in cands:
        r = dict(r, final=score(r))
        if r["id"] not in best or r["final"] > best[r["id"]]["final"]:
            best[r["id"]] = r
    chosen = []
    for r in sorted(best.values(), key=lambda r: -r["final"]):
        if all(similarity(r, c) < DUP_THRESHOLD for c in chosen):
            chosen.append(r)
        if len(chosen) == top_n:
            break
    return chosen


def generate(lib, plot, n_bed, n_bath=None, north_deg=90.0, top_n=6):
    return rank(evaluate_candidates(lib, plot, n_bed, n_bath, north_deg), top_n)


# -------------------------------------------------------------------- render --
def render(results, plot, path="top_layouts.png"):
    n = len(results)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5 * rows), squeeze=False)
    x0, y0, x1, y1 = plot.bounds
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, r) in enumerate(zip(axes.flat, results), 1):
        ax.axis("on")
        ax.add_patch(MplPoly(list(plot.exterior.coords), fill=False, edgecolor="k", linewidth=2))
        used = unary_union([q for _, q in r["rooms"]]).buffer(0.2)   # ignore thin wall gaps
        for g in polys(plot.difference(used)):
            if g.area >= 1.5:                                         # unassigned space
                ax.add_patch(MplPoly(list(g.exterior.coords), facecolor="#eeeeee",
                                     edgecolor="#999999", hatch="//", linewidth=0.5))
                c = g.representative_point()
                ax.text(c.x, c.y, "other", ha="center", va="center", fontsize=6, color="#666666")
        for t, q in r["rooms"]:
            ax.add_patch(MplPoly(list(q.exterior.coords), facecolor=COLORS.get(t, "#ddd"),
                                 edgecolor="k", linewidth=0.6, alpha=0.9))
            c = q.representative_point()
            ax.text(c.x, c.y, f"{t[:4]}\n{q.area:.0f}m²", ha="center", va="center", fontsize=7)
        if r["door"] is not None and not r["door"].is_empty:
            for d in polys(r["door"]):
                ax.add_patch(MplPoly(list(d.exterior.coords), facecolor="red", edgecolor="red"))
        ax.annotate("N", xy=(x1 + 0.6, y1), xytext=(x1 + 0.6, y1 - 1.5),
                    arrowprops=dict(arrowstyle="->"), ha="center", fontsize=9)
        ax.set_xlim(x0 - 1, x1 + 2)
        ax.set_ylim(y0 - 1, y1 + 1)
        ax.set_aspect("equal")
        ax.set_title(f"#{i}  plan {r['id']}  fit {r['fit']:.2f}  scale {r['sq']:.2f}  Vastu {r['vastu']:.2f}", fontsize=9)
        ax.set_xlabel(" ".join(r["detail"][:8]), fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make_plot(width, depth, shape):
    if shape == "L":
        return Polygon([(0, 0), (width, 0), (width, depth * 0.6),
                        (width * 0.6, depth * 0.6), (width * 0.6, depth), (0, depth)])
    return Polygon([(0, 0), (width, 0), (width, depth), (0, depth)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-image", default=None,
                    help="drawing of the plot (dark outline on light background)")
    ap.add_argument("--width", type=float, default=None,
                    help="real width of the plot (bounding box). Default 14 m without an image")
    ap.add_argument("--depth", type=float, default=None,
                    help="real depth of the plot (bounding box). Default 10 m without an image")
    ap.add_argument("--area", type=float, default=None, help="real plot area (image mode only)")
    ap.add_argument("--unit", choices=["m", "ft"], default="m", help="unit of width/depth/area")
    ap.add_argument("--shape", choices=["rect", "L"], default="rect", help="plot shape without an image")
    ap.add_argument("--bedrooms", type=int, default=2)
    ap.add_argument("--bathrooms", type=int, default=None)
    ap.add_argument("--north", type=float, default=90.0, help="angle of north, degrees CCW from +x")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--out", default="top_layouts.png", help="output image name")
    ap.add_argument("--viewer", default="viewer.html", help="3D viewer file ('' to skip)")
    a = ap.parse_args()

    f = 0.3048 if a.unit == "ft" else 1.0
    lib = build_library(force=a.rebuild)
    if a.plot_image:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
        from plot_extractor import extract_plot
        ex = extract_plot(a.plot_image, a.width and a.width * f, a.depth and a.depth * f,
                          a.area and a.area * f * f, debug_path="plot_debug.png")
        plot = ex["polygon"]
        for n in ex["notes"]:
            print("note:", n)
        print("saved plot_debug.png  (check that the red outline matches your drawing)")
    else:
        plot = make_plot(a.width * f if a.width else 14.0, a.depth * f if a.depth else 10.0, a.shape)
    x0, y0, x1, y1 = plot.bounds
    print(f"library: {len(lib)} plans | plot {x1 - x0:.1f} x {y1 - y0:.1f} m, area {plot.area:.0f} m2 "
          f"({plot.area / 0.3048 ** 2:.0f} sq ft) | {a.bedrooms} bedrooms")
    results = generate(lib, plot, a.bedrooms, a.bathrooms, a.north, a.top)
    if not results:
        sys.exit("No layout passed the constraints. Try a different size or relax the requirements.")
    for i, r in enumerate(results, 1):
        print(f"#{i} plan {r['id']:>6}  fit {r['fit']:.2f}  scale {r['sq']:.2f}  vastu {r['vastu']:.2f}  "
              f"final {r['final']:.2f}  {' '.join(r['detail'])}")
    render(results, plot, a.out)
    print(f"saved {a.out}")
    if a.viewer:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viz3d"))
        from export3d import export_viewer
        export_viewer(results, plot, a.viewer, north_deg=a.north,
                      vastu_fn=lambda r: vastu_rooms(r["rooms"], r["door"], plot, a.north))
        print(f"saved {a.viewer}  (double-click to open the 3D view)")
