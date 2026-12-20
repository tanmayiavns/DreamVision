"""Checkpoint for resplan_loader: why do the two scale estimates disagree, and do
the loaded plans look right in metres?

Put next to resplan_loader.py (AIPIPELINE/core/) and run:  python check_records.py
Saves records_check.png in the current folder.
"""
import math
import random
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly

from resplan_loader import WALL_M, build_records, load_plans, polys

plans = load_plans()

# ---- 1. diagnose the disagreement -------------------------------------------
ratios = []          # s_area / s_wall ; 1.0 means perfect agreement
rows = []
for p in plans:
    inner, area, wd = p.get("inner"), p.get("area"), p.get("wall_depth")
    if inner is None or inner.is_empty or not area or not wd or inner.area <= 0:
        continue
    r = math.sqrt(area / inner.area) / (WALL_M / wd)
    ratios.append(r)
    rows.append((r, p))

ratios.sort()
q = lambda f: ratios[min(len(ratios) - 1, int(len(ratios) * f))]
print("s_area / s_wall   (1.00 = the two estimates agree)")
print(f"  5th {q(.05):.2f}   25th {q(.25):.2f}   median {q(.5):.2f}   75th {q(.75):.2f}   95th {q(.95):.2f}")
print(f"  share above 1.15: {sum(r > 1.15 for r in ratios) / len(ratios):.0%}   "
      f"share below 0.87: {sum(r < 0.87 for r in ratios) / len(ratios):.0%}")


def has(p, k):
    return bool(polys(p.get(k)))


print("\nmedian ratio by feature (a big gap means `area` includes that feature):")
for key in ("balcony", "garden", "parking"):
    w = [r for r, p in rows if has(p, key)]
    wo = [r for r, p in rows if not has(p, key)]
    if len(w) > 20 and len(wo) > 20:
        print(f"  {key:8s} with: {st.median(w):.2f} (n={len(w)})   without: {st.median(wo):.2f} (n={len(wo)})")
for n in (1, 2, 3, 4):
    g = [r for r, p in rows if len(polys(p.get('bedroom'))) == n]
    if len(g) > 20:
        print(f"  {n} bedroom(s): median {st.median(g):.2f} (n={len(g)})")

# ---- 2. draw a few loaded plans in metres -----------------------------------
records, _ = build_records(plans)
good = [r for r in records.values() if r.scale_ok]
picks = random.Random(5).sample(good, min(6, len(good)))
colors = {"living": "#f6c667", "kitchen": "#e8846b", "bedroom": "#7bb3e0",
          "bathroom": "#a3d9c9", "balcony": "#cfcfcf", "garden": "#b5e0a0", "parking": "#999999"}

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, rec in zip(axes.flat, picks):
    ax.add_patch(MplPoly(list(rec.boundary.exterior.coords), fill=False, edgecolor="k", linewidth=2))
    for rtype, poly in rec.rooms:
        ax.add_patch(MplPoly(list(poly.exterior.coords), facecolor=colors[rtype],
                             edgecolor="k", linewidth=0.6, alpha=0.85))
        c = poly.representative_point()
        ax.text(c.x, c.y, f"{rtype[:4]}\n{poly.area:.0f}m²", ha="center", va="center", fontsize=7)
    for fd in polys(rec.front_door):
        ax.add_patch(MplPoly(list(fd.exterior.coords), facecolor="red", edgecolor="red"))
    x0, y0, x1, y1 = rec.boundary.bounds
    ax.set_xlim(x0 - 1, x1 + 1)
    ax.set_ylim(y0 - 1, y1 + 1)
    ax.set_aspect("equal")
    ax.set_title(f"id {rec.id}  listed area {rec.area_m2:.0f} m²  "
                 f"footprint {rec.boundary.area:.0f} m²", fontsize=9)
    ax.set_xlabel("metres")
fig.tight_layout()
fig.savefig("records_check.png", dpi=110)
print("\nSaved records_check.png  (red = front door)")
