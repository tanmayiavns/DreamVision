"""ResPlan loader: pickle -> clean, metre-scaled PlanRecords, with id-based splits.

Put this file in AIPIPELINE/core/ and run:   python resplan_loader.py
It reads  AIPIPELINE/data/resplan/raw/{ResPlan.pkl, split.json}
and writes AIPIPELINE/data/resplan/processed/clean_index.json

Findings it builds on (from exploring the data):
  * coordinates live on a 256-unit canvas, scaled per plan
  * split.json holds plan `id` values, NOT list positions
  * net_area is unreliable and is not used
  * scale hypothesis: s = sqrt(area / inner.area)  and  s = 0.2286 / wall_depth
    (9-inch wall) should agree; plans where they don't are flagged uncertain
"""
import json
import math
import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from shapely.affinity import scale as shp_scale
from shapely.ops import unary_union

RAW = Path(__file__).resolve().parents[1] / "data" / "resplan" / "raw"
OUT = RAW.parent / "processed"

ROOM_TYPES = ["living", "kitchen", "bedroom", "bathroom", "balcony", "garden", "parking"]
REQUIRED = ["living", "kitchen", "bedroom", "bathroom", "front_door", "inner"]
WALL_M = 0.2286          # hypothesis: wall_depth is a 9-inch wall
AGREE_TOL = 0.25         # max relative disagreement between the two scale estimates
                         # (disagreement is symmetric noise centred on 1.0; see check_records.py)


def polys(g):
    """All non-empty Polygon parts of a shapely geometry (or None)."""
    if g is None or g.is_empty:
        return []
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]


@dataclass
class PlanRecord:
    id: int
    scale: float          # metres per canvas unit
    scale_ok: bool        # both scale estimates agree
    area_m2: float
    boundary: object      # shapely Polygon, metres (outline of `inner`)
    rooms: list           # [(room_type, Polygon)] metres
    front_door: object    # shapely geometry, metres
    graph: object         # networkx graph from the dataset
    doors: object = None  # shapely geometry, metres (None if the plan has none)
    windows: object = None


def to_record(p):
    """Return (PlanRecord, None) or (None, reason_it_was_dropped)."""
    for k in REQUIRED:
        if not polys(p.get(k)):
            return None, f"missing {k}"
    # `area` includes outdoor space for these, which inflates the scale estimate
    if polys(p.get("garden")) or polys(p.get("parking")):
        return None, "garden/parking"
    inner = p["inner"]
    area, wd = p.get("area"), p.get("wall_depth")
    if not area or area <= 0 or inner.area <= 0:
        return None, "bad area"

    s_area = math.sqrt(area / inner.area)
    s_wall = WALL_M / wd if wd and wd > 0 else None
    ok = s_wall is not None and abs(s_area / s_wall - 1) <= AGREE_TOL
    s = (s_area + s_wall) / 2 if ok else s_area

    def sc(g):
        return shp_scale(g, s, s, origin=(0, 0))

    def opt(key):
        parts = polys(p.get(key))
        return sc(unary_union(parts)) if parts else None

    outline = max(polys(unary_union(polys(inner))), key=lambda q: q.area)
    rooms = [(t, sc(q)) for t in ROOM_TYPES for q in polys(p.get(t))]
    return PlanRecord(
        id=p["id"], scale=s, scale_ok=ok, area_m2=area,
        boundary=sc(outline), rooms=rooms,
        front_door=sc(unary_union(polys(p["front_door"]))),
        graph=p.get("graph"), doors=opt("door"), windows=opt("window"),
    ), None


def load_plans(raw=RAW):
    with open(raw / "ResPlan.pkl", "rb") as f:   # trusted official release only
        return pickle.load(f)


def load_splits(raw=RAW):
    with open(raw / "split.json") as f:
        return {k: set(v) for k, v in json.load(f).items()}   # values are plan ids


def build_records(plans):
    records, dropped = {}, Counter()
    for p in plans:
        rec, why = to_record(p)
        if rec is None:
            dropped[why] += 1
        else:
            records[rec.id] = rec
    return records, dropped


def pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(len(vals) * q))]


if __name__ == "__main__":
    plans = load_plans()
    splits = load_splits()
    ids = [p["id"] for p in plans]
    print(f"{len(plans)} plans, {len(set(ids))} unique ids")

    records, dropped = build_records(plans)
    print(f"\nkept {len(records)}, dropped {sum(dropped.values())}: {dict(dropped)}")

    ok = [r for r in records.values() if r.scale_ok]
    print(f"scale estimates agree (within {AGREE_TOL:.0%}): {len(ok)} of {len(records)} "
          f"({len(ok) / max(1, len(records)):.0%})")
    if ok:
        sizes = [max(r.boundary.bounds[2] - r.boundary.bounds[0],
                     r.boundary.bounds[3] - r.boundary.bounds[1]) for r in ok]
        print(f"longest side of the house, metres  5th/50th/95th pct: "
              f"{pct(sizes, .05):.1f} / {pct(sizes, .5):.1f} / {pct(sizes, .95):.1f}")
        beds = Counter(sum(1 for t, _ in r.rooms if t == "bedroom") for r in ok)
        print(f"bedrooms per plan: {dict(sorted(beds.items()))}")

    # leakage checks
    names = ["train", "val", "test"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if splits.get(a) and splits.get(b):
                print(f"overlap {a}/{b}: {len(splits[a] & splits[b])} ids")
    heldout = splits.get("val", set()) | splits.get("test", set())
    aug = splits.get("augmented", set())
    guess = sum(1 for i in aug if i % 100000 in heldout)
    print(f"augmented ids whose (id mod 100000) equals a val/test id: {guess} of {len(aug)} "
          f"(only a guess at how augmented ids are built; check the README)")

    OUT.mkdir(parents=True, exist_ok=True)
    index = {name: sorted(i for i in ids_ if i in records and records[i].scale_ok)
             for name, ids_ in splits.items()}
    index["scale_uncertain"] = sorted(i for i, r in records.items() if not r.scale_ok)
    with open(OUT / "clean_index.json", "w") as f:
        json.dump(index, f)
    print("\nclean ids per split:", {k: len(v) for k, v in index.items()})
    print(f"wrote {OUT / 'clean_index.json'}")
