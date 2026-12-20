"""Dream Vision day-one skeleton.

Coordinates: feet, origin bottom-left, +x right, +y up.
north_deg: direction of compass North in plot coordinates, measured
counter-clockwise from +x (90 = North points up the page).
"""
import math
from dataclasses import dataclass, field

SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


@dataclass
class Plot:
    polygon: list              # [(x, y), ...] in feet
    north_deg: float = 90.0
    road_side: str = "S"       # compass side facing the road

    def bounds(self):
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return min(xs), min(ys), max(xs), max(ys)

    def center(self):
        x0, y0, x1, y1 = self.bounds()
        return (x0 + x1) / 2, (y0 + y1) / 2


@dataclass
class Room:
    type: str
    x: float
    y: float
    w: float
    h: float

    @property
    def centroid(self):
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def area(self):
        return self.w * self.h


@dataclass
class Layout:
    rooms: list
    source: str = "baseline"   # later: "graph2plan", "housegan++"
    scores: dict = field(default_factory=dict)


# ---------- geometry helpers ----------
def compass_sector(room, plot):
    """Which of the 8 compass sectors the room sits in, relative to plot centre."""
    cx, cy = plot.center()
    rx, ry = room.centroid
    dx, dy = rx - cx, ry - cy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return "C"  # centre (Brahmasthan)
    a = math.degrees(math.atan2(dy, dx))
    bearing = (plot.north_deg - a) % 360
    return SECTORS[int(round(bearing / 45)) % 8]


def overlaps(a, b):
    return not (a.x + a.w <= b.x or b.x + b.w <= a.x or
                a.y + a.h <= b.y or b.y + b.h <= a.y)


# ---------- baseline generator (replace/augment with Graph2Plan etc.) ----------
def baseline_layout(plot, requirements):
    """Slice the plot into two rows; split each row by requested area.
    requirements: [(room_type, area_sqft), ...]"""
    x0, y0, x1, y1 = plot.bounds()
    W, D = x1 - x0, y1 - y0
    half = (len(requirements) + 1) // 2
    rows = [requirements[:half], requirements[half:]]
    total = sum(a for _, a in requirements)
    rooms, y = [], y0
    for row in rows:
        if not row:
            continue
        row_area = sum(a for _, a in row)
        h = D * row_area / total
        x = x0
        for rtype, area in row:
            w = W * area / row_area
            rooms.append(Room(rtype, x, y, w, h))
            x += w
        y += h
    return Layout(rooms)


# ---------- evaluation ----------
MIN_AREA = {"bedroom": 100, "master_bedroom": 120, "kitchen": 70,
            "living": 120, "bathroom": 25, "pooja": 16, "dining": 80}

# (preferred sectors, acceptable sectors) -- placeholder rules: verify with a reliable Vastu source
VASTU = {
    "kitchen": (["SE"], ["NW"]),
    "master_bedroom": (["SW"], ["S", "W"]),
    "pooja": (["NE"], ["N", "E"]),
    "living": (["N", "NE", "E"], ["NW"]),
    "bathroom": (["NW", "W"], ["S"]),
    "bedroom": (["W", "NW"], ["S", "N"]),
    "dining": (["W"], ["E", "S"]),
}


def check_constraints(layout, plot):
    """Hard constraints: no overlaps, minimum areas."""
    issues = []
    for i, a in enumerate(layout.rooms):
        for b in layout.rooms[i + 1:]:
            if overlaps(a, b):
                issues.append(f"overlap: {a.type}/{b.type}")
        if a.area < MIN_AREA.get(a.type, 0):
            issues.append(f"{a.type} too small ({a.area:.0f} sqft)")
    return issues


def vastu_score(layout, plot):
    """Weighted preference score in [0, 1] plus per-room detail."""
    detail, total, n = {}, 0.0, 0
    for r in layout.rooms:
        if r.type not in VASTU:
            continue
        pref, ok = VASTU[r.type]
        sec = compass_sector(r, plot)
        s = 1.0 if sec in pref else 0.5 if sec in ok else 0.0
        detail[f"{r.type}@{sec}"] = s
        total += s
        n += 1
    return (total / n if n else 0.0), detail


def evaluate(layout, plot):
    issues = check_constraints(layout, plot)
    v, detail = vastu_score(layout, plot)
    layout.scores = {"hard_issues": issues, "vastu": round(v, 2), "detail": detail}
    return layout


# ---------- 2D render ----------
def render(layout, plot, path="layout.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in layout.rooms:
        ax.add_patch(Rectangle((r.x, r.y), r.w, r.h, fill=True,
                               alpha=0.3, edgecolor="k"))
        ax.text(*r.centroid, f"{r.type}\n{compass_sector(r, plot)}",
                ha="center", va="center", fontsize=8)
    x0, y0, x1, y1 = plot.bounds()
    ax.set_xlim(x0 - 2, x1 + 2)
    ax.set_ylim(y0 - 2, y1 + 2)
    ax.set_aspect("equal")
    ax.set_title(f"{layout.source} | Vastu {layout.scores.get('vastu')}")
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    plot = Plot(polygon=[(0, 0), (40, 0), (40, 30), (0, 30)], north_deg=90)
    reqs = [("living", 200), ("kitchen", 110), ("master_bedroom", 160),
            ("bedroom", 120), ("bathroom", 40), ("pooja", 20)]
    layout = evaluate(baseline_layout(plot, reqs), plot)
    print(layout.scores)
    render(layout, plot, "layout.png")
