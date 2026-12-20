"""Plot drawing (image) -> polygon in metres.  For clean drawings: dark outline
(or dark/filled shape) on a light background.

Put in AIPIPELINE/vision/ and run, e.g.:
    pip install opencv-python
    python plot_extractor.py --make-samples                  # creates samples/*.png
    python plot_extractor.py samples/L_shape.png --width 15 --unit ft
    python plot_extractor.py my_plot.png --area 1200 --unit ft

Pixels carry no real size, so give ONE known measurement of the plot:
--width, --depth (of the bounding box) or --area.  Always check plot_debug.png.

Steps: threshold -> close small gaps -> biggest outer shape -> fill it ->
open (removes dimension ticks/text touching the outline) -> simplify to a
polygon -> snap near-horizontal/vertical edges -> scale to metres, y up.
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon


# ---------------------------------------------------------------- image side --
def load_image(path):
    img = path if isinstance(path, np.ndarray) else cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    if img.ndim == 3 and img.shape[2] == 4:               # transparency -> white
        a = img[:, :, 3:4] / 255.0
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def ink_mask(gray):
    """255 where there is drawing, 0 for background (polarity detected from the border)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return cv2.bitwise_not(mask) if border.mean() > 127 else mask


def odd(n):
    n = max(3, int(n))
    return n if n % 2 else n + 1


def shape_mask(ink):
    """Biggest outer shape, filled. Retries with stronger gap-closing if the outline is open."""
    h, w = ink.shape
    m = min(h, w)
    ko = cv2.getStructuringElement(cv2.MORPH_RECT, (odd(m * 0.02),) * 2)
    for frac in (0.012, 0.03, 0.06):                                 # small -> large gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (odd(m * frac),) * 2)
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        big = max(cnts, key=cv2.contourArea)
        filled = np.zeros_like(ink)
        cv2.drawContours(filled, [big], -1, 255, thickness=cv2.FILLED)
        opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, ko)        # drop ticks/text
        if np.count_nonzero(opened) > 0.02 * h * w:
            return opened
    raise ValueError("could not find a closed shape. Is the outline closed (or its gaps small) "
                     "and clearly darker than the background?")


# ------------------------------------------------------------- polygon side --
def simplify(mask, eps_frac):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("the shape disappeared during cleanup")
    c = max(cnts, key=cv2.contourArea)
    pts = cv2.approxPolyDP(c, eps_frac * cv2.arcLength(c, True), True)
    return pts.reshape(-1, 2).astype(float), cv2.contourArea(c)


def snap_axes(pts, tol_deg):
    """Make edges within tol_deg of horizontal/vertical exactly horizontal/vertical."""
    pts = pts.copy()
    t = math.tan(math.radians(tol_deg))
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        dx, dy = pts[j] - pts[i]
        if abs(dy) <= t * abs(dx):
            pts[i][1] = pts[j][1] = (pts[i][1] + pts[j][1]) / 2
        elif abs(dx) <= t * abs(dy):
            pts[i][0] = pts[j][0] = (pts[i][0] + pts[j][0]) / 2
    return pts


def clean(pts):
    """Remove repeated and collinear vertices."""
    out = []
    for p in pts:
        if not out or np.hypot(*(p - out[-1])) > 1e-6:
            out.append(p)
    if len(out) > 1 and np.hypot(*(out[0] - out[-1])) < 1e-6:
        out.pop()
    changed = True
    while changed and len(out) > 3:
        changed = False
        for i in range(len(out)):
            a, b, c = out[i - 1], out[i], out[(i + 1) % len(out)]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cross) <= 1e-3 * np.hypot(*(b - a)) * np.hypot(*(c - b)):
                del out[i]
                changed = True
                break
    return np.array(out)


def scale_m_per_px(poly_px, width_m, depth_m, area_m2):
    x0, y0, x1, y1 = poly_px.bounds
    cands = []
    if width_m:
        cands.append(("width", width_m / (x1 - x0)))
    if depth_m:
        cands.append(("depth", depth_m / (y1 - y0)))
    if area_m2:
        cands.append(("area", math.sqrt(area_m2 / poly_px.area)))
    if not cands:
        raise ValueError("give one real measurement: --width, --depth or --area")
    notes = []
    base_name, s = cands[0]
    for name, other in cands[1:]:
        gap = abs(other / s - 1)
        if gap > 0.05:
            notes.append(f"{name} and {base_name} disagree by {gap:.0%}: the drawing may not be "
                         f"to scale, or a measurement is wrong (using {base_name})")
    return s, notes


# -------------------------------------------------------------------- main API --
def extract_plot(path, width_m=None, depth_m=None, area_m2=None,
                 eps_frac=0.01, snap_deg=6.0, debug_path=None):
    bgr, gray = load_image(path)
    h, w = gray.shape
    mask = shape_mask(ink_mask(gray))
    pts, c_area = simplify(mask, eps_frac)
    if c_area < 0.02 * h * w:
        raise ValueError("found only a tiny shape. Is the outline closed and clearly darker "
                         "than the background?")
    pts = clean(snap_axes(clean(pts), snap_deg))
    poly_px = Polygon(pts)
    if not poly_px.is_valid:
        poly_px = poly_px.buffer(0)
    if poly_px.geom_type != "Polygon":
        poly_px = max(poly_px.geoms, key=lambda g: g.area)

    s, notes = scale_m_per_px(poly_px, width_m, depth_m, area_m2)
    x0, y0, x1, y1 = poly_px.bounds
    poly_m = Polygon([((x - x0) * s, (y1 - y) * s) for x, y in poly_px.exterior.coords])

    diagonal = 0
    xy = list(poly_px.exterior.coords)
    for (ax, ay), (bx, by) in zip(xy, xy[1:]):
        if abs(ax - bx) > 1e-6 and abs(ay - by) > 1e-6:
            diagonal += 1
    if diagonal:
        notes.append(f"{diagonal} edge(s) are diagonal. The generator stretches layouts to the "
                     "bounding box, so expect a looser fit.")
    fill = poly_px.area / ((x1 - x0) * (y1 - y0))
    if fill < 0.4:
        notes.append(f"the shape fills only {fill:.0%} of its bounding box; check the debug image")

    if debug_path:
        dbg = bgr.copy()
        cv2.polylines(dbg, [np.array(xy, np.int32)], True, (0, 0, 255), 2)
        for i, (px, py) in enumerate(xy[:-1]):
            cv2.circle(dbg, (int(px), int(py)), 5, (255, 0, 0), -1)
            cv2.putText(dbg, str(i), (int(px) + 6, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 0, 0), 1)
        cv2.putText(dbg, f"{s * 100:.2f} cm/px   area {poly_m.area:.1f} m2", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 0), 2)
        cv2.imwrite(str(debug_path), dbg)
    return {"polygon": poly_m, "polygon_px": poly_px, "m_per_px": s, "notes": notes}


# --------------------------------------------------------------- test drawings --
def make_samples(folder="samples"):
    """Write 3 test drawings; returns {name: true outline in pixels}."""
    out = Path(folder)
    out.mkdir(exist_ok=True)
    black, white = (0, 0, 0), (255, 255, 255)
    rng = np.random.default_rng(0)
    truth = {}

    def blank():
        return np.full((600, 800, 3), 255, np.uint8)

    def label(img, text, org):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, black, 2)

    # 1. rectangle with a small gap in the outline, dimension arrows and text outside it
    img = blank()
    rect = [(120, 140), (680, 140), (680, 500), (120, 500)]
    cv2.polylines(img, [np.array(rect, np.int32)], True, black, 4)
    cv2.line(img, (400, 140), (405, 140), white, 8)
    cv2.arrowedLine(img, (120, 95), (680, 95), black, 1, tipLength=0.03)
    cv2.arrowedLine(img, (680, 95), (120, 95), black, 1, tipLength=0.03)
    label(img, "40 ft", (365, 85))
    cv2.arrowedLine(img, (735, 140), (735, 500), black, 1, tipLength=0.03)
    cv2.arrowedLine(img, (735, 500), (735, 140), black, 1, tipLength=0.03)
    label(img, "26 ft", (700, 330))
    cv2.imwrite(str(out / "rect_gap.png"), img)
    truth["rect_gap"] = np.array(rect, float)

    # 2. L-shape, slightly rotated, noisy and blurred (photo-like)
    img = blank()
    L = np.array([(120, 500), (680, 500), (680, 300), (440, 300), (440, 120), (120, 120)], np.int32)
    cv2.polylines(img, [L], True, black, 3)
    label(img, "30 ft", (360, 540))
    label(img, "20 ft", (700, 410))
    M = cv2.getRotationMatrix2D((400, 300), 1.5, 1.0)
    img = cv2.warpAffine(img, M, (800, 600), borderValue=(255, 255, 255))
    img = np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite(str(out / "L_shape.png"), img)
    truth["L_shape"] = np.hstack([L.astype(float), np.ones((len(L), 1))]) @ M.T

    # 3. filled grey shape, no outline
    img = blank()
    F = [(150, 150), (650, 150), (650, 350), (500, 350), (500, 480), (150, 480)]
    cv2.fillPoly(img, [np.array(F, np.int32)], (170, 170, 170))
    cv2.imwrite(str(out / "filled.png"), img)
    truth["filled"] = np.array(F, float)
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("--width", type=float, help="real width of the plot's bounding box")
    ap.add_argument("--depth", type=float, help="real depth of the plot's bounding box")
    ap.add_argument("--area", type=float, help="real plot area")
    ap.add_argument("--unit", choices=["m", "ft"], default="m", help="unit of width/depth/area")
    ap.add_argument("--eps", type=float, default=0.01, help="simplification (higher = fewer corners)")
    ap.add_argument("--snap", type=float, default=6.0, help="snap edges within this many degrees")
    ap.add_argument("--debug", default="plot_debug.png")
    ap.add_argument("--make-samples", action="store_true")
    a = ap.parse_args()

    if a.make_samples:
        make_samples()
        print("wrote samples/rect_gap.png, samples/L_shape.png, samples/filled.png")
        raise SystemExit
    if not a.image:
        ap.error("give an image path, or use --make-samples")

    f = 0.3048 if a.unit == "ft" else 1.0
    r = extract_plot(a.image, a.width and a.width * f, a.depth and a.depth * f,
                     a.area and a.area * f * f, a.eps, a.snap, a.debug)
    p = r["polygon"]
    x0, y0, x1, y1 = p.bounds
    print(f"scale {r['m_per_px'] * 100:.2f} cm/pixel")
    print(f"polygon: {len(p.exterior.coords) - 1} corners, "
          f"{x1 - x0:.2f} x {y1 - y0:.2f} m bounding box, area {p.area:.1f} m2 "
          f"({p.area / 0.3048 ** 2:.0f} sq ft)")
    print("corners (m):", [(round(x, 2), round(y, 2)) for x, y in p.exterior.coords][:-1])
    for n in r["notes"]:
        print("note:", n)
    print(f"saved {a.debug}  (red = detected outline, blue = corners; check it matches your drawing)")
