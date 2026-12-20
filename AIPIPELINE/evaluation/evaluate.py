"""Evaluation for Dream Vision.  Put in AIPIPELINE/evaluation/ and run:

    python evaluate.py                       # defaults: 150 layout queries, 300 drawings
    python evaluate.py --n-layout 40 --n-extract 60      # quick trial run
    python evaluate.py --skip-extract        # only the layout experiments

Experiments
  1. Layout generation. Each held-out TEST plan's boundary and bedroom count is used as
     a query against a library built from TRAIN plans only (checked for leakage).
  2. Ablations on the same queries: full system vs no Vastu in ranking vs no orientation
     search vs a random valid layout, plus the real plans' own Vastu score as a reference.
  3. Boundary extraction. Test outlines are drawn as images (clean, with dimension
     arrows, noisy+rotated, with a gap, filled) and run through the OpenCV extractor.

Writes results/results.json and results/tables.md (tables ready to paste into a paper).
"""
import argparse
import json
import math
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for sub in ("core", "layout", "vision"):
    sys.path.insert(0, str(HERE.parent / sub))

from shapely import affinity
from shapely.geometry import Polygon

import generator as G
from plot_extractor import extract_plot
from resplan_loader import OUT, build_records, load_plans

RESULTS = HERE / "results"
NEAR_DUP = 0.90          # closest retrievable layout at/above this similarity = near-duplicate in train


# --------------------------------------------------------------------- helpers --
def mean_ci(xs):
    xs = list(xs)
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def f(m, ci=None, digits=3):
    if m != m:
        return "n/a"
    return f"{m:.{digits}f}" if ci is None or ci != ci else f"{m:.{digits}f} ± {ci:.{digits}f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def clean_plot(g):
    g = G.valid(g)
    return g if g.geom_type == "Polygon" else max(G.polys(g), key=lambda q: q.area)


def load_test_records():
    with open(OUT / "clean_index.json") as fh:
        idx = json.load(fh)
    test_ids = set(idx["test"])
    plans = [p for p in load_plans() if p["id"] in test_ids]
    records, _ = build_records(plans)
    return sorted(records.values(), key=lambda r: r.id), test_ids


# ----------------------------------------------------- experiments 1 and 2: layout --
CKPT = RESULTS / "layout_rows.json"
_LIB = None                      # per-worker copy of the library


def _init_worker():
    global _LIB
    _LIB = G.build_library()


def _run_one(lib, rec, seed, with_bath):
    rng = random.Random(seed * 1_000_003 + rec.id)      # same result however many workers run
    try:
        return one_query(lib, rec, rng, with_bath)
    except Exception as e:                              # one bad plan must not stop a long run
        return {"id": rec.id, "error": f"{type(e).__name__}: {e}"[:200]}


def _worker_query(args):
    rec, seed, with_bath = args
    return _run_one(_LIB, rec, seed, with_bath)


def save_checkpoint(rows, seed, n):
    RESULTS.mkdir(exist_ok=True)
    CKPT.write_text(json.dumps({"seed": seed, "n": n, "rows": rows}, default=str), encoding="utf-8")


def run_layout(lib, records, n, seed, with_bath, workers=1, resume=False):
    sample = random.Random(seed).sample(records, min(n, len(records)))
    rows = []
    if resume and CKPT.exists():
        saved = json.loads(CKPT.read_text(encoding="utf-8"))
        if saved.get("seed") == seed and saved.get("n") == n:
            rows = saved["rows"]
            print(f"  resuming: {len(rows)} queries already done", flush=True)
        else:
            print("  checkpoint used a different --seed/--n-layout; starting over", flush=True)
    done = {r["id"] for r in rows}
    todo = [rec for rec in sample if rec.id not in done]
    total, t_start = len(sample), time.time()

    def tick(k):
        if k % 10 == 0 or k == len(todo):
            save_checkpoint(rows, seed, n)
            el = time.time() - t_start
            print(f"  layout queries {len(rows)}/{total}  ({el:.0f}s elapsed, "
                  f"~{el / k * (len(todo) - k):.0f}s left)", flush=True)

    if todo and workers > 1:
        ctx = multiprocessing.get_context("spawn")      # same behaviour on Windows and Linux
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker) as ex:
            jobs = [(rec, seed, with_bath) for rec in todo]
            for k, row in enumerate(ex.map(_worker_query, jobs, chunksize=1), 1):
                rows.append(row)
                tick(k)
    else:
        for k, rec in enumerate(todo, 1):
            rows.append(_run_one(lib, rec, seed, with_bath))
            tick(k)
    return rows


def one_query(lib, rec, rng, with_bath):
    x0, y0, _, _ = rec.boundary.bounds
    plot = clean_plot(Polygon(affinity.translate(rec.boundary, -x0, -y0).exterior))
    real_rooms = [(t, G.valid(affinity.translate(q, -x0, -y0))) for t, q in rec.rooms]
    real_fd = affinity.translate(rec.front_door, -x0, -y0)
    n_bed = sum(t == "bedroom" for t, _ in rec.rooms)
    n_bath = sum(t == "bathroom" for t, _ in rec.rooms) if with_bath else None

    t0 = time.time()
    full = G.evaluate_candidates(lib, plot, n_bed, n_bath)
    no_orient = G.evaluate_candidates(lib, plot, n_bed, n_bath, syms=[(0, False)])
    seconds = time.time() - t0

    real_sig = {"sig": G.signature(real_rooms)}
    real_vastu, _ = G.vastu_score(real_rooms, real_fd, plot)
    variants = {
        "full": G.rank(full),
        "no_vastu_in_ranking": G.rank(full, weights=(2 / 3, 1 / 3, 0.0)),
        "no_orientation_search": G.rank(no_orient),
        "random_valid": G.rank(full, key=lambda r: rng.random()),
    }
    # closest layout retrieval could find at the real plan's own orientation (an upper bound)
    oracle = max((G.similarity(c, real_sig) for c in no_orient), default=None)
    row = {"id": rec.id, "n_bed": n_bed, "real_vastu": real_vastu, "seconds": seconds,
           "n_valid": len(full), "oracle_sim": oracle}
    for name, res in variants.items():
        if not res:
            row[name] = None
            continue
        row[name] = {"vastu": res[0]["vastu"], "fit": res[0]["fit"], "sq": res[0]["sq"],
                     "sim_top1": G.similarity(res[0], real_sig), "n": len(res)}
    return row


def summarize_layout(rows):
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    n = len(rows)
    ok = [r for r in rows if r["full"]]
    S = {"n_queries": n, "success_rate": len(ok) / n if n else 0.0,
         "n_errors": len(errors), "error_examples": sorted({e["error"] for e in errors})[:3]}

    def col(rs, name, key):
        return [r[name][key] for r in rs]

    S["main"] = {k: mean_ci(col(ok, "full", k)) for k in ("fit", "sq", "vastu")}
    S["seconds"] = mean_ci([r["seconds"] for r in rows])
    # fidelity is measured WITHOUT rotation: the real plan's orientation is arbitrary, so a
    # rotated/mirrored layout would be penalised unfairly
    native = [r for r in rows if r["no_orientation_search"]]
    S["fidelity_top1"] = mean_ci(col(native, "no_orientation_search", "sim_top1"))
    S["fidelity_oracle"] = mean_ci([r["oracle_sim"] for r in rows if r["oracle_sim"] is not None])
    flagged = lambda r: r["oracle_sim"] is not None and r["oracle_sim"] >= NEAR_DUP
    known = [r for r in rows if r["oracle_sim"] is not None]
    S["near_dup_share"] = sum(flagged(r) for r in known) / len(known) if known else float("nan")
    nd = [r for r in ok if not flagged(r)]
    S["excl_near_dup"] = {"n": len(nd), "fit": mean_ci(col(nd, "full", "fit")),
                          "vastu": mean_ci(col(nd, "full", "vastu"))}

    names = ["full", "no_vastu_in_ranking", "no_orientation_search", "random_valid"]
    common = [r for r in rows if all(r[v] for v in names)]
    S["common_n"] = len(common)
    S["success_by_variant"] = {v: sum(1 for r in rows if r[v]) / n if n else 0.0 for v in names}
    S["ablation"] = {v: {k: mean_ci(col(common, v, k)) for k in ("vastu", "fit", "sq")} for v in names}
    S["real_vastu_common"] = mean_ci([r["real_vastu"] for r in common])
    S["real_vastu_all"] = mean_ci([r["real_vastu"] for r in rows])
    S["paired_vastu_vs_full"] = {
        v: mean_ci([r["full"]["vastu"] - r[v]["vastu"] for r in common])
        for v in names[1:]}

    S["by_bedrooms"] = {}
    for label, test in (("1", lambda b: b == 1), ("2", lambda b: b == 2),
                        ("3", lambda b: b == 3), ("4+", lambda b: b >= 4)):
        grp = [r for r in rows if test(r["n_bed"])]
        got = [r for r in grp if r["full"]]
        S["by_bedrooms"][label] = {"n": len(grp), "success": len(got) / len(grp) if grp else float("nan"),
                                   "vastu": mean_ci(col(got, "full", "vastu"))}
    return S


# -------------------------------------------------- experiment 3: boundary extraction --
def draw_outline(boundary, style, rng):
    W, H, margin = 800, 600, 110
    x0, y0, x1, y1 = boundary.bounds
    s = min((W - 2 * margin) / (x1 - x0), (H - 2 * margin) / (y1 - y0))
    ox, oy = (W - (x1 - x0) * s) / 2, (H - (y1 - y0) * s) / 2
    P = np.array([(ox + (x - x0) * s, H - oy - (y - y0) * s) for x, y in boundary.exterior.coords[:-1]])
    pts = P.astype(np.int32)
    img = np.full((H, W, 3), 255, np.uint8)
    if style == "filled":
        cv2.fillPoly(img, [pts], (170, 170, 170))
        return img
    cv2.polylines(img, [pts], True, (0, 0, 0), 3)
    if style == "gap":                                   # erase a small piece of the longest edge
        edges = [(np.hypot(*(P[(i + 1) % len(P)] - P[i])), i) for i in range(len(P))]
        _, i = max(edges)
        mid = ((P[i] + P[(i + 1) % len(P)]) / 2).astype(int)
        cv2.circle(img, (int(mid[0]), int(mid[1])), 5, (255, 255, 255), -1)
    if style in ("dims", "noisy"):                       # dimension arrow + text outside the plot
        top, l, r = int(P[:, 1].min()) - 35, int(P[:, 0].min()), int(P[:, 0].max())
        cv2.arrowedLine(img, (l, top), (r, top), (0, 0, 0), 1, tipLength=0.03)
        cv2.arrowedLine(img, (r, top), (l, top), (0, 0, 0), 1, tipLength=0.03)
        cv2.putText(img, f"{x1 - x0:.1f} m", ((l + r) // 2 - 30, top - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    if style == "noisy":                                 # tilt, sensor noise, blur
        M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-2, 2), 1.0)
        img = cv2.warpAffine(img, M, (W, H), borderValue=(255, 255, 255))
        img = np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


STYLES = ["clean", "dims", "noisy", "gap", "filled"]


def run_extract(records, n, seed, save_dir=None):
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    sample = rng_py.sample(records, min(n, len(records)))
    out = {s: [] for s in STYLES}
    for k, rec in enumerate(sample, 1):
        x0, y0, x1, y1 = rec.boundary.bounds
        true = Polygon(affinity.translate(rec.boundary, -x0, -y0).exterior)
        for style in STYLES:
            img = draw_outline(rec.boundary, style, rng_np)
            if save_dir and k <= 3:                      # keep a few examples per style
                cv2.imwrite(str(save_dir / f"plan{rec.id}_{style}.png"), img)
            try:
                got = extract_plot(img, width_m=x1 - x0)["polygon"]
                iou = got.intersection(true).area / got.union(true).area
                out[style].append({"iou": iou, "corners_true": len(true.exterior.coords) - 1,
                                   "corners_got": len(got.exterior.coords) - 1})
            except Exception as e:                      # extractor refused or geometry failed
                out[style].append({"iou": None, "error": type(e).__name__})
        if k % 50 == 0 or k == len(sample):
            print(f"  drawings {k}/{len(sample)}", flush=True)
    return out


def summarize_extract(out):
    S = {}
    for style, rs in out.items():
        ok = [r["iou"] for r in rs if r["iou"] is not None]
        ok_sorted = sorted(ok)
        S[style] = {"n": len(rs), "failure_rate": 1 - len(ok) / len(rs) if rs else float("nan"),
                    "mean_iou": mean_ci(ok), "median_iou": ok_sorted[len(ok) // 2] if ok else float("nan"),
                    "p10_iou": ok_sorted[int(len(ok) * 0.10)] if ok else float("nan"),
                    "share_ge_090": sum(i >= 0.90 for i in ok) / len(rs) if rs else float("nan")}
    return S


# ------------------------------------------------------------------------ report --
def tables(L, E, n_lib):
    t = []
    if L:
        m = L["main"]
        t.append(f"**Table 1. Layout generation on held-out test queries** "
                 f"(n = {L['n_queries']}, library = {n_lib} training plans, mean ± 95% CI over queries with a valid layout)\n")
        t.append(md_table(["Metric", "Value"], [
            ["Queries returning at least one valid layout", f"{L['success_rate']:.1%}"],
            *([["Queries that crashed (excluded; see results.json)", L["n_errors"]]] if L["n_errors"] else []),
            ["Boundary fit of top-1 (IoU)", f(*m["fit"])],
            ["Scale quality of top-1", f(*m["sq"])],
            ["Vastu score of top-1", f(*m["vastu"])],
            ["Room-type similarity to the real layout, top-1 (native orientation)", f(*L["fidelity_top1"])],
            ["Room-type similarity to the real layout, closest retrievable (upper bound)", f(*L["fidelity_oracle"])],
            [f"Queries with a near-duplicate in training (closest similarity >= {NEAR_DUP})",
             f"{L['near_dup_share']:.1%}"],
            [f"Boundary fit / Vastu excluding those (n = {L['excl_near_dup']['n']})",
             f"{f(*L['excl_near_dup']['fit'])} / {f(*L['excl_near_dup']['vastu'])}"],
            ["Search time per query (s)", f(*L["seconds"], digits=1)]]))
        t.append(f"\n**Table 2. Ablation** (same {L['common_n']} queries for every row, mean ± 95% CI of the top-1 result)\n")
        names = {"full": "Full system", "no_vastu_in_ranking": "No Vastu in ranking",
                 "no_orientation_search": "No orientation search (0° only)", "random_valid": "Random valid layout"}
        rows = [[names[v], f"{L['success_by_variant'][v]:.1%}", f(*L["ablation"][v]["vastu"]),
                 f(*L["ablation"][v]["fit"]), f(*L["ablation"][v]["sq"])] for v in names]
        rows.append(["Real test plans, native orientation", "-", f(*L["real_vastu_common"]), "-", "-"])
        t.append(md_table(["Variant", "Valid layout returned", "Vastu", "Fit (IoU)", "Scale quality"], rows))
        t.append("\nPaired Vastu difference, full system minus variant (positive = full system better):\n")
        t.append(md_table(["Variant", "Mean difference ± 95% CI"],
                          [[names[v], f(*d)] for v, d in L["paired_vastu_vs_full"].items()]))
        t.append("\n**Table 3. Results by number of bedrooms**\n")
        t.append(md_table(["Bedrooms", "Queries", "Valid layout returned", "Vastu of top-1"],
                          [[b, d["n"], f"{d['success']:.1%}" if d["success"] == d["success"] else "n/a",
                            f(*d["vastu"])] for b, d in L["by_bedrooms"].items()]))
    if E:
        t.append("\n**Table 4. Plot-boundary extraction** (IoU between the extracted and true outline, in metres)\n")
        label = {"clean": "Clean outline", "dims": "+ dimension arrows and text", "noisy": "+ tilt, noise, blur",
                 "gap": "Outline with a gap", "filled": "Filled shape, no outline"}
        t.append(md_table(["Drawing style", "n", "Failed", "Mean IoU ± CI", "Median", "10th pct", "IoU >= 0.90"],
                          [[label[s], d["n"], f"{d['failure_rate']:.1%}", f(*d["mean_iou"]), f(d["median_iou"]),
                            f(d["p10_iou"]), f"{d['share_ge_090']:.1%}"] for s, d in E.items()]))
    return "\n".join(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-layout", type=int, default=150)
    ap.add_argument("--n-extract", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel processes for the layout queries (try 4; each loads the library)")
    ap.add_argument("--resume", action="store_true", help="continue from results/layout_rows.json")
    ap.add_argument("--with-bathrooms", action="store_true", help="also give the bathroom count as a requirement")
    ap.add_argument("--skip-layout", action="store_true")
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--save-drawings", action="store_true", help="save example drawings to results/drawings")
    a = ap.parse_args()

    print("loading test plans and the training library ...")
    records, test_ids = load_test_records()
    lib = G.build_library()
    leaked = len({item["rec"].id for item in lib} & test_ids)
    print(f"{len(records)} test plans, {len(lib)} library plans, test ids found in library: {leaked}")
    if leaked:
        sys.exit("LEAKAGE: test plans are in the library. Rebuild it with generator.py --rebuild.")

    raw = {"seed": a.seed, "library": len(lib)}
    L = E = None
    if not a.skip_layout:
        print("experiment 1+2: layout generation and ablations")
        rows = run_layout(lib, records, a.n_layout, a.seed, a.with_bathrooms, a.workers, a.resume)
        L = summarize_layout(rows)
        raw["layout_rows"], raw["layout_summary"] = rows, L
    if not a.skip_extract:
        print("experiment 3: boundary extraction")
        save_dir = None
        if a.save_drawings:
            save_dir = RESULTS / "drawings"
            save_dir.mkdir(parents=True, exist_ok=True)
        ext = run_extract(records, a.n_extract, a.seed, save_dir)
        E = summarize_extract(ext)
        raw["extract_summary"] = E

    RESULTS.mkdir(exist_ok=True)
    text = tables(L, E, len(lib))
    (RESULTS / "tables.md").write_text(text, encoding="utf-8")
    (RESULTS / "results.json").write_text(json.dumps(raw, indent=1, default=str), encoding="utf-8")
    print("\n" + text)
    print(f"\nsaved {RESULTS / 'tables.md'} and {RESULTS / 'results.json'}")


if __name__ == "__main__":
    main()
