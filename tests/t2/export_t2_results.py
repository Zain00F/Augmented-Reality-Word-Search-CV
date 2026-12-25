import argparse, csv, json, platform, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from common import config as cfg
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector, order_corners
from t2.corner_refiner import scales_from_packet, to_full_resolution
from t2.grid_structure import GridStructure
from t2.perspective import transform_points, destination_rect, verify_warped_grid

OUT = getattr(cfg, "BENCHMARKS_DIR", ROOT / "benchmarks"); OUT.mkdir(parents=True, exist_ok=True)
S = cfg.WARP_CELL_PX
TOLERANCES = { 
    "homography_roundtrip_max_px": 1e-3,
    "corner_error_max_pct_cell": 25.0,          
    "cell_period_ratio_xy": (0.97, 1.03),       
    "cell_center_error_pct_cell": 50.0,         
    "rotation_warp_mean_abs_diff_255": 3.0,     
}
p = argparse.ArgumentParser(); p.add_argument("--runs", type=int, default=15); args = p.parse_args()
prep = Preprocessor(PREPROCESS_CFG)

def write_csv(name, rows):
    if not rows: return
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"  {name}: {len(rows)} rows")
def fnum(v, nd=3):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), nd)
def quad_cell_px(q, rows, cols):
    q = np.asarray(q, np.float64); area = 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    return float(np.sqrt(area / max(rows * cols, 1)))

items = []
def load_folder(folder, source):
    gtp = folder / "ground_truth.json"; gt = json.loads(gtp.read_text(encoding="utf-8")) if gtp.exists() else {}
    ann_p = folder / "manual_annotations.json"; ann = json.loads(ann_p.read_text(encoding="utf-8")) if ann_p.exists() else {}
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in (".png", ".jpg", ".jpeg"): continue
        t = dict(gt.get(f.name, {})); t.update(ann.get(f.name, {}))
        if "label" not in t:
            t["label"] = "negative" if f.name.startswith(("neg_", "rej_neg")) else "positive"
        t["_source"] = source; t["_path"] = f; t["_name"] = f.name; items.append(t)
for src, folder in (("t2_samples", ROOT / "data" / "t2_samples"), ("t2_rejection", ROOT / "data" / "t2_rejection")):
    if folder.exists(): load_folder(folder, src)
print(f"images: {len(items)}  ->  output folder: {OUT}")
template = {}

main_rows, round_rows, corner_rows, cand_json, ctr_rows = [], [], [], {}, []
agg = {"roundtrip": [], "period_ratio": [], "neigh_ok": [], "cellmap_ok": [], "contract_ok": []}
for t in items:
    name = t["_name"]; img = cv2.imread(str(t["_path"]))
    if img is None: continue
    pk = prep.process(img); d = GridDetector(); res = d.detect(pk)
    ts = []
    for i in range(args.runs + 3):
        s = time.perf_counter(); GridDetector().detect(pk); ts.append((time.perf_counter() - s) * 1000)
    ts = ts[3:]
    best = d.select_grid_candidate(d.candidates) if res.found else None
    cand_json[name] = [{"area_det_px2": float(c.area), "est_rows": c.n_rows_est, "est_cols": c.n_cols_est, "strength": round(c.regularity, 3),
                        "valid": bool(c.valid), "selected": bool(best is c), "reason": c.reason,
                        "corners_det": np.round(c.corners_detection, 1).tolist()} for c in d.candidates]
    label = t["label"]; true_r, true_c = t.get("n_rows"), t.get("n_cols")
    # kind = "synthetic" if "corners_xy" in t or "rotation_deg" in t else ("synthetic_scene" if t["_source"] == "t2_rejection" else "real")
    kind = t.get("kind") or ("synthetic" if "corners_xy" in t or "rotation_deg" in t else ("synthetic_scene" if t["_source"] == "t2_rejection" else "real"))
    pos_type = t.get("pos_type") or t.get("neg_type") or ""
    category = "occluded_info" if pos_type == "occluded" else label
    if res.found:
        size_match = "NA" if true_r is None else ("yes" if (res.rows, res.cols) == (true_r, true_c) else "NO")
    else: size_match = "NA"
    if category in ("negative", "out_of_spec"): outcome = "FP" if res.found else "TN"
    elif category == "occluded_info": outcome = "info_found" if res.found else "info_missed"
    else: outcome = ("TP" if size_match in ("yes", "NA") else "WRONG_SIZE") if res.found else "FN"
    if category == "positive" and true_r is None and res.found: template[name] = {"label": "positive", "n_rows": None, "n_cols": None, "detected_unverified": [res.rows, res.cols], "notes": ""}
    row = {"image": name, "source": t["_source"], "kind": kind, "category": category, "case_type": pos_type,
           "true_rows": true_r if true_r is not None else "", "true_cols": true_c if true_c is not None else "",
           "found": res.found, "detected_rows": res.rows if res.found else "", "detected_cols": res.cols if res.found else "",
           "size_match": size_match, "outcome": outcome, "rejection_reason": res.rejection_reason or "", "n_candidates": len(d.candidates),
           "selected_strength": fnum(best.regularity, 3) if best else "", "detect_ms_median": fnum(np.median(ts), 2), "detect_ms_p95": fnum(np.percentile(ts, 95), 2),
           "frame_wh": f"{img.shape[1]}x{img.shape[0]}", "conditions": "; ".join(f"{k}={t[k]}" for k in ("rotation_deg", "perspective_strength", "shadow_intensity", "blur_ksize", "noise_std") if k in t) or t.get("notes", ""),
           "corner_err_mean_px": "", "corner_err_max_px": "", "corner_err_max_pct_cell": "", "cell_center_err_mean_px": "", "cell_center_err_max_pct_cell": "", "notes": ""}
    if not res.found:
        if outcome in ("FN", "FP"): row["notes"] = "unexpected"
        main_rows.append(row); continue

    contract = all(v is not None for v in (res.warped_grid, res.corners_original, res.H_original_to_warped, res.H_warped_to_original, res.cells, res.neighbors))
    agg["contract_ok"].append(contract)

    cen_o = np.array([[c.center_original for c in r] for r in res.cells]).reshape(-1, 2); pts = np.vstack([res.corners_original, cen_o])
    back = transform_points(res.H_warped_to_original, transform_points(res.H_original_to_warped, pts)); rt = np.linalg.norm(back - pts, axis=1)
    dst, _ = destination_rect(res.rows, res.cols, S); to_dst = np.linalg.norm(transform_points(res.H_original_to_warped, res.corners_original) - dst, axis=1)
    v = verify_warped_grid(res.warped_grid, res.rows, res.cols, S); ratio = v["period_x"] / v["period_y"] if v["period_y"] else float("nan")
    cen_w = np.array([[c.center_warped for c in r] for r in res.cells]).reshape(-1, 2)
    map_err = np.linalg.norm(transform_points(res.H_warped_to_original, cen_w) - cen_o, axis=1)
    inside = all(c.bounds_warped[0] <= c.center_warped[0] < c.bounds_warped[2] and c.bounds_warped[1] <= c.center_warped[1] < c.bounds_warped[3] for r in res.cells for c in r)
    quad_in = [cv2.pointPolygonTest(res.corners_original.reshape(-1, 1, 2).astype(np.float32), (float(x), float(y)), False) >= 0 for x, y in cen_o]
    nb_counts = {}; mutual = True
    for (r_, c_), lst in res.neighbors.items():
        inner = 0 < r_ < res.rows - 1 and 0 < c_ < res.cols - 1; corner = r_ in (0, res.rows - 1) and c_ in (0, res.cols - 1)
        nb_counts.setdefault("interior" if inner else ("corner" if corner else "edge"), set()).add(len(lst))
        mutual &= all((r_, c_) in res.neighbors[n] for n in lst)
    nb_ok = nb_counts.get("interior", {8}) == {8} and nb_counts.get("corner", {3}) == {3} and nb_counts.get("edge", {5}) == {5} and mutual
    cellmap_ok = len(res.cells) == res.rows and all(len(r) == res.cols for r in res.cells) and inside
    agg["roundtrip"].append(rt.max()); agg["period_ratio"].append(ratio); agg["neigh_ok"].append(nb_ok); agg["cellmap_ok"].append(cellmap_ok)
    gs = GridStructure(res.rows, res.cols, S); st = gs.alignment_stats(gs.binarize(res.warped_grid))
    round_rows.append({"image": name, "rows": res.rows, "cols": res.cols, "roundtrip_mean_px": f"{rt.mean():.2e}", "roundtrip_max_px": f"{rt.max():.2e}",
                       "corners_to_rect_max_pct_cell": fnum(to_dst.max() / S * 100, 2), "cell_period_x_px": fnum(v["period_x"], 2), "cell_period_y_px": fnum(v["period_y"], 2),
                       "period_ratio_xy": fnum(ratio, 3), "cells_total": sum(len(r) for r in res.cells), "cells_expected": res.rows * res.cols,
                       "centers_inside_own_cell_warped": inside, "centers_inside_quad_original": all(quad_in), "center_map_err_px": f"{map_err.max():.2e}",
                       "neighbors_interior": sorted(nb_counts.get("interior", [])), "neighbors_edge": sorted(nb_counts.get("edge", [])), "neighbors_corner": sorted(nb_counts.get("corner", [])), "neighbors_mutual": mutual,
                       "letter_bias_x_pct": fnum(st["bias_x_pct"], 1), "letter_bias_y_pct": fnum(st["bias_y_pct"], 1), "contract_fields_complete": contract})

    sx, sy = scales_from_packet(pk); raw = to_full_resolution(best.corners_detection, sx, sy); shift = np.linalg.norm(res.corners_original - raw, axis=1)
    crow = {"image": name, "shift_raw_to_refined_mean_px": fnum(shift.mean(), 2), "shift_max_px": fnum(shift.max(), 2), "err_raw_vs_gt_mean_px": "", "err_refined_vs_gt_mean_px": "", "gt_kind": ""}
    gt_ok = "corners_xy" in t and all(0 <= x < img.shape[1] and 0 <= y < img.shape[0] for x, y in t["corners_xy"])
    if gt_ok:
        T = np.array(t["corners_xy"]); er = np.linalg.norm(res.corners_original - T, axis=1); e0 = np.linalg.norm(raw - T, axis=1)
        cell_px = quad_cell_px(T, res.rows, res.cols)
        row.update({"corner_err_mean_px": fnum(er.mean(), 2), "corner_err_max_px": fnum(er.max(), 2), "corner_err_max_pct_cell": fnum(er.max() / cell_px * 100, 1)})
        crow.update({"err_raw_vs_gt_mean_px": fnum(e0.mean(), 2), "err_refined_vs_gt_mean_px": fnum(er.mean(), 2), "gt_kind": "thin-line centre" if kind == "synthetic" else "scene inner-frame corners"})
        if "cell_centers_xy" in t and t["_source"] == "t2_samples":
            G = np.array(t["cell_centers_xy"]); M = cen_o.reshape(res.rows, res.cols, 2); ce = np.linalg.norm(M - G, axis=2)
            row.update({"cell_center_err_mean_px": fnum(ce.mean(), 2), "cell_center_err_max_pct_cell": fnum(ce.max() / cell_px * 100, 1)})
            ctr_rows.append({"image": name, "cells": ce.size, "center_err_mean_px": fnum(ce.mean(), 2), "center_err_max_px": fnum(ce.max(), 2),
                             "center_err_max_pct_cell": fnum(ce.max() / cell_px * 100, 1), "all_centers_in_correct_cell": bool((ce < 0.5 * cell_px).all())})
    corner_rows.append(crow); main_rows.append(row)


H_test = np.array([[0.9, 0.15, 40.0], [-0.1, 1.1, 25.0], [1e-4, -2e-4, 1.0]]); cm_rows = []
for R in range(8, 17):
    for C in range(8, 17):
        gs = GridStructure(R, C, S); cells = gs.build_cells(H_test); nb = gs.build_neighbors(); cnt = {"interior": set(), "edge": set(), "corner": set()}
        for (r_, c_), l in nb.items():
            k = "interior" if 0 < r_ < R - 1 and 0 < c_ < C - 1 else ("corner" if r_ in (0, R - 1) and c_ in (0, C - 1) else "edge"); cnt[k].add(len(l))
        ok = sum(len(r) for r in cells) == R * C and cnt["interior"] == {8} and cnt["corner"] == {3} and cnt["edge"] == {5}
        cm_rows.append({"rows": R, "cols": C, "cells": sum(len(r) for r in cells), "expected": R * C, "missing": R * C - sum(len(r) for r in cells),
                        "interior_neighbors": sorted(cnt["interior"]), "edge_neighbors": sorted(cnt["edge"]), "corner_neighbors": sorted(cnt["corner"]), "ok": ok})


rng = np.random.default_rng(0); order_bad = 0; base = np.array([[0, 0], [300, 0], [300, 200], [0, 200]], np.float64)
for ang in range(0, 360, 5):
    a = np.deg2rad(ang); Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for tilt in range(3):
        P = base @ Rm.T + 500 + rng.uniform(-8, 8, (4, 2)) * tilt; o = order_corners(P[rng.permutation(4)]); x, y = o[:, 0], o[:, 1]
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        order_bad += not (area > 0 and np.isclose((x + y)[0], (x + y).min()) and any(np.allclose(np.roll(P, -k, axis=0), o) for k in range(4)))
rot_rows, sub_rows = [], []
ref_path = ROOT / "data" / "t2_samples" / "example_1.png"
if ref_path.exists():
    img = cv2.imread(str(ref_path)); Hh, Ww = img.shape[:2]; dark = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
    def first_run(vec):
        i = int(np.argmax(vec)); j = i
        while j < len(vec) and vec[j]: j += 1
        return i, j - 1
    yp, xp = int(0.58 * Hh), int(0.90 * Ww)
    _, l1 = first_run(dark[yp, :]); _, r1 = first_run(dark[yp, ::-1]); r0 = Ww - 1 - r1; _, t1 = first_run(dark[:, xp]); _, b1 = first_run(dark[::-1, xp]); b0 = Hh - 1 - b1
    GTc = np.array([[l1 + .5, t1 + .5], [r0 - .5, t1 + .5], [r0 - .5, b0 - .5], [l1 + .5, b0 - .5]])
    base_res = GridDetector().detect(prep.process(img)); ref_g = cv2.cvtColor(base_res.warped_grid, cv2.COLOR_BGR2GRAY).astype(np.float32) if base_res.found else None
    for ang in [0, 90, 180, 270, 20, 45, 137, -30, -75]:
        M = cv2.getRotationMatrix2D((Ww / 2, Hh / 2), ang, 0.7); rimg = cv2.warpAffine(img, M, (Ww, Hh), flags=cv2.INTER_LINEAR, borderValue=(252, 252, 252))
        pkt = prep.process(rimg); dd = GridDetector(); r_ = dd.detect(pkt); gtr = order_corners(np.hstack([GTc, np.ones((4, 1))]) @ M.T)
        if not r_.found: rot_rows.append({"angle_deg": ang, "found": False}); continue
        g = cv2.cvtColor(r_.warped_grid, cv2.COLOR_BGR2GRAY).astype(np.float32)
        k, dif = min(((kk, float(np.abs(np.rot90(g, kk) - ref_g).mean())) for kk in range(4)), key=lambda z: z[1]) if ref_g is not None and g.shape == ref_g.shape else ("", float("nan"))
        rot_rows.append({"angle_deg": ang, "found": True, "rows": r_.rows, "cols": r_.cols, "best_rot90_k": k, "warp_mean_abs_diff_255": fnum(dif, 2)})
        bst = dd.select_grid_candidate(dd.candidates); sx, sy = scales_from_packet(pkt); raw_c = to_full_resolution(bst.corners_detection, sx, sy)
        sub_rows.append({"angle_deg": ang, "err_raw_mean_px": fnum(np.linalg.norm(raw_c - gtr, axis=1).mean(), 2), "err_refined_mean_px": fnum(np.linalg.norm(r_.corners_original - gtr, axis=1).mean(), 2),
                         "err_refined_max_px": fnum(np.linalg.norm(r_.corners_original - gtr, axis=1).max(), 2), "gt": "exact inner-frame corners (example_1)"})

print("files:")
write_csv("t2_detection_results.csv", main_rows); write_csv("t2_geometry_roundtrip.csv", round_rows); write_csv("t2_corner_refinement.csv", corner_rows)
write_csv("t2_cell_centers_vs_gt.csv", ctr_rows); write_csv("t2_cellmap_neighbors_all_sizes.csv", cm_rows)
write_csv("t2_rotation_consistency.csv", rot_rows); write_csv("t2_subpixel_thick_frame.csv", sub_rows)
(OUT / "t2_candidates.json").write_text(json.dumps(cand_json, indent=1, ensure_ascii=False), encoding="utf-8"); print(f"  t2_candidates.json: {len(cand_json)} images")
if template and not (ROOT / "data" / "t2_samples" / "manual_annotations.json").exists():
    (OUT / "manual_annotations_TEMPLATE.json").write_text(json.dumps(template, indent=1, ensure_ascii=False), encoding="utf-8"); print("  manual_annotations_TEMPLATE.json (أكمل الأحجام يدوياً وانقله إلى data/t2_samples/)")

def rate(rows, f): sel = [r for r in rows if f(r)]; return len(sel)
pos = [r for r in main_rows if r["category"] == "positive"]; neg = [r for r in main_rows if r["category"] in ("negative", "out_of_spec")]
known = [r for r in pos if r["size_match"] != "NA"]; outer = [r for r in main_rows if r["case_type"] == "outer_box"]
ok_corner = lambda r: r["found"] and r["corner_err_max_pct_cell"] != "" and float(r["corner_err_max_pct_cell"]) < TOLERANCES["corner_error_max_pct_cell"]
sub_g = [(float(r["err_raw_vs_gt_mean_px"]), float(r["err_refined_vs_gt_mean_px"])) for r in corner_rows if r["err_raw_vs_gt_mean_px"] != ""]
lo, hi = TOLERANCES["cell_period_ratio_xy"]; pr = [x for x in agg["period_ratio"] if np.isfinite(x)]
def acc(part, test, criterion, measured, passed, note=""): return {"part": part, "test": test, "criterion": criterion, "measured": measured, "pass": passed, "note": note}
acceptance = [
    acc("Grid Detection", "grid with outer frame/border", "pick grid frame, not outer border", f"{sum(map(ok_corner, outer))}/{len(outer)} outer_box scenes OK", len(outer) > 0 and all(map(ok_corner, outer))),
    acc("Candidate Filtering", "extra quads", "pick the candidate with a regular grid", f"{rate(main_rows, lambda r: r['n_candidates'] > 1 and r['outcome'] == 'TP')} images with >1 candidates selected correctly; wrong-size accepted={rate(main_rows, lambda r: r['outcome'] == 'WRONG_SIZE')}", rate(main_rows, lambda r: r["outcome"] == "WRONG_SIZE") == 0, "Pending case: inner grid + fake outer grid (example_7)"),
    acc("Corner Ordering", "page rotation", "no swapped corners or flipped warp", f"order unit tests failed={order_bad}/216; rotations matched={sum(1 for r in rot_rows if r.get('found') and r.get('warp_mean_abs_diff_255', '') != '' and float(r['warp_mean_abs_diff_255']) < TOLERANCES['rotation_warp_mean_abs_diff_255'])}/{len(rot_rows)}", order_bad == 0 and bool(rot_rows) and all(r.get("found") and r.get("warp_mean_abs_diff_255", "") != "" and float(r["warp_mean_abs_diff_255"]) < TOLERANCES["rotation_warp_mean_abs_diff_255"] for r in rot_rows)),
    acc("Sub-pixel", "before/after", "better or same, no drift", f"thick frame exact GT: raw {np.mean([float(r['err_raw_mean_px']) for r in sub_rows]) if sub_rows else float('nan'):.2f}px -> refined {np.mean([float(r['err_refined_mean_px']) for r in sub_rows]) if sub_rows else float('nan'):.2f}px; synthetic thin-line GT (centre): raw {np.mean([a for a, b in sub_g]) if sub_g else float('nan'):.2f} -> refined {np.mean([b for a, b in sub_g]) if sub_g else float('nan'):.2f}px", bool(sub_rows) and np.mean([float(r['err_refined_mean_px']) for r in sub_rows]) <= np.mean([float(r['err_raw_mean_px']) for r in sub_rows]), "On thin lines, ground truth is the line center and refinement settles on its inner edge"),
    acc("Perspective Warp", "tilted view", f"cell x/y ratio between {lo} and {hi}", f"ratio min={min(pr):.3f} max={max(pr):.3f} over {len(pr)} grids" if pr else "NA", bool(pr) and min(pr) >= lo and max(pr) <= hi, "Image-cropped samples can leave this range (synth_10)"),
    acc("Homography", "round trip", f"max error < {TOLERANCES['homography_roundtrip_max_px']} px", f"max over all grids = {max(agg['roundtrip']):.2e}px" if agg["roundtrip"] else "NA", bool(agg["roundtrip"]) and max(agg["roundtrip"]) < TOLERANCES["homography_roundtrip_max_px"]),
    acc("Dimension Detection", "sizes 8-16", "detect real rows/cols without hardcoding", f"{rate(known, lambda r: r['size_match'] == 'yes')}/{len(known)} correct (images with known true size)", all(r["size_match"] == "yes" for r in known) and bool(known)),
    acc("Cell Map", "cell count", "count = rows*cols", f"{sum(r['ok'] for r in cm_rows)}/{len(cm_rows)} sizes (8..16 x 8..16) OK; real/synthetic results OK={sum(agg['cellmap_ok'])}/{len(agg['cellmap_ok'])}", all(r["ok"] for r in cm_rows) and all(agg["cellmap_ok"])),
    acc("Cell Centers", "center projection", "every center inside its cell", f"{sum(r['all_centers_in_correct_cell'] for r in ctr_rows)}/{len(ctr_rows)} synthetic grids with all centers in the correct cell", bool(ctr_rows) and all(r["all_centers_in_correct_cell"] for r in ctr_rows), "Synthetic only (center ground truth comes from the generator)"),
    acc("Neighbor Map", "interior/edge/corner", "8/5/3", f"{sum(agg['neigh_ok'])}/{len(agg['neigh_ok'])} detected grids OK; {sum(r['ok'] for r in cm_rows)}/{len(cm_rows)} sizes OK", all(agg["neigh_ok"]) and all(r["ok"] for r in cm_rows)),
    acc("Rejection", "text page/blank surface/...", "found=False with no fake grid", f"{rate(neg, lambda r: r['outcome'] == 'TN')}/{len(neg)} rejected", all(r["outcome"] == "TN" for r in neg) and bool(neg)),
    acc("Integration", "T3 and T5", "same fields, no re-parsing", f"fields complete in {sum(agg['contract_ok'])}/{len(agg['contract_ok'])} found results", all(agg["contract_ok"]), "Manual check for real T3/T5 reads with 10_integration images"),
]

fails = [{"image": r["image"], "category": r["category"], "case_type": r["case_type"], "outcome": r["outcome"], "reason": r["rejection_reason"], "notes": r["notes"]} for r in main_rows if r["outcome"] in ("FN", "FP", "WRONG_SIZE", "info_missed")]
summary = {"generated_unix": int(time.time()), "environment": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__, "opencv_threads": cv2.getNumThreads()},
           "datasets": {"t2_samples": sum(1 for r in main_rows if r["source"] == "t2_samples"), "t2_rejection": sum(1 for r in main_rows if r["source"] == "t2_rejection"),
                        "positives": len(pos), "negatives_or_out_of_spec": len(neg), "real_photos": sum(1 for r in main_rows if r["kind"] == "real")},
           "totals": {"TP": rate(main_rows, lambda r: r["outcome"] == "TP"), "TN": rate(main_rows, lambda r: r["outcome"] == "TN"), "FP": rate(main_rows, lambda r: r["outcome"] == "FP"),
                      "FN": rate(main_rows, lambda r: r["outcome"] == "FN"), "WRONG_SIZE": rate(main_rows, lambda r: r["outcome"] == "WRONG_SIZE")},
           "tolerances_proposed": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TOLERANCES.items()},
           "config_constants": {k: getattr(cfg, k) for k in ("MIN_CONTOUR_AREA_RATIO", "POLYGON_APPROX_EPSILON", "MIN_PERIODICITY_STRENGTH", "CELL_INK_MIN_FRACTION", "MIN_CELLS_WITH_INK", "HULL_MIN_SIDE_EDGE_CONSISTENCY", "WARP_CELL_PX", "GRID_MIN_ROWS", "GRID_MAX_ROWS") if hasattr(cfg, k)},
           "acceptance_table": acceptance, "known_failures": fails}
(OUT / "t2_acceptance_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)), encoding="utf-8"); print("  t2_acceptance_summary.json")
print("\nAcceptance Table:")
for a in acceptance: print(f"  [{'PASS' if a['pass'] else 'FAIL'}] {a['part']:20s} {a['measured']}")
print(f"\nTP={summary['totals']['TP']} TN={summary['totals']['TN']} FP={summary['totals']['FP']} FN={summary['totals']['FN']} WRONG_SIZE={summary['totals']['WRONG_SIZE']} | known failures listed: {len(fails)}")