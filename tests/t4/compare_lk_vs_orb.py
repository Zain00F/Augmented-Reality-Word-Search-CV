# Usage (from repository root):
#     python tests/t4/compare_lk_vs_orb.py
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.config import TRACKING_CFG, TrackingConfig
from t4.paper_tracker import PaperPose, PaperTracker, _small_to_full
from test_paper_tracker import Scene


class ORBTracker:
    """Fair ORB + BFMatcher + Lowe's ratio + RANSAC Homography tracker using the same preprocessing & gates."""

    def __init__(self, cfg: TrackingConfig = TRACKING_CFG, nfeatures: int = 800, ratio: float = 0.75) -> None:
        self.cfg = cfg
        self._ratio = ratio
        self._orb = cv2.ORB_create(nfeatures=nfeatures)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._clahe = (
            cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=cfg.clahe_grid)
            if cfg.use_clahe else None
        )
        self._active = False
        self._scale = 1.0
        self._ref_kp = None
        self._ref_des = None
        self._ref_corners_small = None

    def _prep(self, gray: np.ndarray) -> np.ndarray:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if self.cfg.normalize_exposure:
            mean, std = cv2.meanStdDev(gray)
            std = max(float(std[0, 0]), 1.0)
            k = self.cfg.normalize_target_std / std
            gray = cv2.convertScaleAbs(gray, alpha=k, beta=128.0 - k * float(mean[0, 0]))
        return self._clahe.apply(gray) if self._clahe is not None else gray

    def initialize(self, packet, grid) -> bool:
        s = float(packet.scale_factor)
        corners_full = np.asarray(grid.corners_original, np.float32).reshape(4, 2)
        gray = self._prep(packet.gray)
        corners_small = corners_full.astype(np.float64) * s

        mask = np.zeros(gray.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.round(corners_small).astype(np.int32), 255)
        k = 2 * self.cfg.mask_margin_px + 1
        mask = cv2.erode(mask, np.ones((k, k), np.uint8))

        kp, des = self._orb.detectAndCompute(gray, mask)
        if des is None or len(kp) < self.cfg.min_init_points:
            return False

        self._scale = s
        self._ref_kp = np.float32([p.pt for p in kp])
        self._ref_des = des
        self._ref_corners_small = corners_small
        self._active = True
        return True

    def update(self, packet) -> PaperPose:
        if not self._active or self._ref_des is None:
            return PaperPose(valid=False, needs_redetection=True, reason="not_initialized")

        cfg, s = self.cfg, self._scale
        gray = self._prep(packet.gray)
        kp, des = self._orb.detectAndCompute(gray, None)
        if des is None or len(kp) < cfg.min_homography_points:
            return PaperPose(valid=False, needs_redetection=True, reason="too_few_kp")

        knn = self._bf.knnMatch(self._ref_des, des, k=2)
        good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < self._ratio * n.distance]
        if len(good) < cfg.min_homography_points:
            return PaperPose(valid=False, tracked_points=len(good), needs_redetection=True, reason="too_few_matches")

        ref_pts = np.float32([self._ref_kp[m.queryIdx] for m in good])
        cur_pts = np.float32([kp[m.trainIdx].pt for m in good])

        H, inl = cv2.findHomography(
            ref_pts, cur_pts, cv2.RANSAC, cfg.ransac_thresh_px,
            maxIters=cfg.ransac_max_iters, confidence=cfg.ransac_confidence,
        )
        if H is None or inl is None:
            return PaperPose(valid=False, needs_redetection=True, reason="homography_failed")

        inl = inl.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl < cfg.min_inliers:
            return PaperPose(valid=False, tracked_points=n_inl, needs_redetection=True, reason="low_inliers")

        proj = cv2.perspectiveTransform(ref_pts[inl].reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        reproj_err = float(np.mean(np.linalg.norm(proj - cur_pts[inl], axis=1))) / s
        if reproj_err > cfg.max_reproj_error_px:
            return PaperPose(valid=False, tracked_points=n_inl, reprojection_error=reproj_err,
                             needs_redetection=True, reason="high_reproj_error")

        corners_small_new = cv2.perspectiveTransform(
            self._ref_corners_small.reshape(1, 4, 2), H
        ).reshape(4, 2)
        corners_full_new = (corners_small_new / s).astype(np.float32)

        return PaperPose(
            valid=True,
            corners_original=corners_full_new,
            H_warped_to_original=_small_to_full(H, s),
            tracked_points=n_inl,
            total_points=len(good),
            reprojection_error=reproj_err,
            reason="ok",
        )


def eval_tracker(tracker, packets, quads, grid0) -> Dict:
    ok_init = tracker.initialize(packets[0], grid0)
    if not ok_init:
        return {"tracked": 0, "total": len(packets) - 1, "mean_err_px": None,
                "max_err_px": None, "med_ms": None, "mean_inliers": 0.0, "end": "init_failed"}

    errs, times_ms, inliers = [], [], []
    end_reason = "completed"
    for pkt, dst in zip(packets[1:], quads[1:]):
        t0 = time.perf_counter()
        pose = tracker.update(pkt)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if not pose.valid:
            end_reason = f"LOST ({pose.reason})"
            break
        err = float(np.linalg.norm(pose.corners_original - dst, axis=1).mean())
        errs.append(err)
        inliers.append(pose.tracked_points)

    return {
        "tracked": len(errs),
        "total": len(packets) - 1,
        "mean_err_px": round(float(np.mean(errs)), 2) if errs else None,
        "max_err_px": round(float(np.max(errs)), 2) if errs else None,
        "med_ms": round(float(np.median(times_ms)), 2) if times_ms else None,
        "mean_inliers": round(float(np.mean(inliers)), 1) if inliers else 0.0,
        "end": end_reason,
    }


def build_scenarios(scene: Scene) -> List[Tuple[str, List, List[np.ndarray]]]:
    scenarios = []

    # 1) Smooth combined motion
    q1 = [scene.quad(cx=640 + 60 * np.sin(t / 30), cy=360 + 30 * np.cos(t / 20),
                     scale=0.75 + 0.08 * np.sin(t / 40),
                     angle_deg=10 * np.sin(t / 25) + 0.3 * t,
                     tilt=0.1 * (1 + np.sin(t / 35))) for t in range(150)]
    scenarios.append(("Smooth motion (149f)", [scene.packet(scene.render(q)) for q in q1], q1))

    # 2) Full 360 deg rotation
    q2 = [scene.quad(angle_deg=1.5 * t) for t in range(241)]
    scenarios.append(("360 deg rotation (240f)", [scene.packet(scene.render(q)) for q in q2], q2))

    # 3) Gradual tilt (0 -> 35%)
    q3 = [scene.quad(tilt=float(t)) for t in np.linspace(0.0, 0.35, 70)]
    scenarios.append(("Gradual tilt (69f)", [scene.packet(scene.render(q)) for q in q3], q3))

    # 4) Hard shadow patch + motion
    q4 = [scene.quad(cx=640 + 50 * np.sin(t / 25), angle_deg=8 * np.sin(t / 30)) for t in range(120)]
    scenarios.append(("Hard shadow (119f)", [scene.packet(scene.render(q, shadow="patch")) for q in q4], q4))

    # 5) Sudden brightness drop (50%)
    q5 = [scene.quad(cx=640 + 40 * np.sin(t / 20)) for t in range(100)]
    p5 = [scene.packet(scene.render(q, gain=1.0 if i < 50 else 0.5)) for i, q in enumerate(q5)]
    scenarios.append(("Brightness drop 50% (99f)", p5, q5))

    # 6) 25% hand occlusion
    q6 = [scene.quad(cx=640 + 25 * np.sin(t / 15), cy=340 + 15 * np.cos(t / 18),
                     angle_deg=3 * np.sin(t / 20), scale=0.75) for t in range(140)]
    hand = scene.hand_over_bottom_quarter(q6[0], margin=40)
    p6 = [scene.packet(scene.render(q, hand=None if i < 15 else hand)) for i, q in enumerate(q6)]
    scenarios.append(("25% hand occlusion (139f)", p6, q6))

    # 7) Sudden large jump (200px in 1 frame — tests ORB's global matching strength)
    q7 = [scene.quad(cx=540.0), scene.quad(cx=740.0)]
    p7 = [scene.packet(scene.render(q)) for q in q7]
    scenarios.append(("Sudden 200px jump (1f)", p7, q7))

    return scenarios


def main() -> None:
    scene = Scene(seed=1)
    scenarios = build_scenarios(scene)

    print("# Tracking Comparison: Lucas-Kanade (Optical Flow) vs ORB Features\n")
    print("| Scenario | Method | Tracked | Mean Err (px) | Max Err (px) | Median Time (ms) | Mean Inliers | Status |")
    print("|---|---|---|---|---|---|---|---|")

    rows = []
    for name, packets, quads in scenarios:
        grid0 = scene.grid(quads[0])
        lk_res = eval_tracker(PaperTracker(TRACKING_CFG), packets, quads, grid0)
        orb_res = eval_tracker(ORBTracker(TRACKING_CFG), packets, quads, grid0)

        for method, r in (("LK Optical Flow", lk_res), ("ORB Features", orb_res)):
            me = f"{r['mean_err_px']:.2f}" if r["mean_err_px"] is not None else "-"
            mx = f"{r['max_err_px']:.2f}" if r["max_err_px"] is not None else "-"
            ms = f"{r['med_ms']:.2f}" if r["med_ms"] is not None else "-"
            print(f"| {name} | {method} | {r['tracked']}/{r['total']} | {me} | {mx} | {ms} | {r['mean_inliers']:.0f} | {r['end']} |")
            rows.append({"scenario": name, "method": method, **r})

    out_path = ROOT / "results" / "t4" / "lk_vs_orb_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved comparison to: {out_path}")


if __name__ == "__main__":
    main()