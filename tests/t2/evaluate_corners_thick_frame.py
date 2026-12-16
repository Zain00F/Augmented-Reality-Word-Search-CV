import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector, order_corners
from t2.corner_refiner import refine_corners, scales_from_packet
from t2.corner_refiner import refine_corners, scales_from_packet, to_full_resolution


path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "t2_samples" / "example_1.png"
img = cv2.imread(str(path)); H, W = img.shape[:2]
dark = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128

def first_run(v):
    i = int(np.argmax(v)); j = i
    while j < len(v) and v[j]: j += 1
    return i, j - 1

y_probe, x_probe = int(0.58 * H), int(0.90 * W)      
l0, l1 = first_run(dark[y_probe, :]); r0, r1 = first_run(dark[y_probe, ::-1]); r0 = W - 1 - r1
t0, t1 = first_run(dark[:, x_probe]); b0, b1 = first_run(dark[::-1, x_probe]); b0 = H - 1 - b1
GT = np.array([[l1 + .5, t1 + .5], [r0 - .5, t1 + .5], [r0 - .5, b0 - .5], [l1 + .5, b0 - .5]])
print("inner-frame GT corners:", GT.tolist())

def evaluate(image, GTc, label):
    p = Preprocessor(PREPROCESS_CFG).process(image)
    d = GridDetector()
    r = d.detect(p)
    if not r.found:
        print(f"{label:9s} NOT FOUND ({r.rejection_reason})")
        return
    T = order_corners(GTc)
    sx, sy = scales_from_packet(p)
    best = d.select_grid_candidate(d.candidates)
    raw_full = to_full_resolution(best.corners_detection, sx, sy)
    ref = refine_corners(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), best.corners_detection, sx, sy)

    e_raw = np.linalg.norm(raw_full - T, axis=1)
    e0 = np.linalg.norm(r.corners_original - T, axis=1)
    e1 = np.linalg.norm(ref - T, axis=1)
    print(
        f"{label:9s} raw: mean={e_raw.mean():.2f} max={e_raw.max():.2f} | "
        f"current: mean={e0.mean():.2f} max={e0.max():.2f} | "
        f"refined: mean={e1.mean():.2f} max={e1.max():.2f}"
    )

evaluate(img, GT, "rot 0")
for ang in [90, 180, 270, 20, 45, 137, -30]:
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 0.7)
    rot = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(252, 252, 252))
    evaluate(rot, np.hstack([GT, np.ones((4, 1))]) @ M.T, f"rot {ang}")