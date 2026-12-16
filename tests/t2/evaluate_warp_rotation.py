import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector

path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "t2_samples" / "example_1.png"
img = cv2.imread(str(path)); H, W = img.shape[:2]
def warp_of(image):
    r = GridDetector().detect(Preprocessor(PREPROCESS_CFG).process(image))
    return r.warped_grid if r.found else None
ref = warp_of(img); refg = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
print("reference warp:", ref.shape)
for ang in [90, 180, 270, 20, 45, 137, -30, -75]:
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 0.7)
    w = warp_of(cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(252, 252, 252)))
    if w is None or w.shape != ref.shape:
        print(f"rot {ang:4d}: NOT FOUND / shape differs"); continue
    g = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best = min(((np.abs(np.rot90(g, k) - refg).mean(), k) for k in range(4)))
    print(f"rot {ang:4d}: best match after rot90 x{best[1]}  mean abs diff = {best[0]:.1f}/255")