import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from t2.grid_detector import order_corners

base = np.array([[0, 0], [300, 0], [300, 200], [0, 200]], np.float64)
rng = np.random.default_rng(0); bad = 0
for ang in range(0, 360, 5):
    a = np.deg2rad(ang); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for tilt in range(3):
        P = base @ R.T + 500 + rng.uniform(-8, 8, (4, 2)) * tilt
        o = order_corners(P[rng.permutation(4)]); x, y = o[:, 0], o[:, 1]
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        ok = area > 0 and np.isclose((x + y)[0], (x + y).min()) and any(np.allclose(np.roll(P, -k, axis=0), o) for k in range(4))
        if not ok:
            bad += 1; print("FAIL", ang, tilt)
print("order tests failed:", bad, "of", 72 * 3)