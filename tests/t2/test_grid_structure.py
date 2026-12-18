import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from t2.grid_structure import GridStructure

H_test = np.array([[0.9, 0.15, 40.0], [-0.1, 1.1, 25.0], [1e-4, -2e-4, 1.0]])   
fails = 0
def check(cond, msg):
    global fails
    if not cond:
        fails += 1; print("FAIL:", msg)
n_cases = 0
for R in range(8, 17):
    for C in range(8, 17):
        n_cases += 1
        gs = GridStructure(R, C, 48); cells = gs.build_cells(H_test); nb = gs.build_neighbors()
        check(len(cells) == R and all(len(row) == C for row in cells), f"cells shape {R}x{C}")
        seen = {(c.row, c.col) for row in cells for c in row}
        check(len(seen) == R * C and seen == {(r, c) for r in range(R) for c in range(C)}, f"missing/duplicate cells {R}x{C}")
        for r in range(R):
            for c in range(C):
                ce = cells[r][c]; x0, y0, x1, y1 = ce.bounds_warped
                check((x1 - x0, y1 - y0) == (48, 48), "cell not 48x48")
                cx, cy = ce.center_warped
                check(abs(cx - ((x0 + x1 - 1) / 2)) < 1e-9 and abs(cy - ((y0 + y1 - 1) / 2)) < 1e-9, "center not in the middle")
                inner = (r in range(1, R - 1)) and (c in range(1, C - 1)); corner = r in (0, R - 1) and c in (0, C - 1)
                n = len(nb[(r, c)]); want = 8 if inner else (3 if corner else 5)
                check(n == want, f"neighbor count {R}x{C} ({r},{c}) got {n} want {want}")
                check((r, c) not in nb[(r, c)], "cell is its own neighbor")
                for (a, b) in nb[(r, c)]:
                    check(0 <= a < R and 0 <= b < C, "neighbor outside grid")
                    check((r, c) in nb[(a, b)], "neighbor relation not mutual")

        Hinv = np.linalg.inv(H_test)
        from t2.perspective import transform_points
        allc = np.array([[ce.center_original for ce in row] for row in cells]).reshape(-1, 2)
        back = transform_points(Hinv, allc); orig = np.array([[ce.center_warped for ce in row] for row in cells]).reshape(-1, 2)
        check(np.abs(back - orig).max() < 1e-6, f"center round trip {R}x{C}")
print(f"grid sizes tested: {n_cases} (all 8..16 x 8..16, incl. non-square) | failures: {fails}")