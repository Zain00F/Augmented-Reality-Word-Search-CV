import json, random, string, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import cv2
import numpy as np

OUT = ROOT / "data" / "t2_rejection"; OUT.mkdir(parents=True, exist_ok=True)
FONT = cv2.FONT_HERSHEY_SIMPLEX
WORDS = "CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE ROBOT THE QUICK BROWN FOX JUMPS OVER LAZY DOG".split()

def apply_rotation_and_perspective(img, corners, angle_deg, perspective_strength):
    h, w = img.shape[:2]; M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 0.85)
    M3 = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    rot = (np.hstack([np.asarray(corners, np.float64).reshape(-1, 2), np.ones((len(corners), 1))]) @ M3.T)[:, :2]
    pc = np.float64([[0, 0], [w, 0], [w, h], [0, h]]); prot = (np.hstack([pc, np.ones((4, 1))]) @ M3.T)[:, :2]
    shift = np.random.uniform(-1, 1, (4, 2)) * float(np.linalg.norm(prot[2] - prot[0])) * perspective_strength
    P = cv2.getPerspectiveTransform(prot.astype(np.float32), (prot + shift).astype(np.float32)).astype(np.float64) @ M3
    out = cv2.warpPerspective(img, P, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), P, (w, h))
    newc = cv2.perspectiveTransform(np.float32(corners).reshape(-1, 1, 2), P.astype(np.float64)).reshape(-1, 2)
    return out, mask, newc

def lighting_noise(img, shadow, blur_k, noise_std):
    h, w = img.shape[:2]; f = img.astype(np.float32); th = random.uniform(0, 2 * np.pi)
    xv, yv = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    f *= (1.0 + shadow * (xv * np.cos(th) + yv * np.sin(th)))[:, :, None]
    if blur_k >= 3: f = cv2.GaussianBlur(f, (blur_k, blur_k), 0)
    f += np.random.normal(0, noise_std, f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)

PW, PH = 960, 1200
def new_paper():
    p = np.full((PH, PW, 3), random.randint(238, 250), np.uint8)
    cv2.putText(p, "WORD SEARCH", (170, 95), FONT, 2.0, (20, 20, 20), 4, cv2.LINE_AA); return p

def words_block(p, y):
    for i in range(3):
        for j in range(3):
            cv2.putText(p, random.choice(WORDS), (80 + j * 290, y + i * 45), FONT, 0.9, (40, 40, 40), 2, cv2.LINE_AA)

def frame(p, x0, y0, gw, gh, th):
    cv2.rectangle(p, (x0 - th // 2, y0 - th // 2), (x0 + gw + th // 2, y0 + gh + th // 2), (25, 25, 25), th, cv2.LINE_AA)

def draw_grid(p, rows, cols, kind):
    cell = 800 // max(rows, cols) if kind != "too_big" else 800 // max(rows, cols)
    gw, gh = cols * cell, rows * cell; x0, y0 = (PW - gw) // 2, 150; th = max(3, int(0.10 * cell))
    if kind == "table_empty" or kind == "inner_lines":
        for r in range(rows + 1): cv2.line(p, (x0, y0 + r * cell), (x0 + gw, y0 + r * cell), (30, 30, 30), 1, cv2.LINE_AA)
        for c in range(cols + 1): cv2.line(p, (x0 + c * cell, y0), (x0 + c * cell, y0 + gh), (30, 30, 30), 1, cv2.LINE_AA)
    frame(p, x0, y0, gw, gh, th)
    fs = cell / 65.0; tk = max(1, int(cell / 24))
    if kind == "frame_text":
        for i in range(max(3, gh // 34)):
            cv2.putText(p, " ".join(random.choice(WORDS) for _ in range(random.randint(4, 7))), (x0 + 15, y0 + 40 + i * 34), FONT, 0.8, (30, 30, 30), 1, cv2.LINE_AA)
    elif kind == "scattered":
        for _ in range(rows * cols):
            ch = random.choice(string.ascii_uppercase); cv2.putText(p, ch, (random.randint(x0 + 10, x0 + gw - 50), random.randint(y0 + 40, y0 + gh - 10)), FONT, fs, (20, 20, 20), tk, cv2.LINE_AA)
    elif kind in ("grid", "inner_lines", "outer_box", "occluded", "too_small", "too_big"):
        for r in range(rows):
            for c in range(cols):
                ch = random.choice(string.ascii_uppercase); (tw, thh), _ = cv2.getTextSize(ch, FONT, fs, tk)
                cv2.putText(p, ch, (x0 + c * cell + (cell - tw) // 2, y0 + r * cell + (cell + thh) // 2), FONT, fs, (20, 20, 20), tk, cv2.LINE_AA)
    inner = np.float32([[x0, y0], [x0 + gw, y0], [x0 + gw, y0 + gh], [x0, y0 + gh]]) + np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * (th / 2.0)
    return inner, cell, (x0, y0, gw, gh)

def build(kind, rows, cols):
    p = new_paper(); words_y = 150 + 800 + 80
    corners = None
    if kind == "paper_text_only":
        for i in range(14): cv2.putText(p, " ".join(random.choice(WORDS) for _ in range(6)), (70, 170 + i * 50), FONT, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
        corners = np.float32([[475, 595], [485, 595], [485, 605], [475, 605]])
    elif kind == "several_boxes":
        for i in range(3): cv2.rectangle(p, (90, 160 + i * 270), (870, 160 + i * 270 + 220), (25, 25, 25), 6, cv2.LINE_AA)
        corners = np.float32([[475, 595], [485, 595], [485, 605], [475, 605]])
    else:
        corners, cell, (x0, y0, gw, gh) = draw_grid(p, rows, cols, kind)
        if kind == "outer_box":
            cv2.rectangle(p, (x0 - 45, 125), (x0 + gw + 45, y0 + gh + 45), (25, 25, 25), 3, cv2.LINE_AA)
            cv2.rectangle(p, (60, words_y - 50), (PW - 60, words_y + 140), (25, 25, 25), 3, cv2.LINE_AA)
        if kind == "occluded":
            pts = np.int32([[x0 + int(gw * .55), y0 + gh + 30], [x0 + gw + 30, y0 + int(gh * .6)], [x0 + gw + 30, y0 + gh + 30]])
            cv2.fillPoly(p, [pts], (150, 175, 215))
    if kind not in ("paper_text_only", "several_boxes", "frame_text") : words_block(p, words_y)
    return p, corners

def to_scene(p, corners):
    for _ in range(50):      # أعد المحاولة حتى تقع زوايا الشبكة كلها داخل الورقة المرئية بهامش
        ang, ps = random.uniform(-25, 25), random.uniform(0.04, 0.10)
        w, mask, c = apply_rotation_and_perspective(p, corners, ang, ps)
        er = cv2.erode(mask, np.ones((15, 15), np.uint8))
        if all(0 <= x < PW and 0 <= y < PH and er[int(y), int(x)] > 0 for x, y in c): break
    else:
        raise RuntimeError("could not place grid fully inside paper")
    w = lighting_noise(w, random.uniform(0.1, 0.3), random.choice([0, 3]), random.uniform(2, 7))
    bg = np.zeros((PH, PW, 3), np.uint8); bg[:] = (random.randint(95, 130),) * 3; bg = bg + np.random.randint(0, 12, bg.shape, dtype=np.uint8)
    scene = np.where(mask[:, :, None] > 0, w, bg)
    s = 700.0 / PH; scene = cv2.resize(scene, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    canvas = np.full((720, 1280, 3), 125, np.uint8); ox, oy = (1280 - scene.shape[1]) // 2, 10
    canvas[oy:oy + scene.shape[0], ox:ox + scene.shape[1]] = scene
    return canvas, (c * s + np.float32([ox, oy])).astype(np.float64)

def main():
    random.seed(7); np.random.seed(7); gt = {}
    neg_kinds = [("empty_frame", 12, 12), ("frame_text", 12, 12), ("table_empty", 10, 10), ("scattered", 10, 10),
                 ("too_small", 6, 6), ("too_small", 7, 7), ("too_big", 18, 18), ("paper_text_only", 0, 0), ("several_boxes", 0, 0)]
    for i, (k, r, c) in enumerate(neg_kinds):
        for rep in range(2):
            if k == "empty_frame": r = c = (10, 12)[rep]
            img, cr = build(k, r, c); canvas, _ = to_scene(img, cr)
            name = f"rej_neg_{len(gt):02d}_{k}.png"; cv2.imwrite(str(OUT / name), canvas)
            gt[name] = {"label": "negative", "neg_type": k, "n_rows": r, "n_cols": c}
    pos = [("grid", 8, 8), ("grid", 10, 12), ("grid", 12, 12), ("grid", 14, 14), ("grid", 16, 16),
           ("outer_box", 8, 8), ("outer_box", 10, 12), ("outer_box", 12, 12), ("outer_box", 14, 10),
           ("inner_lines", 9, 9), ("inner_lines", 12, 12), ("occluded", 12, 12), ("occluded", 10, 10)]
    for k, r, c in pos:
        img, cr = build(k, r, c); canvas, cc = to_scene(img, cr)
        name = f"rej_pos_{len(gt):02d}_{k}_{r}x{c}.png"; cv2.imwrite(str(OUT / name), canvas)
        gt[name] = {"label": "positive", "pos_type": k, "n_rows": r, "n_cols": c, "corners_xy": cc.round(2).tolist()}
    (OUT / "ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")
    print(f"generated {sum(1 for v in gt.values() if v['label']=='negative')} negatives + {sum(1 for v in gt.values() if v['label']=='positive')} positives in {OUT}")

if __name__ == "__main__":
    main()