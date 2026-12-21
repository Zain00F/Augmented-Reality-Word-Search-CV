import os
import json
import random
import string
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def render_clean_grid(n_rows: int, n_cols: int, cell_size: int = 48, margin: int = 120):
    grid_w = n_cols * cell_size
    grid_h = n_rows * cell_size
    img_w = grid_w + 2 * margin
    img_h = grid_h + 2 * margin

    bg_val = random.randint(235, 250)
    img = np.full((img_h, img_w, 3), bg_val, dtype=np.uint8)

    line_color = (random.randint(15, 45),) * 3
    text_color = (random.randint(10, 35),) * 3
    thickness = random.choice([1, 2])

    for r in range(n_rows + 1):
        y = margin + r * cell_size
        cv2.line(img, (margin, y), (margin + grid_w, y), line_color, thickness, cv2.LINE_AA)

    for c in range(n_cols + 1):
        x = margin + c * cell_size
        cv2.line(img, (x, margin), (x, margin + grid_h), line_color, thickness, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = cell_size / 65.0
    for r in range(n_rows):
        for c in range(n_cols):
            ch = random.choice(string.ascii_uppercase)
            (tw, th), _ = cv2.getTextSize(ch, font, font_scale, 2)
            cx = margin + c * cell_size + (cell_size - tw) // 2
            cy = margin + r * cell_size + (cell_size + th) // 2
            cv2.putText(img, ch, (cx, cy), font, font_scale, text_color, 2, cv2.LINE_AA)

    corners = np.array([
        [margin, margin],
        [margin + grid_w, margin],
        [margin + grid_w, margin + grid_h],
        [margin, margin + grid_h],
    ], dtype=np.float32)

    return img, corners


def apply_rotation_and_perspective(img: np.ndarray, corners: np.ndarray, angle_deg: float, perspective_strength: float = 0.14):
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)

    scale = 0.85
    M_rot = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M_rot_3x3 = np.vstack([M_rot, [0.0, 0.0, 1.0]]).astype(np.float64)

    corners_f64 = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    ones = np.ones((4, 1), dtype=np.float64)
    corners_h = np.hstack([corners_f64, ones])
    rot_corners = (corners_h @ M_rot_3x3.T)[:, :2]
    src_pts = np.ascontiguousarray(rot_corners, dtype=np.float32).reshape(4, 1, 2)

    grid_diag = float(np.linalg.norm(rot_corners[2] - rot_corners[0]))
    max_shift = grid_diag * perspective_strength
    shifts = np.random.uniform(-max_shift, max_shift, size=(4, 2))
    dst_corners = rot_corners + shifts
    dst_pts = np.ascontiguousarray(dst_corners, dtype=np.float32).reshape(4, 1, 2)

    M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
    M_total = (M_persp.astype(np.float64) @ M_rot_3x3)

    bg_color = tuple(int(c) for c in img[0, 0])
    warped = cv2.warpPerspective(
        img,
        M_total,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_color,
    )

    return warped, dst_corners.astype(np.float32)


def apply_lighting_and_noise(img: np.ndarray, shadow_intensity: float, blur_ksize: int, noise_std: float):
    h, w = img.shape[:2]
    img_f = img.astype(np.float32)

    theta = random.uniform(0, 2 * np.pi)
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xv, yv = np.meshgrid(x, y)
    gradient = (xv * np.cos(theta) + yv * np.sin(theta))
    illumination = 1.0 + shadow_intensity * gradient
    img_f *= illumination[:, :, None]

    if blur_ksize >= 3 and blur_ksize % 2 == 1:
        img_f = cv2.GaussianBlur(img_f, (blur_ksize, blur_ksize), 0)

    if noise_std > 0:
        noise = np.random.normal(0, noise_std, img_f.shape).astype(np.float32)
        img_f += noise

    return np.clip(img_f, 0, 255).astype(np.uint8)


def render_negative_sample(neg_type: str, img_w: int = 800, img_h: int = 900) -> np.ndarray:
    bg_val = random.randint(215, 250)
    img = np.full((img_h, img_w, 3), bg_val, dtype=np.uint8)
    ink_color = (random.randint(15, 55),) * 3

    if neg_type == "blank_surface":
        for _ in range(random.randint(0, 3)):
            x1, y1 = random.randint(50, img_w - 150), random.randint(50, img_h - 150)
            x2, y2 = x1 + random.randint(40, 140), y1 + random.randint(20, 80)
            cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)

    elif neg_type == "text_page":
        font = cv2.FONT_HERSHEY_SIMPLEX
        y = 80
        line_step = random.randint(28, 38)
        while y < img_h - 70:
            x = random.randint(60, 100)
            while x < img_w - 120:
                word_len = random.randint(3, 9)
                word = "".join(random.choices(string.ascii_letters, k=word_len))
                scale = random.uniform(0.55, 0.72)
                cv2.putText(img, word, (x, y), font, scale, ink_color, 1, cv2.LINE_AA)
                (tw, _), _ = cv2.getTextSize(word, font, scale, 1)
                x += tw + random.randint(14, 28)
            y += line_step

    elif neg_type == "ruled_lines":
        step = random.randint(36, 56)
        horizontal_only = random.choice([True, False])
        if horizontal_only:
            for y in range(90, img_h - 80, step):
                cv2.line(img, (70, y), (img_w - 70, y), ink_color, 1, cv2.LINE_AA)
        else:
            for x in range(90, img_w - 80, step):
                cv2.line(img, (x, 70), (x, img_h - 70), ink_color, 1, cv2.LINE_AA)

    elif neg_type == "random_lines":
        for _ in range(random.randint(15, 30)):
            p1 = (random.randint(40, img_w - 40), random.randint(40, img_h - 40))
            p2 = (random.randint(40, img_w - 40), random.randint(40, img_h - 40))
            cv2.line(img, p1, p2, ink_color, random.choice([1, 2]), cv2.LINE_AA)

        x1, y1 = random.randint(80, 180), random.randint(80, 180)
        x2, y2 = random.randint(img_w - 220, img_w - 80), random.randint(img_h - 220, img_h - 80)
        cv2.rectangle(img, (x1, y1), (x2, y2), ink_color, 2)

    else:
        raise ValueError(f"Unknown negative type: {neg_type}")

    shadow_intensity = round(random.uniform(0.08, 0.35), 2)
    blur_ksize = random.choice([0, 3, 5])
    noise_std = round(random.uniform(2.0, 10.0), 1)
    return apply_lighting_and_noise(img, shadow_intensity, blur_ksize, noise_std)


def generate_dataset(out_dir: Path = ROOT / "data" / "t2_samples", num_positives: int = 12, num_negatives_per_type: int = 4, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_shapes = [
        (8, 8), (10, 10), (12, 12), (14, 14), (16, 16),
        (8, 12), (12, 8), (9, 14), (15, 10), (11, 16), (16, 11), (10, 15)
    ]

    gt_path = out_dir / "ground_truth.json"
    if gt_path.exists():
        with open(gt_path, "r", encoding="utf-8") as f:
            ground_truth = json.load(f)
    else:
        ground_truth = {}
    cell_size = 48
    margin = 120
    for idx in range(num_positives):
        n_rows, n_cols = grid_shapes[idx % len(grid_shapes)]
        angle_deg = round(random.uniform(-25.0, 25.0), 2)
        perspective_strength = round(random.uniform(0.05, 0.16), 3)
        shadow_intensity = round(random.uniform(0.10, 0.35), 2)
        blur_ksize = random.choice([0, 3, 5])
        noise_std = round(random.uniform(2.0, 10.0), 1)

        img, raw_corners = render_clean_grid(n_rows, n_cols)
        warped, true_corners = apply_rotation_and_perspective(img, raw_corners, angle_deg, perspective_strength)
        final_img = apply_lighting_and_noise(warped, shadow_intensity, blur_ksize, noise_std)

        img_filename = f"synth_{idx:02d}_{n_rows}x{n_cols}.png"
        cv2.imwrite(str(out_dir / img_filename), final_img)

        Hm = cv2.getPerspectiveTransform(
            np.asarray(raw_corners, dtype=np.float32),
            np.asarray(true_corners, dtype=np.float32),
        )
        pre = np.array(
            [
                [[margin + (cc + 0.5) * cell_size, margin + (rr + 0.5) * cell_size] for cc in range(n_cols)]
                for rr in range(n_rows)
            ],
            dtype=np.float32,
        )
        ctr = cv2.perspectiveTransform(pre.reshape(-1, 1, 2), Hm).reshape(n_rows, n_cols, 2)

        ground_truth[img_filename] = {
            "label": "positive",
            "n_rows": n_rows,
            "n_cols": n_cols,
            "is_square": n_rows == n_cols,
            "rotation_deg": angle_deg,
            "perspective_strength": perspective_strength,
            "shadow_intensity": shadow_intensity,
            "blur_ksize": blur_ksize,
            "noise_std": noise_std,
            "corners_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in true_corners],
            "cell_centers_xy": [
                [[round(float(x), 2), round(float(y), 2)] for x, y in row] for row in ctr
            ],
        }

    neg_types = ["text_page", "blank_surface", "ruled_lines", "random_lines"]
    neg_idx = 0
    for neg_type in neg_types:
        for _ in range(num_negatives_per_type):
            neg_img = render_negative_sample(neg_type)
            img_filename = f"neg_{neg_idx:02d}_{neg_type}.png"
            cv2.imwrite(str(out_dir / img_filename), neg_img)

            ground_truth[img_filename] = {
                "label": "negative",
                "neg_type": neg_type,
            }
            neg_idx += 1

    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=2, ensure_ascii=False)

    print(f"Generated {num_positives} positive and {neg_idx} negative samples in '{out_dir}'.")


if __name__ == "__main__":
    generate_dataset()
