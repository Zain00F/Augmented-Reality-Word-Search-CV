import time
import cv2 as cv
import numpy as np
from common.config import PREPROCESS_CFG, PreprocessConfig
from common.models import FramePacket


class Preprocessor:
    """T1 preprocessing: downscaling, denoising, illumination-robust thresholding, and blur scoring."""

    def __init__(self, cfg: PreprocessConfig = PREPROCESS_CFG) -> None:
        self.cfg = cfg
        self._frame_id = 0
        self._clahe = cv.createCLAHE(
            clipLimit=cfg.clahe_clip_limit,
            tileGridSize=cfg.clahe_tile_grid,
        )

    def denoise(self, gray: np.ndarray) -> np.ndarray:
        m = self.cfg.denoise_method
        if m == "none":
            return gray
        if m == "median":
            return cv.medianBlur(gray, self.cfg.median_ksize | 1)
        if m == "bilateral":
            return cv.bilateralFilter(
                gray,
                d=self.cfg.bilateral_d,
                sigmaColor=self.cfg.bilateral_sigma_color,
                sigmaSpace=self.cfg.bilateral_sigma_space,
            )
        k = self.cfg.gaussian_ksize | 1
        return cv.GaussianBlur(gray, (k, k), 0)

    def threshold(self, denoised: np.ndarray) -> np.ndarray:
        m = self.cfg.threshold_method
        block = self.cfg.adaptive_block_size | 1
        c = self.cfg.adaptive_c

        if m == "otsu":
            _, mask = cv.threshold(denoised, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
            return mask
        if m == "adaptive_mean":
            return cv.adaptiveThreshold(
                denoised, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, block, c
            )
        if m == "clahe_adaptive":
            eq = self._clahe.apply(denoised)
            return cv.adaptiveThreshold(
                eq, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block, c
            )
        if m == "bg_norm_adaptive":
            k = self.cfg.bg_norm_ksize | 1
            bg = cv.GaussianBlur(denoised, (k, k), 0)
            norm = cv.divide(denoised, np.maximum(bg, 1), scale=255)
            return cv.adaptiveThreshold(
                norm, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block, c
            )
        return cv.adaptiveThreshold(
            denoised, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block, c
        )

    def process(self, frame_bgr: np.ndarray, *, need_detection: bool = True) -> FramePacket:
        self._frame_id += 1
        h, w = frame_bgr.shape[:2]

        if w > self.cfg.detect_width:
            scale = self.cfg.detect_width / float(w)
            downscaled = cv.resize(
                frame_bgr,
                (self.cfg.detect_width, int(round(h * scale))),
                interpolation=cv.INTER_AREA,
            )
        else:
            scale = 1.0
            downscaled = frame_bgr

        gray = cv.cvtColor(downscaled, cv.COLOR_BGR2GRAY)
        denoised = self.denoise(gray) if need_detection else None
        binary = self.threshold(denoised) if need_detection else None
        blur_score = float(cv.Laplacian(gray, cv.CV_64F).var())

        return FramePacket(
            frame_id=self._frame_id,
            timestamp=time.perf_counter(),
            full_bgr=frame_bgr,
            downscaled_bgr=downscaled,
            scale_factor=scale,
            gray=gray,
            denoised=denoised,
            binary=binary,
            blur_score=blur_score,
        )
