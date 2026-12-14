import time
from pathlib import Path
from typing import Iterator, Optional
import cv2 as cv
import numpy as np
from common.config import IMAGE_EXTS, SNAPSHOTS_DIR, VIDEO_CFG, VideoConfig, UI_CFG
from common.models import StageTimings, FramePacket


def compose_view(
    base_bgr: np.ndarray,
    packet: FramePacket,
    fps_ema: float,
    fps_med: float,
    state_label: str,
    timings: StageTimings,
    debug_mode: bool,
    toast: str = "",
) -> np.ndarray:
    img = base_bgr.copy()

    if debug_mode:
        iw, ih = UI_CFG.debug_inset_size
        iw = min(iw, img.shape[1] // 2)
        ih = min(ih, img.shape[0] // 2)
        inset = cv.cvtColor(cv.resize(packet.binary, (iw, ih)), cv.COLOR_GRAY2BGR)
        img[10 : 10 + ih, img.shape[1] - iw - 10 : img.shape[1] - 10] = inset

    lines = [
        f"FPS: {fps_ema:.1f} (med {fps_med:.1f}) | {state_label} | Blur: {packet.blur_score:.0f}",
        (
            f"T1:{timings.t1_ms:.1f}  T2:{timings.t2_ms:.1f}  "
            f"T3:{timings.t3_ms:.1f}  T4:{timings.t4_ms:.1f}  "
            f"T5:{timings.t5_ms:.1f} ms"
        ),
    ]
    cv.rectangle(img, (10, 10), (720, 74), (0, 0, 0), -1)
    cv.putText(img, lines[0], (18, 36), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv.putText(img, lines[1], (18, 62), cv.FONT_HERSHEY_SIMPLEX, 0.52, (200, 255, 200), 1)

    if toast:
        (tw, _), _ = cv.getTextSize(toast, cv.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        cv.putText(
            img,
            toast,
            ((img.shape[1] - tw) // 2, img.shape[0] - 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 255, 0),
            2,
        )
    return img


def window_closed(window_name: str) -> bool:
    return cv.getWindowProperty(window_name, cv.WND_PROP_VISIBLE) < 1



class Video:
    def __init__(self, source: str | int, cfg: VideoConfig = VIDEO_CFG) -> None:
        self.cfg = cfg
        self.source = str(source)
        self.cap: Optional[cv.VideoCapture] = None
        self._images: list[Path] = []
        self._idx = 0
        self._run_dir: Optional[Path] = None
        self.is_live_camera = False

        if self.source.isdigit():
            self.is_live_camera = True
            self.cap = cv.VideoCapture(int(self.source))
        else:
            path = Path(self.source)
            if not path.exists():
                raise ValueError(f"Source path '{source}' does not exist.")
            if path.is_dir():
                self._images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
                if not self._images:
                    raise ValueError(f"No supported images found in '{source}'.")
            elif path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                self._images = [path]
            elif path.is_file():
                self.cap = cv.VideoCapture(str(path))
            else:
                raise ValueError(f"Unsupported source: '{source}'.")

        if self.cap is not None:
            if not self.cap.isOpened():
                raise RuntimeError(f"Failed to open video source '{source}'.")
            self.cap.set(cv.CAP_PROP_FRAME_WIDTH, cfg.width)
            self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, cfg.height)
            self.cap.set(cv.CAP_PROP_BUFFERSIZE, cfg.buffer_size)

    @property
    def is_single_image(self) -> bool:
        return self.cap is None and len(self._images) == 1

    def restart(self) -> None:
        """Rewinds image, image folder, or video file back to the first frame."""
        if self.cap is not None:
            if not self.is_live_camera:
                self.cap.set(cv.CAP_PROP_POS_FRAMES, 0)
        else:
            self._idx = 0

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            if self.cap is not None:
                ret, frame = self.cap.read()
                if not ret:
                    break
            else:
                if self._idx >= len(self._images):
                    break
                frame = cv.imread(str(self._images[self._idx]))
                self._idx += 1
                if frame is None:
                    continue

            if self.cfg.mirror:
                frame = cv.flip(frame, 1)
            yield frame

    def save_snapshot(self, frame: np.ndarray) -> str:
        """Saves an unannotated raw frame into a timestamped run directory."""
        if self._run_dir is None:
            self._run_dir = Path(SNAPSHOTS_DIR) / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
            self._run_dir.mkdir(parents=True, exist_ok=True)
        idx = len(list(self._run_dir.glob("frame_*.png"))) + 1
        out_file = self._run_dir / f"frame_{idx:04d}.png"
        return f"Saved {out_file.name}" if cv.imwrite(str(out_file), frame) else "Save failed"

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "Video":
        return self

    def __exit__(self, *_) -> None:
        self.release()


def draw_hud(
    img: np.ndarray,
    fps_ema: float,
    fps_med: float,
    state: str,
    timings: StageTimings,
    toast: str = "",
) -> None:
    lines = [
        f"FPS: {fps_ema:.1f} (med {fps_med:.1f}) | State: {state}",
        (
            f"T1:{timings.t1_ms:.1f}  T2:{timings.t2_ms:.1f}  "
            f"T3:{timings.t3_ms:.1f}  T4:{timings.t4_ms:.1f}  "
            f"T5:{timings.t5_ms:.1f} ms"
        ),
    ]
    cv.rectangle(img, (10, 10), (540, 74), (0, 0, 0), -1)
    cv.putText(img, lines[0], (18, 36), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv.putText(img, lines[1], (18, 62), cv.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)

    if toast:
        (tw, _), _ = cv.getTextSize(toast, cv.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv.putText(
            img,
            toast,
            ((img.shape[1] - tw) // 2, img.shape[0] - 30),
            cv.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
        )