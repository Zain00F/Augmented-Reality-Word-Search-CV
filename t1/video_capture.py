import time
from pathlib import Path
from typing import Iterator, Optional, Tuple
import cv2 as cv
import numpy as np


class Video:
    def __init__(self, source: str, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self._images: list[Path] = []
        self._idx = 0
        self.cap: Optional[cv.VideoCapture] = None

        path = Path(source)
        if source.isdigit():
            self.cap = cv.VideoCapture(int(source))
            self.cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv.CAP_PROP_BUFFERSIZE, 1)  
        elif path.is_dir():
            exts = {".png", ".jpg", ".jpeg", ".bmp"}
            self._images = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)
        else:
            self.cap = cv.VideoCapture(str(path))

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
            yield frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
    def stream(self) -> None:
        window_name = "VideoSource Stream"
        cv.namedWindow(window_name, cv.WINDOW_NORMAL)
        now = time.perf_counter()
        try:
            for frame in self:
                cv.imshow(window_name, frame)
                if (cv.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            self.release()
            cv.destroyAllWindows()