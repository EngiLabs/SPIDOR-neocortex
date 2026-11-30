import asyncio
import logging
import threading

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraCapture:
    def __init__(self, index: int, width: int, height: int, fps: int):
        self._index = index
        self._width = width
        self._height = height
        self._fps = fps
        self._cap: cv2.VideoCapture | None = None
        self._cap_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._grab_seq = 0
        self._decoded_seq = 0
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._cap = await loop.run_in_executor(None, self._open_capture)
        if self._cap and self._cap.isOpened():
            self._running = True
            logger.info("camera %d started (%dx%d @ %dfps)", self._index, self._width, self._height, self._fps)
        else:
            self._running = False
            logger.warning("camera %d unavailable", self._index)

    def _open_capture(self) -> cv2.VideoCapture | None:
        try:
            cap = cv2.VideoCapture(self._index)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            cap.set(cv2.CAP_PROP_FPS, self._fps)
            return cap
        except Exception:
            return None

    async def get_frame(self) -> np.ndarray | None:
        if not self._running or self._cap is None:
            return None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._retrieve_frame)

    def _grab_frame(self) -> bool:
        with self._cap_lock:
            if self._cap is None:
                return False
            if self._cap.grab():
                self._grab_seq += 1
                return True
            return False

    def _retrieve_frame(self) -> np.ndarray | None:
        with self._cap_lock:
            if self._cap is None:
                return None
            if self._grab_seq == 0:
                ret, frame = self._cap.read()
                if ret and frame is not None:
                    self._grab_seq += 1
                    self._decoded_seq = self._grab_seq
                    self._latest_frame = frame
                    return frame.copy()
                return None
            if self._decoded_seq == self._grab_seq and self._latest_frame is not None:
                return self._latest_frame.copy()
            ret, frame = self._cap.retrieve()
            if ret and frame is not None:
                self._decoded_seq = self._grab_seq
                self._latest_frame = frame
                return frame.copy()
            return None

    async def run_continuous(self) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            grabbed = await loop.run_in_executor(None, self._grab_frame)
            if not grabbed:
                await asyncio.sleep(0.01)

    def _release_capture(self) -> None:
        with self._cap_lock:
            self._latest_frame = None
            self._grab_seq = 0
            self._decoded_seq = 0
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    async def stop(self) -> None:
        self._running = False
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._release_capture)
        logger.info("camera stopped")
