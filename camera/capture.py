import asyncio
import logging
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraCapture:
    def __init__(self, index: int, width: int, height: int, fps: int):
        self._index = index
        self._active_index: int | None = None
        self._width = width
        self._height = height
        self._fps = fps
        self._cap: cv2.VideoCapture | None = None
        self._cap_lock = threading.Lock()
        self._lock = asyncio.Lock()
        self._latest_frame: np.ndarray | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, self._open_capture)
        if result is not None:
            idx, cap, first_frame = result
            self._cap = cap
            self._active_index = idx
            async with self._lock:
                self._latest_frame = first_frame
            self._running = True
            logger.info("camera %d started (%dx%d @ %dfps)", idx, self._width, self._height, self._fps)
        else:
            self._running = False
            logger.warning("no working camera found (preferred index %d)", self._index)

    def _candidate_indices(self) -> list[int]:
        if sys.platform.startswith("linux"):
            video_devs = sorted(
                int(p.name.removeprefix("video"))
                for p in Path("/dev").glob("video*")
                if p.name.removeprefix("video").isdigit()
            )
            candidates: list[int] = []
            if self._index in video_devs:
                candidates.append(self._index)
            for idx in video_devs:
                if idx not in candidates:
                    candidates.append(idx)
            return candidates

        candidates = [self._index] if self._index >= 0 else []
        for idx in range(5):
            if idx not in candidates:
                candidates.append(idx)
        return candidates

    def _try_open(self, idx: int) -> tuple[cv2.VideoCapture, np.ndarray] | None:
        cap: cv2.VideoCapture | None = None
        try:
            cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                cap.release()
                return None
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            cap.set(cv2.CAP_PROP_FPS, self._fps)
            ret, frame = cap.read()
            if ret and frame is not None:
                return cap, frame
            cap.release()
            return None
        except Exception:
            if cap is not None:
                cap.release()
            return None

    def _open_capture(self) -> tuple[int, cv2.VideoCapture, np.ndarray] | None:
        for idx in self._candidate_indices():
            opened = self._try_open(idx)
            if opened is not None:
                cap, first_frame = opened
                return idx, cap, first_frame
        return None

    async def _capture_frame(self) -> np.ndarray | None:
        if not self._running or self._cap is None:
            return None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._read_frame)

    async def get_frame(self) -> np.ndarray | None:
        if not self._running or self._cap is None:
            return None
        async with self._lock:
            if self._latest_frame is not None:
                return self._latest_frame.copy()
        return await self._capture_frame()

    def _read_frame(self) -> np.ndarray | None:
        with self._cap_lock:
            if self._cap is None:
                return None
            ret, frame = self._cap.read()
            if ret:
                return frame
            return None

    async def _reconnect(self) -> bool:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._release_capture)
        result = await loop.run_in_executor(None, self._open_capture)
        if result is not None:
            idx, cap, first_frame = result
            with self._cap_lock:
                self._cap = cap
                self._active_index = idx
            async with self._lock:
                self._latest_frame = first_frame
            logger.info("camera reconnected on index %d", idx)
            return True
        return False

    async def run_continuous(self) -> None:
        failures = 0
        while self._running:
            frame = await self._capture_frame()
            if frame is not None:
                failures = 0
                async with self._lock:
                    self._latest_frame = frame
            else:
                failures += 1
                if failures >= 30:
                    logger.warning("camera %s stopped returning frames, searching again...", self._active_index)
                    if await self._reconnect():
                        failures = 0
                    else:
                        await asyncio.sleep(1.0)
                else:
                    await asyncio.sleep(0.01)

    def _release_capture(self) -> None:
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    async def stop(self) -> None:
        self._running = False
        async with self._lock:
            self._latest_frame = None
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._release_capture)
        logger.info("camera stopped")
