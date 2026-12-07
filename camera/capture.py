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
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._running = False
        self._stream_wanted = False
        self._stream_event = asyncio.Event()

    @property
    def running(self) -> bool:
        return self._running

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        available = await loop.run_in_executor(None, self._probe_capture)
        if available:
            self._running = True
            logger.info("camera %d started (%dx%d @ %dfps)", self._index, self._width, self._height, self._fps)
        else:
            self._running = False
            logger.warning("camera %d unavailable", self._index)

    def _open_capture(self, index: int | None = None) -> cv2.VideoCapture | None:
        idx = self._index if index is None else index
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                cap.release()
                return None
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            cap.set(cv2.CAP_PROP_FPS, self._fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            return cap
        except Exception:
            return None

    def _probe_capture(self) -> bool:
        with self._cap_lock:
            cap = self._open_capture()
            if cap is None:
                return False
            try:
                return bool(cap.isOpened())
            finally:
                cap.release()

    def _open_stream_sync(self) -> bool:
        with self._cap_lock:
            if self._cap is not None and self._cap.isOpened():
                return True
            if self._cap is not None:
                self._cap.release()
                self._cap = None

            # Try configured index first, then fallback indices in case USB re-enumerated the camera
            candidates = [self._index] + [i for i in (0, 1, 2) if i != self._index]
            for idx in candidates:
                cap = self._open_capture(idx)
                if cap is not None and cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        self._cap = cap
                        if idx != self._index:
                            logger.info("camera re-enumerated: switched from index %d to %d", self._index, idx)
                            self._index = idx
                        with self._frame_lock:
                            self._latest_frame = frame
                        return True
                    cap.release()
            return False

    async def start_stream(self) -> bool:
        if not self._running:
            return False
        self._stream_wanted = True
        with self._frame_lock:
            self._latest_frame = None
        loop = asyncio.get_running_loop()
        ok = await loop.run_in_executor(None, self._open_stream_sync)
        if ok:
            self._stream_event.set()
            logger.info("camera %d continuous stream started", self._index)
        else:
            self._stream_wanted = False
        return ok

    async def stop_stream(self) -> None:
        self._stream_wanted = False
        self._stream_event.clear()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._release_capture)
        logger.info("camera %d continuous stream stopped", self._index)

    async def get_frame(self) -> np.ndarray | None:
        if not self._running:
            return None
        if self._stream_wanted:
            with self._frame_lock:
                if self._latest_frame is not None:
                    return self._latest_frame.copy()
            return None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._snapshot_frame)

    def _read_stream_frame(self) -> bool:
        with self._cap_lock:
            if not self._stream_wanted:
                return True
            if self._cap is None or not self._cap.isOpened():
                return False
            ret, frame = self._cap.read()
            if not ret or frame is None:
                return False
        with self._frame_lock:
            self._latest_frame = frame
        return True

    def _snapshot_frame(self) -> np.ndarray | None:
        with self._cap_lock:
            if not self._running or self._stream_wanted:
                return None
            cap = self._open_capture()
            if cap is None:
                return None
            try:
                if not cap.isOpened():
                    return None
                ret, frame = cap.read()
                if ret and frame is not None:
                    return frame
                return None
            finally:
                cap.release()

    async def run_continuous(self) -> None:
        loop = asyncio.get_running_loop()
        reopen_attempts = 0
        while self._running:
            await self._stream_event.wait()
            if not self._running:
                break
            ok = await loop.run_in_executor(None, self._read_stream_frame)
            if ok:
                reopen_attempts = 0
            elif self._stream_wanted and self._stream_event.is_set():
                reopen_attempts += 1
                if reopen_attempts == 1 or reopen_attempts % 5 == 0:
                    logger.warning(
                        "camera %d stream stalled (attempt %d), reopening...",
                        self._index,
                        reopen_attempts,
                    )
                await loop.run_in_executor(None, self._release_capture)
                await asyncio.sleep(1.0)
                if self._running and self._stream_wanted and self._stream_event.is_set():
                    reopened = await loop.run_in_executor(None, self._open_stream_sync)
                    if reopened:
                        logger.info("camera %d stream recovered after %d attempt(s)", self._index, reopen_attempts)
                        reopen_attempts = 0

    def _release_capture(self) -> None:
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        with self._frame_lock:
            self._latest_frame = None

    async def stop(self) -> None:
        self._running = False
        self._stream_wanted = False
        self._stream_event.clear()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._release_capture)
        logger.info("camera stopped")
