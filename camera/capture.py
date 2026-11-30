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
        self._stream_active = False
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
                self._stream_active = True
                return True
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            cap = self._open_capture()
            if cap is not None and cap.isOpened():
                self._cap = cap
                self._grab_seq = 0
                self._decoded_seq = 0
                self._latest_frame = None
                self._stream_active = True
                return True
            if cap is not None:
                cap.release()
            self._stream_active = False
            return False

    async def start_stream(self) -> bool:
        if not self._running:
            return False
        loop = asyncio.get_running_loop()
        ok = await loop.run_in_executor(None, self._open_stream_sync)
        if ok:
            self._stream_event.set()
            logger.info("camera %d continuous stream started", self._index)
        return ok

    async def stop_stream(self) -> None:
        self._stream_event.clear()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._release_capture)
        logger.info("camera %d continuous stream stopped", self._index)

    async def get_frame(self) -> np.ndarray | None:
        if not self._running:
            return None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._retrieve_or_snapshot)

    def _grab_frame(self) -> bool:
        with self._cap_lock:
            if not self._stream_active or self._cap is None:
                return True
            if self._cap.grab():
                self._grab_seq += 1
                return True
            return False

    def _retrieve_or_snapshot(self) -> np.ndarray | None:
        with self._cap_lock:
            if not self._running:
                return None

            if self._stream_active and self._cap is not None:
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
        while self._running:
            await self._stream_event.wait()
            if not self._running:
                break
            grabbed = await loop.run_in_executor(None, self._grab_frame)
            if not grabbed and self._stream_event.is_set():
                logger.warning("camera %d stream stalled, reopening...", self._index)
                await loop.run_in_executor(None, self._release_capture)
                await asyncio.sleep(0.2)
                if self._stream_event.is_set():
                    await loop.run_in_executor(None, self._open_stream_sync)

    def _release_capture(self) -> None:
        with self._cap_lock:
            self._stream_active = False
            self._latest_frame = None
            self._grab_seq = 0
            self._decoded_seq = 0
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    async def stop(self) -> None:
        self._running = False
        self._stream_event.clear()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._release_capture)
        logger.info("camera stopped")
