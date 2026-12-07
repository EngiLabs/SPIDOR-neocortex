import logging
import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame

from config import CAMERA_HEIGHT, CAMERA_WIDTH


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from camera.capture import CameraCapture
    from network.ws_client import WebSocketClient

logger = logging.getLogger(__name__)


class CameraStreamTrack(VideoStreamTrack):
    def __init__(self, camera: "CameraCapture"):
        super().__init__()
        self._camera = camera
        self._blank_frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()
        frame_data = await self._camera.get_frame()
        if frame_data is None:
            frame_data = self._blank_frame
        video_frame = VideoFrame.from_ndarray(frame_data, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame


class WebRTCClient:
    def __init__(self, camera: "CameraCapture", ws_client: "WebSocketClient"):
        self._camera = camera
        self._ws_client = ws_client
        self._pc: RTCPeerConnection | None = None

    async def setup(self) -> None:
        self._ws_client.on("webrtc_answer", self._handle_answer)
        self._ws_client.on("webrtc_ice", self._handle_ice_candidate)

    async def start_offer(self) -> None:
        if self._pc is not None:
            await self.stop()

        await self._camera.start_stream()
        pc = RTCPeerConnection()
        self._pc = pc
        track = CameraStreamTrack(self._camera)
        pc.addTrack(track)

        @pc.on("connectionstatechange")
        async def on_state_change() -> None:
            if self._pc is pc and pc.connectionState in ("failed", "closed", "disconnected"):
                await self.stop()

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)

        await self._ws_client.send_message("webrtc_offer", {
            "sdp": pc.localDescription.sdp,
            "sdp_type": pc.localDescription.type,
        })
        logger.info("WRTC offer sent")

    async def _handle_answer(self, message: dict) -> None:
        if self._pc is None:
            return
        answer = RTCSessionDescription(sdp=message["sdp"], type=message["sdp_type"])
        await self._pc.setRemoteDescription(answer)
        logger.info("WRTC answer received")

    async def _handle_ice_candidate(self, message: dict) -> None:
        if self._pc is None:
            return
        candidate = message.get("candidate")
        if candidate:
            await self._pc.addIceCandidate(candidate)

    async def stop(self) -> None:
        if self._pc:
            pc = self._pc
            self._pc = None
            await pc.close()
        await self._camera.stop_stream()
        logger.info("WRTC stopped")
