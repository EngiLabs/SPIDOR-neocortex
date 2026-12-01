import asyncio
import logging
import struct

from uart.protocol import Command, Frame
from uart.serial_link import SerialLink
from network.ws_client import WebSocketClient

logger = logging.getLogger(__name__)


class TelemetryCollector:
    def __init__(self, serial_link: SerialLink, ws_client: WebSocketClient, poll_interval: float = .1):
        self._serial = serial_link
        self._ws = ws_client
        self._poll_interval = poll_interval
        self._running = False
        self.latest_telemetry: dict | None = None
        self._fresh_event = asyncio.Event()

    async def run(self) -> None:
        self._running = True
        logger.info("telemetry collector started")
        while self._running:
            await self._request_telemetry()
            frame = await self._serial.receive()
            if frame and frame.command_id == Command.REQUEST_TELEMETRY:
                telemetry = self._parse_telemetry(frame)
                if telemetry:
                    self.latest_telemetry = telemetry
                    self._fresh_event.set()
                    await self._ws.send_message("telemetry", {"data": telemetry, "payload": telemetry})
            await asyncio.sleep(self._poll_interval)

    async def get_fresh_telemetry(self, timeout: float = 0.5) -> dict | None:
        self._fresh_event.clear()
        if not self._running:
            await self._request_telemetry()
        try:
            await asyncio.wait_for(self._fresh_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        return self.latest_telemetry

    async def _request_telemetry(self) -> None:
        await self._serial.send(Frame(Command.REQUEST_TELEMETRY))

    @staticmethod
    def _parse_telemetry(frame: Frame) -> dict | None:
        if len(frame.payload) < 39:
            return None
        try:
            accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z, \
            ir_lf, ir_rf, ir_lb, ir_rb, \
            dx_mm, dz_mm, dpsi_mrad, status_flags = struct.unpack_from("<6f4H3hB", frame.payload, 0)
            return {
                "ir_sensors": [float(ir_lf), float(ir_rf), float(ir_lb), float(ir_rb)],
                "imu": {
                    "accel": [round(accel_x, 4), round(accel_y, 4), round(accel_z, 4)],
                    "gyro": [round(gyro_x, 4), round(gyro_y, 4), round(gyro_z, 4)],
                },
                "odom_delta": {
                    "dx_mm": int(dx_mm),
                    "dz_mm": int(dz_mm),
                    "dpsi_mrad": int(dpsi_mrad),
                },
                "status_flags": int(status_flags),
            }
        except struct.error:
            logger.warning("failed to parse telemetry frame")
            return None

    async def stop(self) -> None:
        self._running = False
        logger.info("telemetry collector stopped")
