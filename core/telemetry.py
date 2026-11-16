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

    async def run(self) -> None:
        self._running = True
        logger.info("telemetry collector started")
        while self._running:
            await self._request_telemetry()
            frame = await self._serial.receive()
            if frame:
                telemetry = self._parse_telemetry(frame)
                if telemetry:
                    await self._ws.send_message("telemetry", {"data": telemetry, "payload": telemetry})
            await asyncio.sleep(self._poll_interval)

    async def _request_telemetry(self) -> None:
        await self._serial.send(Frame(Command.REQUEST_TELEMETRY))

    @staticmethod
    def _parse_telemetry(frame: Frame) -> dict | None:
        if len(frame.payload) < 2:
            return None
        try:
            if len(frame.payload) >= 27:
                accel_x, accel_y, accel_z = struct.unpack_from("<3f", frame.payload, 0)
                gyro_x, gyro_y, gyro_z = struct.unpack_from("<3f", frame.payload, 12)
                ir_lf = (frame.payload[24] << 8) | frame.payload[25]
                battery_high = frame.payload[26]
                raw_adc = battery_high << 2
                voltage = round(raw_adc * (5.0 / 1024.0) * 2.0, 2)
                pct = max(0, min(100, int((voltage - 6.0) / 2.4 * 100)))
                return {
                    "battery_voltage": voltage,
                    "battery_percent": pct,
                    "ir_sensors": [float(ir_lf)],
                    "imu": {
                        "accel": [round(accel_x, 2), round(accel_y, 2), round(accel_z, 2)],
                        "gyro": [round(gyro_x, 2), round(gyro_y, 2), round(gyro_z, 2)],
                    }
                }
            else:
                battery_mv = struct.unpack_from("<H", frame.payload, 0)[0]
                voltage = round(battery_mv / 1000.0, 2)
                pct = max(0, min(100, int((voltage - 6.0) / 2.4 * 100)))
                return {
                    "battery_voltage": voltage,
                    "battery_percent": pct,
                    "ir_sensors": [],
                }
        except struct.error:
            logger.warning("failed to parse telemetry frame")
            return None

    async def stop(self) -> None:
        self._running = False
        logger.info("telemetry collector stopped")
