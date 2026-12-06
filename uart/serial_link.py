import asyncio
import logging

import serial_asyncio

from .protocol import Frame, HEADER

logger = logging.getLogger(__name__)


class SerialLink:
    def __init__(self, port: str, baudrate: int):
        self._port = port
        self._baudrate = baudrate
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        try:
            self._reader, self._writer = await serial_asyncio.open_serial_connection(
                url=self._port,
                baudrate=self._baudrate,
            )
            self._connected = True
            logger.info("UART connected on %s @ %d", self._port, self._baudrate)
        except Exception as e:
            self._connected = False
            logger.warning("UART unavailable on %s: %s", self._port, e)

    async def send(self, frame: Frame) -> None:
        if not self._connected or self._writer is None:
            logger.debug("send skipped, UART not connected")
        else:
            data = frame.encode()
            self._writer.write(data)
            await self._writer.drain()

    async def receive(self) -> Frame | None:
        if not self._connected or self._reader is None:
            await asyncio.sleep(1)
            return None
        try:
            prev = 0
            while True:
                b = (await self._reader.readexactly(1))[0]
                if prev == HEADER[0] and b == HEADER[1]:
                    break
                prev = b

            length_byte = await self._reader.readexactly(1)
            if length_byte[0] == 0:
                logger.warning("UART frame error: zero length")
                return None
            body_crc = await self._reader.readexactly(length_byte[0] + 1)
            return Frame(HEADER + length_byte + body_crc)
        except ValueError as e:
            logger.warning("UART frame error: %s", e)
            return None
        except Exception as e:
            logger.warning("UART read error: %s", e)
            self._connected = False
            return None

    async def disconnect(self) -> None:
        if self._writer:
            self._writer.close()
        self._connected = False
        logger.info("UART disconnected")
