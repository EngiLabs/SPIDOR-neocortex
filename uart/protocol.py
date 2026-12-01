from enum import IntEnum
from typing import overload, Any


HEADER = bytes([0xAA, 0x55])


class Command(IntEnum):
    SET_TWIST = 0x01
    STOP = 0x02
    SET_GAIT_PARAMS = 0x03
    SET_BODY_POSE = 0x04
    GOTO_DELTA = 0x05
    SET_LEG_VECTORS = 0x06
    SET_POSE_ANGLES = 0x07
    REQUEST_TELEMETRY = 0x08
    SYSTEM_CTRL = 0x09
    SET_LED = 0x0A


class SystemSubCmd(IntEnum):
    HOME = 0x00
    RELAX = 0x01
    WAKE = 0x02
    RESET_ODOM = 0x03


class Frame:
    @overload
    def __init__(self, command: int, payload: bytes = b""): ...

    @overload
    def __init__(self, raw: bytes): ...

    def __init__(self, *args: Any, **kwargs: Any):
        do_raw = do_manual = False
        raw: bytes | None = None
        command_id: int | None = None
        payload: bytes | None = None

        # raw route
        if len(args) == 1 and isinstance(args[0], bytes):
            raw = args[0]
            do_raw = True
        elif len(kwargs) == 1 and isinstance(kwargs.get("raw"), bytes):
            raw = kwargs.get("raw", None)
            do_raw = True

        # manual configuration route
        elif len(args) == 1 and isinstance(args[0], int):
            command_id = int(args[0])
            payload = b""
            do_manual = True
        elif len(args) == 2 and isinstance(args[0], int) and isinstance(args[1], bytes):
            command_id = int(args[0])
            payload = args[1]
            do_manual = True
        elif len(kwargs) == 2 and isinstance(kwargs.get("command_id"), int) and isinstance(kwargs.get("payload"), bytes):
            command_id = int(kwargs["command_id"])
            payload = kwargs["payload"]
            do_manual = True
        else:
            raise RuntimeError("Invalid arguments")

        if do_raw and raw is not None:
            header = raw[0:2]
            if header != HEADER:
                raise ValueError("Header mismatch")
            self.length = raw[2]
            if len(raw) != self.length + 4:
                raise ValueError("Payload length mismatch")
            self.command_id = raw[3]
            payload_len = self.length - 1
            self.payload = raw[4:4 + payload_len]
            self._crc = raw[4 + payload_len]
            if self._crc != self._crc8(raw[2:4 + payload_len]):
                raise ValueError("CRC mismatch")
        elif do_manual and command_id is not None and payload is not None:
            if command_id not in (c.value for c in Command):
                raise ValueError("Command mismatch")

            self.command_id = command_id
            self.payload = payload
            self.length = len(payload) + 1  # commandID + payload

            self._body = bytes([self.length, self.command_id]) + self.payload
            self._crc = self._crc8(self._body)
        else:
            raise ValueError("Invalid arguments: got None after parsing")

    def __eq__(self, other: Any) -> bool:
        return self._crc == other._crc and self.length == other.length and self.command_id == other.command_id

    @staticmethod
    def _crc8(data: bytes) -> int:
        crc = 0x00
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 0x80:
                    crc = (crc << 1) ^ 0x07
                else:
                    crc <<= 1
                crc &= 0xFF
        return crc

    def encode(self) -> bytes:
        return HEADER + self._body + bytes([self._crc])
