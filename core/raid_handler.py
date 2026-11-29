from __future__ import annotations

import asyncio
import logging
import struct
import uuid
from base64 import b64encode
from typing import TYPE_CHECKING, Any

import cv2

import config
from uart.protocol import Command, Frame
from uart.serial_link import SerialLink

if TYPE_CHECKING:
    from camera.capture import CameraCapture
    from core.telemetry import TelemetryCollector
    from network.ws_client import WebSocketClient
    from nlu.engine import Text2RaidEngine

logger = logging.getLogger(__name__)

COMMAND_MAP: dict[str, Command] = {
    "move": Command.MOVE,
    "stop": Command.STOP,
    "estop": Command.STOP,
    "set_gait": Command.SET_GAIT,
    "gait": Command.SET_GAIT,
    "set_pose": Command.SET_POSE,
    "pose": Command.SET_POSE,
    "telemetry": Command.REQUEST_TELEMETRY,
    "set_led": Command.SET_LED,
    "led": Command.SET_LED,
    "home": Command.HOME,
    "relax": Command.RELAX,
    "wake": Command.WAKE
}

MOVE_ACTIONS: frozenset[str] = frozenset({
    "move",
    "forward",
    "backward",
    "left",
    "right",
    "turn_left",
    "turn_right",
    "strafe_left",
    "strafe_right"
})


class RaidHandler:
    def __init__(
        self,
        serial_link: SerialLink,
        camera_link: "CameraCapture | None" = None,
        ws_client: "WebSocketClient | None" = None,
        nlu_engine: "Text2RaidEngine | None" = None,
        telemetry_collector: "TelemetryCollector | None" = None,
    ) -> None:
        self._serial = serial_link
        self._camera = camera_link
        self._ws = ws_client
        self._nlu = nlu_engine
        self._telemetry = telemetry_collector

        self.current_speed: int = 255
        self.current_gait: str = "walk"
        self._move_task: asyncio.Task[None] | None = None
        self._chain_task: asyncio.Task[list[dict[str, Any]]] | None = None
        self._text_task: asyncio.Task[None] | None = None
        self._pending_nav: dict[str, asyncio.Future[dict[str, Any]]] = {}

    def _cancel_move_task(self) -> None:
        if self._move_task and not self._move_task.done():
            self._move_task.cancel()
        self._move_task = None

    def _cancel_chain_task(self) -> None:
        if self._chain_task and not self._chain_task.done():
            self._chain_task.cancel()
        self._chain_task = None
        for fut in self._pending_nav.values():
            if not fut.done():
                fut.cancel()
        self._pending_nav.clear()

    @staticmethod
    def _resolve_direction(direction: int | str) -> int:
        if isinstance(direction, int):
            return direction
        return config.DIRECTION_ID_MAP.get(str(direction).lower(), 1)

    @staticmethod
    def _resolve_gait(gait: int | str) -> int:
        if isinstance(gait, int):
            return gait
        return config.GAIT_MAP.get(str(gait).lower(), 0)

    async def send_uart(self, command: Command, params: dict[str, Any] | None = None) -> None:
        payload = self._encode_params(command, params or {})
        frame = Frame(command, payload)
        await self._serial.send(frame)

    async def stop_motion(self, cancel_chain: bool = False) -> None:
        if cancel_chain:
            self._cancel_chain_task()
        self._cancel_move_task()
        await self.send_uart(Command.STOP)

    def set_speed(self, speed: int) -> int:
        self.current_speed = max(1, min(255, int(speed)))
        logger.info("current speed updated to %d", self.current_speed)
        return self.current_speed

    async def move_timed(
        self,
        direction: int | str,
        distance_m: float | None = None,
        duration_s: float | None = None,
        speed: int | None = None,
        wait: bool = False,
    ) -> dict[str, Any]:
        self._cancel_move_task()

        eff_speed = self.current_speed if speed is None else max(1, min(255, int(speed)))
        direction_id = self._resolve_direction(direction)

        calc_duration: float | None = None
        if duration_s is not None and float(duration_s) > 0:
            calc_duration = float(duration_s)
        elif distance_m is not None and float(distance_m) > 0:
            speed_ratio = max(1, min(255, eff_speed)) / 255.0
            actual_mps = config.DEFAULT_SPEED_MPS * speed_ratio
            calc_duration = float(distance_m) / actual_mps

        await self.send_uart(Command.MOVE, {"direction": direction_id, "speed": eff_speed})
        logger.info(
            "sent UART MOVE: dir=%s (id=%d), speed=%d, duration=%s",
            direction,
            direction_id,
            eff_speed,
            f"{calc_duration:.2f}s" if calc_duration is not None else "continuous"
        )

        if calc_duration is not None and calc_duration > 0:
            async def _timed_stop(wait_sec: float) -> None:
                try:
                    await asyncio.sleep(wait_sec)
                    await self.send_uart(Command.STOP)
                    logger.info("timed movement (%s) completed after %.2fs", direction, wait_sec)
                except asyncio.CancelledError:
                    pass

            task = asyncio.create_task(_timed_stop(calc_duration))
            self._move_task = task
            if wait:
                try:
                    await task
                except asyncio.CancelledError:
                    await self.send_uart(Command.STOP)
                    raise
            return {
                "status": "ok",
                "action": "move",
                "direction": direction,
                "speed": eff_speed,
                "duration_s": round(calc_duration, 2),
                "distance_m": distance_m,
                "timed": True
            }

        return {
            "status": "ok",
            "action": "move",
            "direction": direction,
            "speed": eff_speed,
            "timed": False
        }

    async def capture_and_dispatch_photo(self) -> dict[str, Any]:
        if self._camera is None:
            return {"status": "error", "action": "photo", "detail": "camera not attached"}
        frame = await self._camera.get_frame()
        if frame is None:
            logger.warning("camera frame capture failed")
            if self._ws is not None:
                await self._ws.send_message("photo_response", {
                    "status": "error",
                    "detail": "failed to capture frame from camera"
                })
            return {"status": "error", "action": "photo", "detail": "failed to capture frame from camera"}

        success, encoded_img = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not success:
            logger.warning("JPEG encoding failed")
            return {"status": "error", "action": "photo", "detail": "JPEG encoding failed"}

        photo_b64 = b64encode(encoded_img.tobytes()).decode("utf-8")
        if self._ws is not None:
            await self._ws.send_message("photo_response", {
                "status": "ok",
                "image": photo_b64
            })
        logger.info("captured and dispatched photo response")
        return {"status": "ok", "action": "photo", "image": photo_b64}

    async def request_server_navigation(
        self,
        x: float,
        y: float,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if self._ws is None or not self._ws.connected:
            logger.warning("cannot run CV navigation goto(%.2f, %.2f): server WS offline", x, y)
            return {"status": "error", "action": "goto", "detail": "server WS offline"}

        req_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_nav[req_id] = fut

        try:
            await self._ws.send_message("nav_request", {
                "req_id": req_id,
                "x": float(x),
                "y": float(y)
            })
            resp = await asyncio.wait_for(fut, timeout=timeout or config.NAV_RPC_TIMEOUT)
            return resp
        except asyncio.TimeoutError:
            logger.warning("navigation RPC timed out for goto(%.2f, %.2f)", x, y)
            return {"status": "error", "action": "goto", "detail": "navigation timeout"}
        finally:
            self._pending_nav.pop(req_id, None)

    async def handle_nav_response(self, message: dict[str, Any]) -> None:
        req_id = str(message.get("req_id", ""))
        fut = self._pending_nav.get(req_id)
        if fut and not fut.done():
            fut.set_result(message)

    async def execute_single_raid_command(
        self,
        cmd: dict[str, Any],
        wait_motion: bool = False,
        cancel_chain_on_stop: bool = False,
    ) -> dict[str, Any]:
        action = str(cmd.get("action", "")).lower()

        if action == "set_speed":
            spd = self.set_speed(int(cmd.get("speed", self.current_speed)))
            return {"status": "ok", "action": "set_speed", "speed": spd}

        if action in MOVE_ACTIONS:
            direction = cmd.get("direction")
            if direction is None:
                direction = "forward" if action == "move" else action
            return await self.move_timed(
                direction=direction,
                distance_m=cmd.get("distance_m"),
                duration_s=cmd.get("duration_s"),
                speed=cmd.get("speed"),
                wait=wait_motion
            )

        if action in ("stop", "estop"):
            await self.stop_motion(cancel_chain=cancel_chain_on_stop)
            return {"status": "ok", "action": "stop"}

        if action in ("home", "relax"):
            if cancel_chain_on_stop:
                self._cancel_chain_task()
            self._cancel_move_task()
            await self.send_uart(COMMAND_MAP[action])
            return {"status": "ok", "action": action}

        if action == "wake":
            await self.send_uart(Command.WAKE)
            return {"status": "ok", "action": "wake"}

        if action in ("set_gait", "gait"):
            gait_raw = cmd.get("gait_id", cmd.get("gait", "walk"))
            gait_id = self._resolve_gait(gait_raw)
            if isinstance(gait_raw, str):
                self.current_gait = gait_raw.lower()
            await self.send_uart(Command.SET_GAIT, {"gait_id": gait_id})
            return {"status": "ok", "action": "set_gait", "gait_id": gait_id}

        if action in ("set_pose", "pose"):
            self._cancel_move_task()
            angles = cmd.get("angles") or []
            await self.send_uart(Command.SET_POSE, {"angles": angles})
            return {"status": "ok", "action": "set_pose"}

        if action in ("set_led", "led"):
            state = 1 if cmd.get("state") else 0
            await self.send_uart(Command.SET_LED, {"state": state})
            return {"status": "ok", "action": "set_led", "state": state}

        if action in ("photo", "capture_photo"):
            return await self.capture_and_dispatch_photo()

        if action == "telemetry":
            if self._telemetry is not None:
                telem_data = await self._telemetry.get_fresh_telemetry(timeout=0.5)
            else:
                await self.send_uart(Command.REQUEST_TELEMETRY)
                telem_data = None
            return {"status": "ok", "action": "telemetry", "telemetry": telem_data}

        if action == "status":
            return {
                "status": "ok",
                "action": "status",
                "speed": self.current_speed,
                "gait": self.current_gait
            }

        if action in ("goto", "navigate_to"):
            if "x" not in cmd or "y" not in cmd:
                return {"status": "error", "action": "goto", "detail": "x and y required"}
            return await self.request_server_navigation(float(cmd["x"]), float(cmd["y"]))

        logger.warning("unknown command action: %s", action)
        return {"status": "error", "action": action, "detail": f"unknown action: {action}"}

    async def execute_chain(self, raid_commands: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self._cancel_chain_task()
        self._cancel_move_task()

        async def _run() -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            total = len(raid_commands)
            for idx, cmd in enumerate(raid_commands):
                res = await self.execute_single_raid_command(
                    cmd,
                    wait_motion=True,
                    cancel_chain_on_stop=False,
                )
                results.append(res)
                if res.get("status") != "ok":
                    break
                if idx + 1 < total and res.get("timed"):
                    await asyncio.sleep(0.15)
            return results

        task = asyncio.create_task(_run())
        self._chain_task = task
        try:
            return await task
        except asyncio.CancelledError:
            await self.stop_motion(cancel_chain=False)
            return [{"status": "cancelled", "detail": "chain cancelled"}]
        finally:
            if self._chain_task is task:
                self._chain_task = None

    async def handle_server_command(self, message: dict[str, Any]) -> None:
        action = str(message.get("action", "")).lower()
        params = message.get("params") or message.get("payload") or {}
        cmd = {"action": action, **params}
        await self.execute_single_raid_command(
            cmd,
            wait_motion=False,
            cancel_chain_on_stop=action in ("stop", "estop", "home", "relax"),
        )

    async def handle_text_command(self, message: dict[str, Any]) -> None:
        if self._text_task and not self._text_task.done():
            self._text_task.cancel()
        self._text_task = asyncio.create_task(self._process_text_command(message))

    async def _process_text_command(self, message: dict[str, Any]) -> None:
        req_id = str(message.get("req_id", ""))
        text = str(message.get("text", "")).strip()
        execute = bool(message.get("execute", True))

        if self._nlu is None or not self._nlu.is_ready:
            resp = {
                "req_id": req_id,
                "status": "error",
                "detail": "NLU engine not ready on unit",
                "tool_calls": [],
                "raid_commands": [],
                "execution": []
            }
            if self._ws is not None:
                await self._ws.send_message("text_response", resp)
            return

        parsed = await self._nlu.parse(text)
        if parsed.get("status") != "ok" or not execute:
            resp = {
                "req_id": req_id,
                **parsed,
                "execution": []
            }
            if self._ws is not None:
                await self._ws.send_message("text_response", resp)
            return

        if self._ws is not None:
            await self._ws.send_message("text_ack", {
                "req_id": req_id,
                **parsed,
            })

        execution = await self.execute_chain(parsed["raid_commands"])
        resp = {
            "req_id": req_id,
            **parsed,
            "execution": execution
        }
        if self._ws is not None:
            await self._ws.send_message("text_response", resp)

    @staticmethod
    def _encode_params(command: Command, params: dict[str, Any]) -> bytes:
        if command == Command.MOVE:
            direction = int(params.get("direction", 1))
            speed = int(params.get("speed", 200))
            return bytes([direction & 0xFF, speed & 0xFF])
        if command == Command.SET_GAIT:
            gait_id = int(params.get("gait_id", 0)) & 0xFF
            return bytes([gait_id])
        if command == Command.SET_POSE:
            if "angles" in params and isinstance(params["angles"], list):
                angles = params["angles"]
                packed = bytearray()
                for i in range(12):
                    deg = float(angles[i]) if i < len(angles) else 0.0
                    val = max(-32768, min(32767, int(round(deg * 100))))
                    packed.extend(struct.pack(">h", val))
                return bytes(packed)
            return bytes(24)
        if command == Command.SET_LED:
            state = int(params.get("state", 0)) & 0xFF
            return bytes([state])
        return b""

    @staticmethod
    def photo_request_handler_factory(camera_link: "CameraCapture", ws_client: "WebSocketClient"):
        async def photo_request_handler(message: dict[str, Any]) -> None:
            frame = await camera_link.get_frame()
            if frame is None:
                logger.warning("camera frame capture failed")
                await ws_client.send_message("photo_response", {
                    "status": "error",
                    "detail": "failed to capture frame from camera"
                })
                return

            success, encoded_img = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not success:
                logger.warning("JPEG encoding failed")
                return
            photo_b64 = b64encode(encoded_img.tobytes()).decode("utf-8")
            await ws_client.send_message("photo_response", {
                "status": "ok",
                "image": photo_b64
            })
            logger.info("captured and dispatched photo response")
        return photo_request_handler
