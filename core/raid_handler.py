from __future__ import annotations

import asyncio
import logging
import math
import struct
import uuid
from base64 import b64encode
from typing import TYPE_CHECKING, Any

import cv2

import config
from uart.protocol import Command, Frame, SystemSubCmd
from uart.serial_link import SerialLink

if TYPE_CHECKING:
    from camera.capture import CameraCapture
    from core.telemetry import TelemetryCollector
    from network.ws_client import WebSocketClient
    from nlu.engine import Text2RaidEngine

logger = logging.getLogger(__name__)

MOVE_ACTIONS: frozenset[str] = frozenset({
    "move",
    "forward",
    "backward",
    "left",
    "right",
    "turn_left",
    "turn_right",
    "strafe_left",
    "strafe_right",
})


def _clamp_i16(val: float | int) -> int:
    return max(-32768, min(32767, int(round(float(val)))))


def _clamp_u16(val: float | int) -> int:
    return max(0, min(65535, int(round(float(val)))))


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

        self.current_speed_mms: float = round(
            max(1.0, min(config.MAX_LINEAR_SPEED_MMS, config.DEFAULT_SPEED_MMS)),
            1,
        )
        self.current_gait: str = "trot"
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
        return config.GAIT_MAP.get(str(gait).lower(), 1)

    async def sync_default_gait(self) -> None:
        gait_id, cycle_ms, lift_mm, com_shift_mm = config.GAIT_PRESETS.get("trot", (1, 1000, 32, 0))
        self.current_gait = "trot"
        await self.send_uart(Command.SET_GAIT_PARAMS, {
            "gait_id": gait_id,
            "cycle_ms": cycle_ms,
            "lift_mm": lift_mm,
            "com_shift_mm": com_shift_mm,
        })

    @staticmethod
    def _direction_to_twist(direction_id: int, eff_speed_mms: float) -> tuple[float, float, float]:
        lin = max(1.0, min(config.MAX_LINEAR_SPEED_MMS, float(eff_speed_mms)))
        ratio = lin / max(config.MAX_LINEAR_SPEED_MMS, 1.0)
        ang = config.MAX_ANGULAR_SPEED_MRADS * ratio

        if direction_id == 1:       # forward
            return 0.0, lin, 0.0
        if direction_id == -1:      # backward
            return 0.0, -lin, 0.0
        if direction_id == 2:       # turn_left (+omega CCW)
            return 0.0, 0.0, ang
        if direction_id == 3:       # turn_right (-omega CW)
            return 0.0, 0.0, -ang
        if direction_id == 4:       # strafe_left (-Vx)
            return -lin, 0.0, 0.0
        if direction_id == 5:       # strafe_right (+Vx)
            return lin, 0.0, 0.0
        return 0.0, lin, 0.0

    async def send_uart(self, command: Command, params: dict[str, Any] | None = None) -> None:
        payload = self._encode_params(command, params or {})
        frame = Frame(command, payload)
        await self._serial.send(frame)

    async def stop_motion(self, cancel_chain: bool = False, immediate: bool = False) -> None:
        if cancel_chain:
            self._cancel_chain_task()
        self._cancel_move_task()
        await self.send_uart(Command.STOP, {"immediate": 1 if immediate else 0})

    def set_speed(self, speed_mms: float) -> float:
        self.current_speed_mms = round(
            max(1.0, min(config.MAX_LINEAR_SPEED_MMS, float(speed_mms))),
            1,
        )
        logger.info("current speed updated to %.1f mm/s", self.current_speed_mms)
        return self.current_speed_mms

    async def set_twist_timed(
        self,
        vx_mms: float,
        vz_mms: float,
        omega_mrad_s: float = 0.0,
        duration_s: float | None = None,
        wait: bool = False,
        label: str = "twist",
    ) -> dict[str, Any]:
        self._cancel_move_task()

        await self.send_uart(Command.SET_TWIST, {
            "vx_mms": vx_mms,
            "vz_mms": vz_mms,
            "omega_mrad_s": omega_mrad_s,
        })
        logger.info(
            "sent UART SET_TWIST (%s): vx=%.1f mm/s, vz=%.1f mm/s, omega=%.1f mrad/s, dur=%s",
            label,
            vx_mms,
            vz_mms,
            omega_mrad_s,
            f"{duration_s:.2f}s" if duration_s is not None and duration_s > 0 else "continuous",
        )

        if duration_s is not None and float(duration_s) > 0:
            wait_sec = float(duration_s)

            async def _timed_stop() -> None:
                try:
                    await asyncio.sleep(wait_sec)
                    await self.send_uart(Command.STOP, {"immediate": 0})
                    logger.info("timed twist (%s) completed after %.2fs", label, wait_sec)
                except asyncio.CancelledError:
                    pass

            task = asyncio.create_task(_timed_stop())
            self._move_task = task
            if wait:
                try:
                    await task
                except asyncio.CancelledError:
                    await self.send_uart(Command.STOP, {"immediate": 0})
                    raise
            return {
                "status": "ok",
                "action": "twist",
                "vx_mms": round(vx_mms, 1),
                "vz_mms": round(vz_mms, 1),
                "omega_mrad_s": round(omega_mrad_s, 1),
                "duration_s": round(wait_sec, 2),
                "timed": True,
            }

        return {
            "status": "ok",
            "action": "twist",
            "vx_mms": round(vx_mms, 1),
            "vz_mms": round(vz_mms, 1),
            "omega_mrad_s": round(omega_mrad_s, 1),
            "timed": False,
        }

    async def move_timed(
        self,
        direction: int | str,
        distance_m: float | None = None,
        duration_s: float | None = None,
        speed_mms: float | None = None,
        wait: bool = False,
    ) -> dict[str, Any]:
        eff_speed_mms = (
            self.current_speed_mms
            if speed_mms is None
            else round(max(1.0, min(config.MAX_LINEAR_SPEED_MMS, float(speed_mms))), 1)
        )
        direction_id = self._resolve_direction(direction)
        vx_mms, vz_mms, omega_mrad_s = self._direction_to_twist(direction_id, eff_speed_mms)

        calc_duration: float | None = None
        if duration_s is not None and float(duration_s) > 0:
            calc_duration = float(duration_s)
        elif distance_m is not None and float(distance_m) > 0:
            lin_mps = math.hypot(vx_mms, vz_mms) / 1000.0
            actual_mps = lin_mps if lin_mps > 1e-4 else (eff_speed_mms / 1000.0)
            calc_duration = float(distance_m) / max(actual_mps, 1e-3)

        res = await self.set_twist_timed(
            vx_mms=vx_mms,
            vz_mms=vz_mms,
            omega_mrad_s=omega_mrad_s,
            duration_s=calc_duration,
            wait=wait,
            label=str(direction),
        )
        res["action"] = "move"
        res["direction"] = direction
        res["speed_mms"] = eff_speed_mms
        if distance_m is not None:
            res["distance_m"] = distance_m
        return res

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
            raw_spd = cmd.get("speed_mms", self.current_speed_mms)
            spd = self.set_speed(float(raw_spd))
            return {"status": "ok", "action": "set_speed", "speed_mms": spd}

        if action in ("twist", "set_twist"):
            return await self.set_twist_timed(
                vx_mms=float(cmd.get("vx_mms", cmd.get("vx", 0.0))),
                vz_mms=float(cmd.get("vz_mms", cmd.get("vz", 0.0))),
                omega_mrad_s=float(cmd.get("omega_mrad_s", cmd.get("omega", 0.0))),
                duration_s=cmd.get("duration_s"),
                wait=wait_motion,
                label="twist",
            )

        if action in MOVE_ACTIONS:
            direction = cmd.get("direction")
            if direction is None:
                direction = "forward" if action == "move" else action
            return await self.move_timed(
                direction=direction,
                distance_m=cmd.get("distance_m"),
                duration_s=cmd.get("duration_s"),
                speed_mms=cmd.get("speed_mms"),
                wait=wait_motion
            )

        if action == "goto_delta":
            self._cancel_move_task()
            dx_mm = float(cmd.get("dx_mm", cmd.get("dx", 0.0)))
            dz_mm = float(cmd.get("dz_mm", cmd.get("dz", 0.0)))
            dpsi_mrad = float(cmd.get("dpsi_mrad", cmd.get("dpsi", 0.0)))
            max_v_mms = float(cmd.get("max_v_mms", self.current_speed_mms))
            await self.send_uart(Command.GOTO_DELTA, {
                "dx_mm": dx_mm,
                "dz_mm": dz_mm,
                "dpsi_mrad": dpsi_mrad,
                "max_v_mms": max_v_mms,
            })
            if wait_motion:
                est_sec = max(math.hypot(dx_mm, dz_mm) / max(max_v_mms, 15.0), abs(dpsi_mrad) / 600.0) + 0.5
                await asyncio.sleep(est_sec)
            return {
                "status": "ok",
                "action": "goto_delta",
                "dx_mm": dx_mm,
                "dz_mm": dz_mm,
                "dpsi_mrad": dpsi_mrad,
                "timed": wait_motion,
            }

        if action in ("body_pose", "set_body_pose"):
            await self.send_uart(Command.SET_BODY_POSE, cmd)
            return {"status": "ok", "action": "set_body_pose"}

        if action in ("leg_vectors", "set_leg_vectors"):
            self._cancel_move_task()
            await self.send_uart(Command.SET_LEG_VECTORS, cmd)
            return {"status": "ok", "action": "set_leg_vectors"}

        if action in ("stop", "estop"):
            await self.stop_motion(
                cancel_chain=cancel_chain_on_stop,
                immediate=(action == "estop" or bool(cmd.get("immediate", False))),
            )
            return {"status": "ok", "action": "stop"}

        if action in ("home", "relax"):
            if cancel_chain_on_stop:
                self._cancel_chain_task()
            self._cancel_move_task()
            sub = SystemSubCmd.HOME if action == "home" else SystemSubCmd.RELAX
            await self.send_uart(Command.SYSTEM_CTRL, {"subcmd": int(sub)})
            return {"status": "ok", "action": action}

        if action == "wake":
            await self.send_uart(Command.SYSTEM_CTRL, {"subcmd": int(SystemSubCmd.WAKE)})
            return {"status": "ok", "action": "wake"}

        if action == "reset_odom":
            await self.send_uart(Command.SYSTEM_CTRL, {"subcmd": int(SystemSubCmd.RESET_ODOM)})
            return {"status": "ok", "action": "reset_odom"}

        if action in ("set_gait", "gait", "set_gait_params"):
            gait_raw = cmd.get("gait", cmd.get("gait_id", "trot"))
            gait_id = self._resolve_gait(gait_raw)
            id_to_name = {0: "push", 1: "trot", 2: "creep"}
            gait_name = id_to_name.get(gait_id, "trot")
            self.current_gait = gait_name

            preset = config.GAIT_PRESETS.get(gait_name, (gait_id, 1000, 32, 0))
            await self.send_uart(Command.SET_GAIT_PARAMS, {
                "gait_id": gait_id,
                "cycle_ms": cmd.get("cycle_ms", preset[1]),
                "lift_mm": cmd.get("lift_mm", preset[2]),
                "com_shift_mm": cmd.get("com_shift_mm", preset[3]),
            })
            return {"status": "ok", "action": "set_gait", "gait_id": gait_id, "gait": gait_name}

        if action in ("set_pose", "pose", "set_pose_angles"):
            self._cancel_move_task()
            angles = cmd.get("angles") or []
            await self.send_uart(Command.SET_POSE_ANGLES, {"angles": angles})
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
                "speed_mms": self.current_speed_mms,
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
        if command == Command.SET_TWIST:
            vx = _clamp_i16(params.get("vx_mms", 0))
            vz = _clamp_i16(params.get("vz_mms", 0))
            omega = _clamp_i16(params.get("omega_mrad_s", 0))
            return struct.pack("<3h", vx, vz, omega)

        if command == Command.STOP:
            mode = 1 if params.get("immediate") else 0
            return struct.pack("<B", mode)

        if command == Command.SET_GAIT_PARAMS:
            gait_id = int(params.get("gait_id", 1)) & 0xFF
            cycle_ms = _clamp_u16(params.get("cycle_ms", 1200))
            lift_mm = max(5, min(35, int(round(float(params.get("lift_mm", 26))))))
            com_shift_mm = max(0, min(20, int(round(float(params.get("com_shift_mm", 12))))))
            return struct.pack("<BHBB", gait_id, cycle_ms, lift_mm, com_shift_mm)

        if command == Command.SET_BODY_POSE:
            dx = _clamp_i16(float(params.get("dx", 0.0)) * 10.0)
            dy = _clamp_i16(float(params.get("dy", 0.0)) * 10.0)
            dz = _clamp_i16(float(params.get("dz", 0.0)) * 10.0)
            roll = _clamp_i16(float(params.get("roll_mrad", float(params.get("roll", 0.0)) * 1000.0)))
            pitch = _clamp_i16(float(params.get("pitch_mrad", float(params.get("pitch", 0.0)) * 1000.0)))
            yaw = _clamp_i16(float(params.get("yaw_mrad", float(params.get("yaw", 0.0)) * 1000.0)))
            return struct.pack("<6h", dx, dy, dz, roll, pitch, yaw)

        if command == Command.GOTO_DELTA:
            dx = _clamp_i16(params.get("dx_mm", 0))
            dz = _clamp_i16(params.get("dz_mm", 0))
            dpsi = _clamp_i16(params.get("dpsi_mrad", 0))
            max_v = _clamp_u16(params.get("max_v_mms", 80))
            return struct.pack("<3hH", dx, dz, dpsi, max_v)

        if command == Command.SET_LEG_VECTORS:
            leg_mask = int(params.get("leg_mask", 0x0F)) & 0x0F
            mode = int(params.get("mode", 0)) & 0xFF
            scale = 10.0 if mode == 0 else 1.0
            vecs = params.get("vectors") or []
            flat: list[int] = []
            for i in range(4):
                v = vecs[i] if i < len(vecs) and isinstance(vecs[i], (list, tuple)) else (0.0, 0.0, 0.0)
                flat.append(_clamp_i16(float(v[0]) * scale if len(v) > 0 else 0.0))
                flat.append(_clamp_i16(float(v[1]) * scale if len(v) > 1 else 0.0))
                flat.append(_clamp_i16(float(v[2]) * scale if len(v) > 2 else 0.0))
            return struct.pack("<BB12h", leg_mask, mode, *flat)

        if command == Command.SET_POSE_ANGLES:
            angles = params.get("angles") or []
            vals = [
                _clamp_i16(float(angles[i]) * 100.0 if i < len(angles) else 0.0)
                for i in range(12)
            ]
            return struct.pack("<12h", *vals)

        if command == Command.SYSTEM_CTRL:
            subcmd = int(params.get("subcmd", 0)) & 0xFF
            arg = int(params.get("arg", 0)) & 0xFF
            return struct.pack("<BB", subcmd, arg)

        if command == Command.SET_LED:
            state = int(params.get("state", 0)) & 0xFF
            return struct.pack("<B", state)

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
