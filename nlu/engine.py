from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any

from .offtopic_filter import OfftopicFilter
from .tools_schema import DEFAULT_MAX_SPEED_MMS, SPIDOR_TOOLS, tool_call_to_raid_command

logger = logging.getLogger(__name__)


class Text2RaidEngine:
    def __init__(
        self,
        weights_path: str,
        clf_path: str,
        onnx_path: str,
        tokenizer_path: str,
        enabled: bool = True,
        max_speed_mms: float = DEFAULT_MAX_SPEED_MMS,
    ) -> None:
        self._weights_path = Path(weights_path)
        self._clf_path = Path(clf_path)
        self._onnx_path = Path(onnx_path)
        self._tokenizer_path = Path(tokenizer_path)
        self._enabled = enabled
        self._max_speed_mms = float(max_speed_mms)

        self._filter: OfftopicFilter | None = None
        self._agent: Any = None
        self._lock = asyncio.Lock()
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> bool:
        if not self._enabled:
            logger.info("NLU engine disabled via config")
            return False
        if self._ready:
            return True

        try:
            if not self._clf_path.exists():
                logger.warning("NLU filter classifier not found: %s", self._clf_path)
                return False

            self._filter = OfftopicFilter(
                clf_path=self._clf_path,
                onnx_path=self._onnx_path,
                tokenizer_path=self._tokenizer_path,
                prefer_onnx=True,
            )

            try:
                os.environ.setdefault("CACTUS_TELEMETRY", "0")
                import cactus

                weights = str(self._weights_path) if self._weights_path.exists() else None
                self._agent = cactus.Cactus(tools=SPIDOR_TOOLS, weights=weights)
            except Exception as e:
                logger.warning("cactus/Needle 3 unavailable (%s); running Layer 1 only", e)
                self._agent = _NullNeedleAgent()

            self._ready = True
            logger.info(
                "Text2RaidEngine ready (filter=%s, Needle3=%s)",
                self._filter.backend,
                "loaded" if not isinstance(self._agent, _NullNeedleAgent) else "fallback",
            )
            return True
        except Exception:
            logger.exception("Failed to initialize Text2RaidEngine")
            self._ready = False
            return False

    def _parse_sync(self, text: str) -> dict[str, Any]:
        if not self._ready or self._filter is None:
            return {
                "status": "error",
                "detail": "NLU engine not initialized",
                "source": "unavailable",
                "tool_calls": [],
                "raid_commands": [],
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()
        calls, src = self._filter.route(text, self._agent)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not calls:
            return {
                "status": "filtered",
                "source": src,
                "tool_calls": [],
                "raid_commands": [],
                "latency_ms": dt_ms,
            }

        raid_commands: list[dict[str, Any]] = []
        for call in calls:
            name = str(call.get("name", ""))
            args = call.get("arguments") or {}
            try:
                raid_commands.append(
                    tool_call_to_raid_command(name, args, max_speed_mms=self._max_speed_mms)
                )
            except ValueError as exc:
                logger.warning("skipping unknown tool call '%s': %s", name, exc)

        return {
            "status": "ok" if raid_commands else "filtered",
            "source": src,
            "tool_calls": calls,
            "raid_commands": raid_commands,
            "latency_ms": dt_ms,
        }

    async def parse(self, text: str) -> dict[str, Any]:
        async with self._lock:
            return await asyncio.to_thread(self._parse_sync, text)


class _NullNeedleAgent:
    def reset(self) -> None:
        pass

    def complete(self, query: str) -> dict[str, Any]:
        return {"function_calls": [], "suppressed_calls": []}
