"""Real-time Multi-Agent telemetry hub broadcasting live node states over WebSocket."""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
from typing import Any

from fastapi import WebSocket


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


DEFAULT_NODES: dict[str, dict[str, Any]] = {
    "radar": {
        "id": "radar",
        "step": "00",
        "name": "L1 市值量化雷达",
        "role": "全市场 15m 异动初筛",
        "status": "idle",
        "task": "待命中 · 等待下次定时扫描",
        "detail": "自动过滤稳定币并计算支撑/压力/量能共振分",
        "model": "Quant Engine",
        "duration_ms": 0,
        "updated_at": "",
    },
    "technical_vision": {
        "id": "technical_vision",
        "step": "01",
        "name": "视觉技术分析师",
        "role": "4H+1H 双周期 K 线看图",
        "status": "idle",
        "task": "待命中 · 准备渲染 K 线视觉图",
        "detail": "识别真假突破、吞没反转、均线与支撑压力位",
        "model": "gemini-2.5-flash-lite",
        "duration_ms": 0,
        "updated_at": "",
    },
    "derivatives_flow": {
        "id": "derivatives_flow",
        "step": "02",
        "name": "合约资金分析师",
        "role": "资金费率 / OI / 多空比",
        "status": "idle",
        "task": "待命中 · 监控永续合约资金流",
        "detail": "评估多空拥挤度、逼空潜力与流通盘结构",
        "model": "gemini-2.5-flash-lite",
        "duration_ms": 0,
        "updated_at": "",
    },
    "news_macro": {
        "id": "news_macro",
        "step": "03",
        "name": "外部新闻分析师",
        "role": "加密快讯 / 宏观日历",
        "status": "idle",
        "task": "待命中 · 追踪市场催化剂",
        "detail": "监测 CoinDesk / CoinTelegraph 与美国宏观事件",
        "model": "gemini-2.5-flash-lite",
        "duration_ms": 0,
        "updated_at": "",
    },
    "risk_challenger": {
        "id": "risk_challenger",
        "step": "04",
        "name": "风险挑刺员",
        "role": "反方魔鬼代言人",
        "status": "idle",
        "task": "待命中 · 准备审查做单隐患",
        "detail": "专门寻找假突破陷阱、BTC 联动风险与情绪过热",
        "model": "gemini-2.5-flash-lite",
        "duration_ms": 0,
        "updated_at": "",
    },
    "chief_trader": {
        "id": "chief_trader",
        "step": "05",
        "name": "大总管 · 首席交易官",
        "role": "行情定性 / 策略路由 / 拍板",
        "status": "idle",
        "task": "待命中 · 等待投委会汇报",
        "detail": "多币横向择优，动态匹配趋势/突破/反转策略",
        "model": "gemini-2.5-flash",
        "duration_ms": 0,
        "updated_at": "",
    },
    "risk_executor": {
        "id": "risk_executor",
        "step": "06",
        "name": "铁血风控与执行官",
        "role": "硬代码风控 / 币安下单",
        "status": "idle",
        "task": "20s 实时盯盘守护中",
        "detail": "以损定仓、硬止损挂单、TP1 自动移保本损",
        "model": "Deterministic Guard",
        "duration_ms": 0,
        "updated_at": "",
    },
}


class LiveTelemetryHub:
    """In-memory live agent activity tracker with WebSocket fanout."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {k: dict(v) for k, v in DEFAULT_NODES.items()}
        self.telemetry: deque[dict[str, Any]] = deque(maxlen=40)
        self.phase: str = "MONITORING"  # MONITORING | SCANNING | COMMITTEE | EXECUTING
        self.active_symbols: list[str] = []
        self.last_heartbeat: str = _now_iso()
        self.next_radar_at: str | None = None
        self.next_committee_at: str | None = None
        self._sockets: set[WebSocket] = set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "active_symbols": self.active_symbols,
            "last_heartbeat": self.last_heartbeat,
            "next_radar_at": self.next_radar_at,
            "next_committee_at": self.next_committee_at,
            "server_time": _now_iso(),
            "nodes": self.nodes,
            "telemetry": list(self.telemetry),
        }

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._sockets.add(ws)
        try:
            await ws.send_json({"type": "snapshot", "payload": self.snapshot()})
        except Exception:
            self._sockets.discard(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._sockets.discard(ws)

    async def broadcast(self) -> None:
        if not self._sockets:
            return
        payload = {"type": "snapshot", "payload": self.snapshot()}
        dead: list[WebSocket] = []
        for ws in list(self._sockets):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._sockets.discard(ws)

    def _schedule_broadcast(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.broadcast())
        except RuntimeError:
            pass

    def set_phase(self, phase: str, active_symbols: list[str] | None = None) -> None:
        self.phase = phase
        if active_symbols is not None:
            self.active_symbols = active_symbols
        self._schedule_broadcast()

    def set_schedule_times(self, next_radar_at: str | None, next_committee_at: str | None) -> None:
        self.next_radar_at = next_radar_at
        self.next_committee_at = next_committee_at
        self.last_heartbeat = _now_iso()
        self._schedule_broadcast()

    def set_node(
        self,
        node_id: str,
        status: str,
        task: str,
        detail: str | None = None,
        model: str | None = None,
        duration_ms: int | None = None,
        log_level: str | None = None,
    ) -> None:
        node = self.nodes.get(node_id)
        if not node:
            return
        node["status"] = status
        node["task"] = task
        if detail is not None:
            node["detail"] = detail
        if model is not None:
            node["model"] = model
        if duration_ms is not None:
            node["duration_ms"] = duration_ms
        node["updated_at"] = _now_iso()
        self.last_heartbeat = node["updated_at"]

        if log_level:
            self.telemetry.appendleft(
                {
                    "timestamp": node["updated_at"],
                    "node": node["name"],
                    "node_id": node_id,
                    "level": log_level,
                    "message": task if not detail else f"{task} — {detail}",
                }
            )
        self._schedule_broadcast()

    def emit(self, node_id: str, message: str, level: str = "INFO") -> None:
        node_name = self.nodes.get(node_id, {}).get("name", "系统内核")
        now = _now_iso()
        self.last_heartbeat = now
        self.telemetry.appendleft(
            {
                "timestamp": now,
                "node": node_name,
                "node_id": node_id,
                "level": level,
                "message": message,
            }
        )
        self._schedule_broadcast()


live_hub = LiveTelemetryHub()
