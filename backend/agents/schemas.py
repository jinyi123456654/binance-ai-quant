"""Strict Pydantic output schemas for every LLM agent role (with numeric clamping & fail-closed defaults)."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def _coerce_float(v: Any, default: float = 0.0) -> float:
    if v is None or v == "":
        return default
    try:
        val = float(v)
        return val if val == val else default  # guard NaN
    except (TypeError, ValueError):
        return default


def _coerce_int(v: Any, default: int = 0, lo: int = 0, hi: int = 100) -> int:
    val = int(round(_coerce_float(v, float(default))))
    return max(lo, min(hi, val))


class TechnicalReportSchema(BaseModel):
    symbol: str = ""
    bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    detected_regime: str = "RANGING"
    setup_type: str = "CHOP_AVOID"
    chart_pattern: str = ""
    structure_4h: str = ""
    structure_1h: str = ""
    key_support: float = 0.0
    key_resistance: float = 0.0
    ideal_entry_zone: str = ""
    invalidation_price: float = 0.0
    tech_score: int = 50
    summary: str = ""

    @classmethod
    def read_report(cls, text: str, symbol: str | None, finish: str | None) -> dict[str, Any]:
        """Validate the actual report before schema defaults can mask missing data."""
        reason = (finish or "").lower()
        if reason in {"length", "max_tokens"}:
            raise ValueError("输出被截断")
        if reason and reason != "stop":
            raise ValueError("模型未正常完成")
        body = (text or "").strip().lstrip("\ufeff").strip()
        if not body:
            raise ValueError("模型返回空白")
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.I | re.S)
        if fenced:
            body = fenced.group(1)

        def unique_fields(pairs):
            data = dict(pairs)
            if len(data) != len(pairs):
                raise ValueError("JSON 字段重复")
            return data

        try:
            data = json.loads(body, object_pairs_hook=unique_fields)
        except (json.JSONDecodeError, RecursionError):
            raise ValueError("JSON 格式错误") from None
        if not isinstance(data, dict) or data.get("parse_error") or data.get("degraded"):
            raise ValueError("未返回有效的技术报告对象")
        missing = [key for key in cls.model_fields if key not in data]
        if missing:
            raise ValueError("缺少字段 " + ", ".join(missing[:3]))
        numeric = {"tech_score", "key_support", "key_resistance", "invalidation_price"}
        for key in cls.model_fields:
            value = data[key]
            if key in numeric:
                try:
                    number = float(value)
                except (ValueError, TypeError, OverflowError):
                    raise ValueError(f"{key} 数值错误") from None
                if isinstance(value, bool) or not math.isfinite(number) or number < 0:
                    raise ValueError(f"{key} 数值越界")
                if key == "tech_score" and (not number.is_integer() or number > 100):
                    raise ValueError("tech_score 必须是 0 至 100 的整数")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} 不能为空")
        data["symbol"] = data["symbol"].strip().upper()
        if symbol and data["symbol"] != symbol.strip().upper():
            raise ValueError("报告币种与请求不一致")
        if data["bias"].strip().upper() not in {"BULLISH", "BEARISH", "NEUTRAL"}:
            raise ValueError("bias 方向格式错误")
        return cls.model_validate(data).model_dump()

    @field_validator("bias", mode="before")
    @classmethod
    def _norm_bias(cls, v: Any) -> str:
        s = str(v or "NEUTRAL").upper().strip()
        return s if s in ("BULLISH", "BEARISH", "NEUTRAL") else "NEUTRAL"

    @field_validator("key_support", "key_resistance", "invalidation_price", mode="before")
    @classmethod
    def _norm_prices(cls, v: Any) -> float:
        return max(0.0, _coerce_float(v, 0.0))

    @field_validator("tech_score", mode="before")
    @classmethod
    def _norm_score(cls, v: Any) -> int:
        return _coerce_int(v, 50, 0, 100)


class DerivativesReportSchema(BaseModel):
    symbol: str = ""
    flow_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    oi_quadrant: str = "NEUTRAL"
    cvd_signal: str = "NEUTRAL"
    crowding_risk: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    oi_interpretation: str = ""
    tokenomics_note: str = ""
    squeeze_potential: str = "NONE"
    flow_score: int = 50
    summary: str = ""

    @field_validator("flow_bias", mode="before")
    @classmethod
    def _norm_fb(cls, v: Any) -> str:
        s = str(v or "NEUTRAL").upper().strip()
        return s if s in ("BULLISH", "BEARISH", "NEUTRAL") else "NEUTRAL"

    @field_validator("crowding_risk", mode="before")
    @classmethod
    def _norm_cr(cls, v: Any) -> str:
        s = str(v or "MEDIUM").upper().strip()
        return s if s in ("LOW", "MEDIUM", "HIGH") else "MEDIUM"

    @field_validator("flow_score", mode="before")
    @classmethod
    def _norm_fs(cls, v: Any) -> int:
        return _coerce_int(v, 50, 0, 100)


class NewsReportSchema(BaseModel):
    # Fail-closed (P0-3): a missing/unparseable news verdict is HIGH_RISK (entry veto),
    # never NORMAL. Only an explicit, valid model output may clear the veto.
    macro_regime: Literal["NORMAL", "CAUTION", "HIGH_RISK", "RISK_ON", "NEUTRAL", "RISK_OFF", "HIGH_UNCERTAINTY"] = "HIGH_RISK"
    sentiment_score: int = 0
    coin_catalysts: dict[str, Any] = Field(default_factory=dict)
    event_risk_warning: str = ""
    summary: str = ""

    @field_validator("macro_regime", mode="before")
    @classmethod
    def _norm_mr(cls, v: Any) -> str:
        s = str(v or "HIGH_RISK").upper().strip()
        allowed = ("NORMAL", "CAUTION", "HIGH_RISK", "RISK_ON", "NEUTRAL", "RISK_OFF", "HIGH_UNCERTAINTY")
        return s if s in allowed else "HIGH_RISK"

    @field_validator("sentiment_score", mode="before")
    @classmethod
    def _norm_ss(cls, v: Any) -> int:
        return _coerce_int(v, 0, -10, 10)


class ChallengerReportSchema(BaseModel):
    # Fail-closed (P0-3): a missing/unparseable challenger verdict is EXTREME
    # (code-level entry veto in RiskEngine), never merely HIGH.
    overall_risk_level: Literal["LOW", "MEDIUM", "HIGH", "EXTREME"] = "EXTREME"
    top_threats: list[str] = Field(default_factory=list)
    per_symbol_objections: dict[str, Any] = Field(default_factory=dict)
    recommended_caution: str = ""

    @field_validator("overall_risk_level", mode="before")
    @classmethod
    def _norm_rl(cls, v: Any) -> str:
        s = str(v or "EXTREME").upper().strip()
        return s if s in ("LOW", "MEDIUM", "HIGH", "EXTREME") else "EXTREME"


HOLD_REASON_CODES = (
    "NEWS_VETO",
    "CHALLENGER_RISK",
    "REGIME_CHAOS",
    "SQUEEZE_UNRESOLVED",
    "NO_SETUP",
    "RR_INSUFFICIENT",
    "CONFIDENCE_LOW",
    "OTHER",
)


class ChiefDecisionSchema(BaseModel):
    market_regime: str = "RANGING"
    selected_strategy: str = "DEFENSIVE_HOLD"
    action: Literal["OPEN_LONG", "OPEN_SHORT", "CLOSE_POSITION", "HOLD"] = "HOLD"
    # Gate attribution: chief's self-reported primary HOLD reason ("" on entry).
    # Cross-checked deterministically in committee.build_gate_attribution.
    hold_reason_code: str = ""

    @field_validator("hold_reason_code", mode="before")
    @classmethod
    def _norm_hold_reason(cls, v: Any) -> str:
        s = str(v or "").upper().strip()
        return s if s in HOLD_REASON_CODES else ""
    symbol: str = ""
    order_type: Literal["LIMIT", "MARKET"] = "LIMIT"
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit_1: float = 0.0
    take_profit_2: float = 0.0
    confidence: int = 0
    invalidation_condition: str = ""
    reasoning: str = ""

    @field_validator("action", mode="before")
    @classmethod
    def _norm_act(cls, v: Any) -> str:
        s = str(v or "HOLD").upper().strip()
        return s if s in ("OPEN_LONG", "OPEN_SHORT", "CLOSE_POSITION", "HOLD") else "HOLD"

    @field_validator("order_type", mode="before")
    @classmethod
    def _norm_ot(cls, v: Any) -> str:
        s = str(v or "LIMIT").upper().strip()
        return s if s in ("LIMIT", "MARKET") else "LIMIT"

    @field_validator("entry_price", "stop_loss", "take_profit_1", "take_profit_2", mode="before")
    @classmethod
    def _norm_px(cls, v: Any) -> float:
        return max(0.0, _coerce_float(v, 0.0))

    @field_validator("confidence", mode="before")
    @classmethod
    def _norm_conf(cls, v: Any) -> int:
        return _coerce_int(v, 0, 0, 100)


class GuardianDecisionSchema(BaseModel):
    """One Position Guardian decision. Garbage action -> HOLD (never CLOSE_NOW/reverse)."""

    symbol: str = ""
    action: Literal["HOLD", "CLOSE_NOW", "TIGHTEN_SL", "FLIP_REVERSE"] = "HOLD"
    confidence: int = 0
    new_stop_loss: float | None = None
    reverse_stop_loss: float | None = None
    reverse_tp1: float | None = None
    reverse_tp2: float | None = None
    reason: str = ""

    @field_validator("symbol", mode="before")
    @classmethod
    def _norm_sym(cls, v: Any) -> str:
        return str(v or "").upper().strip()

    @field_validator("action", mode="before")
    @classmethod
    def _norm_guard_action(cls, v: Any) -> str:
        s = str(v or "HOLD").upper().strip()
        return s if s in ("HOLD", "CLOSE_NOW", "TIGHTEN_SL", "FLIP_REVERSE") else "HOLD"

    @field_validator("confidence", mode="before")
    @classmethod
    def _norm_guard_conf(cls, v: Any) -> int:
        return _coerce_int(v, 0, 0, 100)

    @field_validator("new_stop_loss", "reverse_stop_loss", "reverse_tp1", "reverse_tp2", mode="before")
    @classmethod
    def _norm_guard_px(cls, v: Any) -> float | None:
        if v is None or v == "":
            return None
        val = _coerce_float(v, 0.0)
        return val if val > 0 else None

    @field_validator("reason", mode="before")
    @classmethod
    def _norm_reason(cls, v: Any) -> str:
        return str(v or "")[:200]


class GuardianReportSchema(BaseModel):
    """Position Guardian output. Parse failure -> empty decisions (no action taken)."""

    market_pulse: str = ""
    decisions: list[GuardianDecisionSchema] = Field(default_factory=list)

    @field_validator("market_pulse", mode="before")
    @classmethod
    def _norm_pulse(cls, v: Any) -> str:
        return str(v or "")[:300]

    @field_validator("decisions", mode="before")
    @classmethod
    def _norm_decisions(cls, v: Any) -> list[Any]:
        # Non-list garbage must not become actions; non-dict entries are dropped
        # here and re-filled as HOLD per open position by PositionGuardian.
        if not isinstance(v, list):
            return []
        return [d for d in v if isinstance(d, dict)]


class ReviewCoachSchema(BaseModel):
    """Post-trade review output. Defaults are EMPTY: garbage must not inject a rule
    into the Chief Trader's lesson memory (no fabricated actionable_rule)."""

    root_cause: str = ""
    what_worked: str = ""
    mistake_or_risk: str = ""
    actionable_rule: str = ""
    tags: list[str] = Field(default_factory=list)

    @field_validator("root_cause", "what_worked", "mistake_or_risk", "actionable_rule", mode="before")
    @classmethod
    def _norm_text(cls, v: Any) -> str:
        return str(v or "").strip()[:300]

    @field_validator("tags", mode="before")
    @classmethod
    def _norm_tags(cls, v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        return [str(t).strip()[:40] for t in v if str(t).strip()][:5]
