"""Strict Pydantic output schemas for every LLM agent role (with numeric clamping & fail-closed defaults)."""

from __future__ import annotations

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
    macro_regime: Literal["NORMAL", "CAUTION", "HIGH_RISK", "RISK_ON", "NEUTRAL", "RISK_OFF", "HIGH_UNCERTAINTY"] = "NORMAL"
    sentiment_score: int = 0
    coin_catalysts: dict[str, Any] = Field(default_factory=dict)
    event_risk_warning: str = ""
    summary: str = ""

    @field_validator("macro_regime", mode="before")
    @classmethod
    def _norm_mr(cls, v: Any) -> str:
        s = str(v or "NORMAL").upper().strip()
        allowed = ("NORMAL", "CAUTION", "HIGH_RISK", "RISK_ON", "NEUTRAL", "RISK_OFF", "HIGH_UNCERTAINTY")
        return s if s in allowed else "CAUTION"

    @field_validator("sentiment_score", mode="before")
    @classmethod
    def _norm_ss(cls, v: Any) -> int:
        return _coerce_int(v, 0, -10, 10)


class ChallengerReportSchema(BaseModel):
    overall_risk_level: Literal["LOW", "MEDIUM", "HIGH", "EXTREME"] = "HIGH"
    top_threats: list[str] = Field(default_factory=list)
    per_symbol_objections: dict[str, Any] = Field(default_factory=dict)
    recommended_caution: str = ""

    @field_validator("overall_risk_level", mode="before")
    @classmethod
    def _norm_rl(cls, v: Any) -> str:
        s = str(v or "HIGH").upper().strip()
        return s if s in ("LOW", "MEDIUM", "HIGH", "EXTREME") else "HIGH"


class ChiefDecisionSchema(BaseModel):
    market_regime: str = "RANGING"
    selected_strategy: str = "DEFENSIVE_HOLD"
    action: Literal["OPEN_LONG", "OPEN_SHORT", "CLOSE_POSITION", "HOLD"] = "HOLD"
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
