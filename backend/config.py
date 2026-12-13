"""Dynamic configuration management with risk presets and JSON persistence."""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("BAQ_DATA_DIR", str(BASE_DIR / "data")))
CHARTS_DIR = DATA_DIR / "charts"
SETTINGS_FILE = DATA_DIR / "settings.json"
DB_FILE = DATA_DIR / "trading.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


class AgentModelRoute(BaseModel):
    provider: Literal["gemini", "deepseek", "openrouter"] = "gemini"
    model: str = "gemini-2.5-flash-lite"
    temperature: float = 0.2


class RiskConfig(BaseModel):
    preset: Literal["conservative", "aggressive", "extreme", "custom"] = "conservative"
    position_sizing_mode: Literal["risk_based", "fixed_margin"] = "risk_based"
    fixed_margin_pct: float = Field(default=10.0, ge=1.0, le=50.0)
    fixed_leverage: float = Field(default=3.0, ge=1.0, le=50.0)
    risk_per_trade_pct: float = Field(default=1.5, ge=0.2, le=10.0)
    max_leverage: float = Field(default=3.0, ge=1.0, le=20.0)
    max_open_positions: int = Field(default=3, ge=1, le=10)
    max_same_dir_risk_pct: float = Field(default=4.5, ge=1.0, le=50.0)
    daily_loss_limit_pct: float = Field(default=4.0, ge=1.0, le=50.0)
    max_consecutive_losses: int = Field(default=3, ge=1, le=15)
    cooldown_hours: float = Field(default=6.0, ge=0.5, le=48.0)
    min_rr_ratio: float = Field(default=1.8, ge=1.0, le=5.0)
    max_sl_distance_pct: float = Field(default=6.0, ge=1.0, le=20.0)
    min_sl_atr_multiple: float = Field(default=0.45, ge=0.1, le=3.0)
    tp1_close_ratio: float = Field(default=0.5, ge=0.1, le=0.9)
    auto_breakeven_after_tp1: bool = True
    trailing_stop_after_tp1: bool = True
    btc_trend_guard_enabled: bool = True
    symbol_loss_cooldown_hours: float = Field(default=4.0, ge=0.0, le=48.0)
    volatility_auto_deleverage: bool = True
    # Volatility exposure filter: DEFAULT OFF (code retained for traceability).
    # Holdout evidence (BTC/ETH trend, 2020-2023, frozen spec): scaling tiers
    # 0.5/0.7/0.85 gave Calmar 0.918/0.938/0.951 vs baseline 0.965 —
    # monotonic in scaling strength and all below baseline, so the optimal
    # scaling is 0 (not scaling). Max DD was unchanged (-20.65%), terminal
    # equity fell monotonically, and high-vol entries were net profitable
    # (+128.12U), so scaling only surrendered profit. The in-sample
    # 2024-2026 improvement (+117U) did not replicate out of sample.
    # Do not re-enable without new out-of-sample evidence.
    vol_exposure_filter_enabled: bool = False
    vol_exposure_percentile: float = Field(default=80.0, ge=50.0, le=99.0)
    vol_exposure_risk_factor: float = Field(default=0.5, ge=0.1, le=1.0)
    # Extreme-vol leverage cap: mechanical safety constraint, NOT a
    # statistically validated optimization and NOT position scaling. Only
    # binds in extreme states (vol14 >= own 365d 90th percentile) as a
    # step-wise leverage ceiling, to limit gap-through-stop losses
    # (tail diagnosis: worst trade -1.492R from gaps). Must never be used
    # for continuous position-size adjustment.
    vol_leverage_cap_enabled: bool = True
    vol_leverage_cap_percentile: float = Field(default=90.0, ge=80.0, le=99.0)
    vol_leverage_cap_max: float = Field(default=2.0, ge=1.0, le=10.0)
    funding_guard_enabled: bool = True
    macro_blackout_enabled: bool = True
    macro_blackout_minutes: int = Field(default=30, ge=5, le=120)


RISK_PRESETS: dict[str, dict[str, Any]] = {
    "conservative": {
        "preset": "conservative",
        "position_sizing_mode": "risk_based",
        "risk_per_trade_pct": 1.5,
        "max_leverage": 3.0,
        "max_open_positions": 3,
        "max_same_dir_risk_pct": 4.5,
        "daily_loss_limit_pct": 4.0,
        "max_consecutive_losses": 3,
        "cooldown_hours": 6.0,
        "min_rr_ratio": 1.8,
        "max_sl_distance_pct": 6.0,
        "min_sl_atr_multiple": 0.45,
        "tp1_close_ratio": 0.5,
        "auto_breakeven_after_tp1": True,
        "macro_blackout_enabled": True,
        "macro_blackout_minutes": 30,
    },
    "aggressive": {
        "preset": "aggressive",
        "position_sizing_mode": "risk_based",
        "risk_per_trade_pct": 3.0,
        "max_leverage": 10.0,
        "max_open_positions": 5,
        "max_same_dir_risk_pct": 10.0,
        "daily_loss_limit_pct": 8.0,
        "max_consecutive_losses": 5,
        "cooldown_hours": 4.0,
        "min_rr_ratio": 1.5,
        "max_sl_distance_pct": 8.0,
        "min_sl_atr_multiple": 0.35,
        "tp1_close_ratio": 0.5,
        "auto_breakeven_after_tp1": True,
        "macro_blackout_enabled": True,
        "macro_blackout_minutes": 30,
    },
    "extreme": {
        "preset": "extreme",
        "position_sizing_mode": "risk_based",
        "risk_per_trade_pct": 5.0,
        "max_leverage": 15.0,
        "max_open_positions": 6,
        "max_same_dir_risk_pct": 15.0,
        "daily_loss_limit_pct": 12.0,
        "max_consecutive_losses": 6,
        "cooldown_hours": 2.0,
        "min_rr_ratio": 1.3,
        "max_sl_distance_pct": 10.0,
        "min_sl_atr_multiple": 0.3,
        "tp1_close_ratio": 0.4,
        "auto_breakeven_after_tp1": True,
        "macro_blackout_enabled": False,
        "macro_blackout_minutes": 15,
    },
}


SYSTEM_PROFILES: dict[str, dict[str, Any]] = {
    "pro_high_rr_riskbased": {
        "name": "等风险保守方案（2% 以损定仓 · 未经校准）",
        "summary": "每次固定 2% 风险以损定仓(≤10x) · 前 25 主流币 · 精简4核心战法 · TP1平30%留70% · 60m 会诊 · 15m哨兵 · 8% 日熔断",
        "risk": {
            "preset": "custom",
            "position_sizing_mode": "risk_based",
            "fixed_margin_pct": 10.0,
            "fixed_leverage": 10.0,
            "risk_per_trade_pct": 2.0,
            "max_leverage": 10.0,
            "max_open_positions": 3,
            "max_same_dir_risk_pct": 6.0,
            "daily_loss_limit_pct": 8.0,
            "max_consecutive_losses": 3,
            "cooldown_hours": 4.0,
            "min_rr_ratio": 2.0,
            "max_sl_distance_pct": 6.0,
            "tp1_close_ratio": 0.30,
            "auto_breakeven_after_tp1": True,
            "trailing_stop_after_tp1": True,
            "btc_trend_guard_enabled": True,
            "symbol_loss_cooldown_hours": 4.0,
            "volatility_auto_deleverage": True,
            "funding_guard_enabled": True,
            "macro_blackout_enabled": True,
        },
        "trading": {
            "top_n_market_cap": 25,
            "radar_top_k": 3,
            "radar_interval_minutes": 15,
            "committee_interval_minutes": 60,
            "limit_order_expiry_hours": 2.0,
            "ai_aggression": "conservative",
            "indicator_engine_enabled": True,
            "indicator_execution_mode": "smart_tiered",
            "indicator_scan_interval_minutes": 5,
            "strat_boll_reversion": True,
            "strat_macd_zero_cross": False,
            "strat_macd_zero_breakout": False,
            "strat_rsi_wick_reversal": False,
            "strat_supertrend_kdj": True,
            "strat_squeeze_breakout": False,
            "strat_holy_grail_pullback": True,
            "strat_sfp_sweep": True,
            "regime_filter_enabled": True,
            "position_guard_enabled": True,
            "position_guard_interval_minutes": 15,
            "position_guard_fast_trigger": True,
            "position_guard_allow_reverse": False,
        },
    },
    "pro_steady_10x": {
        "name": "固定保证金 10x 方案（10%×10x · 单笔风险硬顶）",
        "summary": "每次 10% 本金 × 10x 逐仓(叠加单笔风险上限) · 前 30 主流币 · 精简4核心战法 · 方案C · TP1平30%留70% · 30m 均衡会诊 · 12% 日熔断",
        "risk": {
            "preset": "custom",
            "position_sizing_mode": "fixed_margin",
            "fixed_margin_pct": 10.0,
            "fixed_leverage": 10.0,
            "risk_per_trade_pct": 2.5,
            "max_leverage": 10.0,
            "max_open_positions": 3,
            "max_same_dir_risk_pct": 25.0,
            "daily_loss_limit_pct": 12.0,
            "max_consecutive_losses": 3,
            "cooldown_hours": 4.0,
            "min_rr_ratio": 2.0,
            "max_sl_distance_pct": 6.0,
            "tp1_close_ratio": 0.30,
            "auto_breakeven_after_tp1": True,
            "trailing_stop_after_tp1": True,
            "btc_trend_guard_enabled": True,
            "symbol_loss_cooldown_hours": 4.0,
            "volatility_auto_deleverage": True,
            "funding_guard_enabled": True,
            "macro_blackout_enabled": True,
        },
        "trading": {
            "top_n_market_cap": 30,
            "radar_top_k": 4,
            "radar_interval_minutes": 15,
            "committee_interval_minutes": 30,
            "limit_order_expiry_hours": 2.0,
            "ai_aggression": "balanced",
            "indicator_engine_enabled": True,
            "indicator_execution_mode": "smart_tiered",
            "indicator_scan_interval_minutes": 5,
            "strat_boll_reversion": True,
            "strat_macd_zero_cross": False,
            "strat_macd_zero_breakout": False,
            "strat_rsi_wick_reversal": False,
            "strat_supertrend_kdj": True,
            "strat_squeeze_breakout": False,
            "strat_holy_grail_pullback": True,
            "strat_sfp_sweep": True,
            "regime_filter_enabled": True,
            "position_guard_enabled": True,
            "position_guard_interval_minutes": 15,
            "position_guard_fast_trigger": True,
            "position_guard_allow_reverse": False,
        },
    },
    "pro_sniper_8x": {
        "name": "正交双共振 8x 方案（10%×8x · 严控频率）",
        "summary": "每次 10% 本金 × 8x 逐仓 · 前 25 主流币 · 精简4核心战法 · 方案B正交双共振 · TP1平30%留70% · 60m 会诊 · 10% 日熔断",
        "risk": {
            "preset": "custom",
            "position_sizing_mode": "fixed_margin",
            "fixed_margin_pct": 10.0,
            "fixed_leverage": 8.0,
            "risk_per_trade_pct": 2.0,
            "max_leverage": 8.0,
            "max_open_positions": 3,
            "max_same_dir_risk_pct": 20.0,
            "daily_loss_limit_pct": 10.0,
            "max_consecutive_losses": 3,
            "cooldown_hours": 6.0,
            "min_rr_ratio": 2.2,
            "max_sl_distance_pct": 6.0,
            "tp1_close_ratio": 0.30,
            "auto_breakeven_after_tp1": True,
            "trailing_stop_after_tp1": True,
            "btc_trend_guard_enabled": True,
            "symbol_loss_cooldown_hours": 6.0,
            "volatility_auto_deleverage": True,
            "funding_guard_enabled": True,
            "macro_blackout_enabled": True,
        },
        "trading": {
            "top_n_market_cap": 25,
            "radar_top_k": 3,
            "radar_interval_minutes": 15,
            "committee_interval_minutes": 60,
            "limit_order_expiry_hours": 2.0,
            "ai_aggression": "conservative",
            "indicator_engine_enabled": True,
            "indicator_execution_mode": "strict_confluence",
            "indicator_scan_interval_minutes": 5,
            "strat_boll_reversion": True,
            "strat_macd_zero_cross": False,
            "strat_macd_zero_breakout": False,
            "strat_rsi_wick_reversal": False,
            "strat_supertrend_kdj": True,
            "strat_squeeze_breakout": False,
            "strat_holy_grail_pullback": True,
            "strat_sfp_sweep": True,
            "regime_filter_enabled": True,
            "position_guard_enabled": True,
            "position_guard_interval_minutes": 15,
            "position_guard_fast_trigger": True,
            "position_guard_allow_reverse": False,
        },
    },
    "pro_growth_15x": {
        "name": "高波动 15x 方案（10%×15x · 高风险慎用）",
        "summary": "每次 10% 本金 × 15x 逐仓(高风险) · 前 30 币种 · 精简4核心战法 · 方案C · TP1平30%留70% · 45m 会诊 · 15% 日熔断",
        "risk": {
            "preset": "custom",
            "position_sizing_mode": "fixed_margin",
            "fixed_margin_pct": 10.0,
            "fixed_leverage": 15.0,
            "risk_per_trade_pct": 3.0,
            "max_leverage": 15.0,
            "max_open_positions": 4,
            "max_same_dir_risk_pct": 30.0,
            "daily_loss_limit_pct": 15.0,
            "max_consecutive_losses": 4,
            "cooldown_hours": 4.0,
            "min_rr_ratio": 1.8,
            "max_sl_distance_pct": 6.0,
            "tp1_close_ratio": 0.30,
            "auto_breakeven_after_tp1": True,
            "trailing_stop_after_tp1": True,
            "btc_trend_guard_enabled": True,
            "symbol_loss_cooldown_hours": 4.0,
            "volatility_auto_deleverage": True,
            "funding_guard_enabled": True,
            "macro_blackout_enabled": True,
        },
        "trading": {
            "top_n_market_cap": 30,
            "radar_top_k": 4,
            "radar_interval_minutes": 15,
            "committee_interval_minutes": 45,
            "limit_order_expiry_hours": 2.0,
            "ai_aggression": "active",
            "indicator_engine_enabled": True,
            "indicator_execution_mode": "smart_tiered",
            "indicator_scan_interval_minutes": 5,
            "strat_boll_reversion": True,
            "strat_macd_zero_cross": False,
            "strat_macd_zero_breakout": False,
            "strat_rsi_wick_reversal": False,
            "strat_supertrend_kdj": True,
            "strat_squeeze_breakout": False,
            "strat_holy_grail_pullback": True,
            "strat_sfp_sweep": True,
            "regime_filter_enabled": True,
            "position_guard_enabled": True,
            "position_guard_interval_minutes": 10,
            "position_guard_fast_trigger": True,
            "position_guard_allow_reverse": False,
        },
    },
}


class LLMConfig(BaseModel):
    profile: Literal["gemini_only", "gemini_deepseek_hybrid", "openrouter_all", "custom"] = "gemini_only"
    gemini_api_key: str = ""
    deepseek_api_key: str = ""
    openrouter_api_key: str = ""
    vision_enabled: bool = True
    # Existing installations on this release default to low effort for the DeepSeek chief only.
    deepseek_chief_mode: Literal["default", "balanced", "fast"] = "balanced"
    routes: dict[str, AgentModelRoute] = Field(
        default_factory=lambda: {
            "technical_vision": AgentModelRoute(provider="gemini", model="gemini-2.5-flash-lite", temperature=0.2),
            "derivatives_flow": AgentModelRoute(provider="gemini", model="gemini-2.5-flash-lite", temperature=0.2),
            "news_macro": AgentModelRoute(provider="gemini", model="gemini-2.5-flash-lite", temperature=0.2),
            "risk_challenger": AgentModelRoute(provider="gemini", model="gemini-2.5-flash-lite", temperature=0.3),
            "chief_trader": AgentModelRoute(provider="gemini", model="gemini-2.5-flash", temperature=0.15),
        }
    )

    def chief_speed_for(self, route: AgentModelRoute) -> str:
        if route.provider == "deepseek" and route.model in {"deepseek-v4-pro", "deepseek-flash"}:
            return self.deepseek_chief_mode
        return "default"


LLM_PROFILES: dict[str, dict[str, dict[str, Any]]] = {
    "gemini_only": {
        "technical_vision": {"provider": "gemini", "model": "gemini-2.5-flash-lite", "temperature": 0.2},
        "derivatives_flow": {"provider": "gemini", "model": "gemini-2.5-flash-lite", "temperature": 0.2},
        "news_macro": {"provider": "gemini", "model": "gemini-2.5-flash-lite", "temperature": 0.2},
        "risk_challenger": {"provider": "gemini", "model": "gemini-2.5-flash-lite", "temperature": 0.3},
        "chief_trader": {"provider": "gemini", "model": "gemini-2.5-flash", "temperature": 0.15},
    },
    "gemini_deepseek_hybrid": {
        "technical_vision": {"provider": "gemini", "model": "gemini-2.5-flash-lite", "temperature": 0.2},
        "derivatives_flow": {"provider": "deepseek", "model": "deepseek-flash", "temperature": 0.2},
        "news_macro": {"provider": "deepseek", "model": "deepseek-flash", "temperature": 0.2},
        "risk_challenger": {"provider": "deepseek", "model": "deepseek-flash", "temperature": 0.3},
        "chief_trader": {"provider": "deepseek", "model": "deepseek-v4-pro", "temperature": 0.15},
    },
    "openrouter_all": {
        "technical_vision": {"provider": "openrouter", "model": "google/gemini-2.5-flash", "temperature": 0.2},
        "derivatives_flow": {"provider": "openrouter", "model": "deepseek/deepseek-chat-v3-0324", "temperature": 0.2},
        "news_macro": {"provider": "openrouter", "model": "deepseek/deepseek-chat-v3-0324", "temperature": 0.2},
        "risk_challenger": {"provider": "openrouter", "model": "deepseek/deepseek-chat-v3-0324", "temperature": 0.3},
        "chief_trader": {"provider": "openrouter", "model": "google/gemini-2.5-flash", "temperature": 0.15},
    },
}


class NotifyConfig(BaseModel):
    feishu_webhook_url: str = ""
    feishu_secret: str = ""
    wecom_webhook_url: str = ""
    pushplus_token: str = ""
    notify_on_trade: bool = True
    notify_on_risk_halt: bool = True
    notify_daily_summary: bool = True


class TradingConfig(BaseModel):
    mode: Literal["paper", "testnet", "live"] = "paper"
    active_system_profile: str = ""
    live_confirmed: bool = False
    paused: bool = False
    initial_paper_balance: float = Field(default=10000.0, ge=100.0, le=10_000_000.0)
    top_n_market_cap: int = Field(default=50, ge=5, le=100)
    radar_top_k: int = Field(default=4, ge=1, le=8)
    radar_interval_minutes: int = Field(default=15, ge=5, le=60)
    committee_interval_minutes: int = Field(default=30, ge=10, le=240)
    ai_aggression: Literal["conservative", "balanced", "active"] = "balanced"
    # 0 = 不封顶（用户 2026-12-13 明确要求）；>0 时为每日 Token 熔断上限。
    # 用量账本仍照常记录，只是不再熔断。旧默认值 300_000 在加载时自动迁移为 0。
    daily_token_budget: int = Field(default=0, ge=0, le=100_000_000)
    committee_min_radar_score: float = Field(default=62.0, ge=0.0, le=100.0)
    committee_timeout_seconds: int = Field(default=90, ge=20, le=300)
    indicator_engine_enabled: bool = True
    indicator_execution_mode: Literal["smart_tiered", "auto_direct", "strict_confluence", "ai_confirm"] = "smart_tiered"
    indicator_scan_interval_minutes: int = Field(default=5, ge=3, le=30)
    strat_boll_reversion: bool = True
    strat_macd_zero_cross: bool = True
    strat_macd_zero_breakout: bool = True
    strat_rsi_wick_reversal: bool = True
    strat_supertrend_kdj: bool = True
    strat_squeeze_breakout: bool = True
    strat_holy_grail_pullback: bool = True
    strat_sfp_sweep: bool = True
    regime_filter_enabled: bool = True
    position_guard_enabled: bool = True
    position_guard_interval_minutes: int = Field(default=5, ge=1, le=30)
    position_guard_fast_trigger: bool = True
    position_guard_allow_reverse: bool = False
    enable_alert_wakeup: bool = True
    wakeup_score_threshold: float = Field(default=78.0, ge=50.0, le=98.0)
    limit_order_expiry_hours: float = Field(default=4.0, ge=0.5, le=24.0)
    maker_fee_rate: float = 0.0002
    taker_fee_rate: float = 0.0005
    slippage_bps: float = 3.0
    symbol_blacklist: list[str] = Field(default_factory=list)
    binance_api_key: str = ""
    binance_api_secret: str = ""
    binance_testnet_key: str = ""
    binance_testnet_secret: str = ""
    cryptopanic_api_key: str = ""


class SecurityConfig(BaseModel):
    dashboard_password_hash: str = ""
    auth_secret: str = ""


class AppSettings(BaseModel):
    trading: TradingConfig = Field(default_factory=TradingConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    notify: NotifyConfig = Field(default_factory=NotifyConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)


SECRET_FIELDS = {
    ("llm", "gemini_api_key"),
    ("llm", "deepseek_api_key"),
    ("llm", "openrouter_api_key"),
    ("trading", "binance_api_key"),
    ("trading", "binance_api_secret"),
    ("trading", "binance_testnet_key"),
    ("trading", "binance_testnet_secret"),
    ("trading", "cryptopanic_api_key"),
    ("notify", "feishu_webhook_url"),
    ("notify", "feishu_secret"),
    ("notify", "wecom_webhook_url"),
    ("notify", "pushplus_token"),
    ("security", "dashboard_password_hash"),
    ("security", "auth_secret"),
}


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "****"
    return f"{value[:4]}****{value[-4:]}"


# Pre-afe5b8d RiskConfig defaults were the aggressive preset values below.
# An existing settings.json still carrying them (preset "aggressive", the old
# default preset) almost certainly never made an explicit risk choice, so
# those fields are migrated to the conservative defaults on load. Fields the
# user changed to any other value, and non-"aggressive" presets (custom /
# system profiles / extreme), are left untouched and only warned about.
LEGACY_AGGRESSIVE_RISK_DEFAULTS: dict[str, float] = {
    "risk_per_trade_pct": 3.0,
    "max_leverage": 10.0,
    "max_open_positions": 5,
    "max_same_dir_risk_pct": 10.0,
    "daily_loss_limit_pct": 8.0,
}
CONSERVATIVE_RISK_VALUES: dict[str, float] = {
    "risk_per_trade_pct": 1.5,
    "max_leverage": 3.0,
    "max_open_positions": 3,
    "max_same_dir_risk_pct": 4.5,
    "daily_loss_limit_pct": 4.0,
}


class ConfigManager:
    """Thread-safe configuration loader and saver with environment overrides."""

    def __init__(self, path: Path = SETTINGS_FILE) -> None:
        self.path = path
        self.settings = self._load()

    def _load(self) -> AppSettings:
        import secrets as _secrets

        data: dict[str, Any] = {}
        file_existed = self.path.exists()
        if file_existed:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
            if not isinstance(data, dict):
                data = {}
            self._migrate_legacy_risk_defaults(data)
            self._migrate_retired_deepseek_models(data)
            self._migrate_token_budget_uncapped(data)
        settings = AppSettings.model_validate(data)
        if file_existed:
            self._warn_non_conservative_risk(settings)
        if not settings.security.auth_secret:
            settings.security.auth_secret = _secrets.token_hex(32)
        self._apply_env_defaults(settings)
        self._save(settings)
        return settings

    def _migrate_legacy_risk_defaults(self, data: dict[str, Any]) -> None:
        risk = data.get("risk")
        if not isinstance(risk, dict):
            return
        # Only the old default preset (or a missing preset) is eligible;
        # explicit custom/profile/extreme choices are never rewritten.
        if risk.get("preset") not in (None, "aggressive"):
            return
        migrated: dict[str, tuple[Any, Any]] = {}
        for field, legacy_val in LEGACY_AGGRESSIVE_RISK_DEFAULTS.items():
            val = risk.get(field)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val == legacy_val:
                migrated[field] = (val, CONSERVATIVE_RISK_VALUES[field])
        if not migrated:
            return
        # Timestamped backup of the pre-migration file before any rewrite.
        backup = self.path.with_name(
            f"{self.path.name}.bak-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        )
        try:
            shutil.copy2(self.path, backup)
        except OSError as exc:
            logger.warning("⚠️ 旧风控默认值迁移前备份失败 (%s): %s", backup, exc)
            backup = None  # type: ignore[assignment]
        for field, (_old, new_val) in migrated.items():
            risk[field] = new_val
        all_conservative = all(
            risk.get(f, v) == v for f, v in CONSERVATIVE_RISK_VALUES.items()
        )
        risk["preset"] = "conservative" if all_conservative else "custom"
        logger.warning(
            "⚠️⚠️ 风控配置迁移：settings.json 仍为旧版激进默认值，已迁移 %s；"
            "原文件备份于 %s。如确需激进参数，请在后台显式重新设置。",
            ", ".join(f"{f}: {old} -> {new}" for f, (old, new) in migrated.items()),
            backup,
        )

    # DeepSeek retired the deepseek-chat / deepseek-reasoner API names on
    # 2026-07-24; the live model IDs are deepseek-flash (successor to the
    # chat alias) and deepseek-v4-pro (stronger tier, successor role of
    # reasoner). Saved settings still carrying the retired names fail model
    # validation (fail-closed), so migrate them on load with a backup.
    RETIRED_DEEPSEEK_MODELS: dict[str, str] = {
        "deepseek-chat": "deepseek-flash",
        "deepseek-reasoner": "deepseek-v4-pro",
        "deepseek-v4-flash": "deepseek-flash",
    }

    def _migrate_retired_deepseek_models(self, data: dict[str, Any]) -> None:
        llm = data.get("llm")
        if not isinstance(llm, dict):
            return
        routes = llm.get("routes")
        if not isinstance(routes, dict):
            return
        migrated: list[str] = []
        for role, rt in routes.items():
            if not isinstance(rt, dict) or rt.get("provider") != "deepseek":
                continue
            new_model = self.RETIRED_DEEPSEEK_MODELS.get(str(rt.get("model", "")).strip())
            if new_model:
                migrated.append(f"{role}: {rt['model']} -> {new_model}")
                rt["model"] = new_model
        if not migrated:
            return
        backup = self.path.with_name(
            f"{self.path.name}.bak-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        )
        try:
            shutil.copy2(self.path, backup)
        except OSError as exc:
            logger.warning("⚠️ DeepSeek 旧模型名迁移前备份失败 (%s): %s", backup, exc)
            backup = None  # type: ignore[assignment]
        logger.warning(
            "⚠️ DeepSeek 模型名迁移：deepseek-chat/reasoner 已于 2026-07-24 退役，"
            "已迁移 %s；原文件备份于 %s。",
            ", ".join(migrated),
            backup,
        )

    # Daily token budget is uncapped by default (0 = unlimited) per user
    # decision 2026-12-13. Saved settings still carrying exactly the old
    # default 300_000 almost certainly never made an explicit choice, so
    # migrate that exact value to 0 on load with a backup. Any other value
    # is an explicit cap and is left untouched. Usage accounting continues
    # regardless; only the circuit breaker is disabled at 0.
    LEGACY_TOKEN_BUDGET_DEFAULT = 300_000

    def _migrate_token_budget_uncapped(self, data: dict[str, Any]) -> None:
        trading = data.get("trading")
        if not isinstance(trading, dict):
            return
        val = trading.get("daily_token_budget")
        if isinstance(val, bool) or val != self.LEGACY_TOKEN_BUDGET_DEFAULT:
            return
        backup = self.path.with_name(
            f"{self.path.name}.bak-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        )
        try:
            shutil.copy2(self.path, backup)
        except OSError as exc:
            logger.warning("⚠️ Token 预算迁移前备份失败 (%s): %s", backup, exc)
            backup = None  # type: ignore[assignment]
        trading["daily_token_budget"] = 0
        logger.warning(
            "⚠️ 每日 Token 预算迁移：旧默认值 %d 已改为 0（不封顶，用量仍记录）；"
            "原文件备份于 %s。如需封顶，请在后台显式设置正数。",
            self.LEGACY_TOKEN_BUDGET_DEFAULT,
            backup,
        )

    @staticmethod
    def _warn_non_conservative_risk(settings: AppSettings) -> None:
        over = {
            f: getattr(settings.risk, f)
            for f, cap in CONSERVATIVE_RISK_VALUES.items()
            if getattr(settings.risk, f) > cap
        }
        if over:
            logger.warning(
                "⚠️⚠️ 当前风控参数高于保守默认值（未自动修改，请确认是显式选择）: %s"
                "（保守值: %s）",
                ", ".join(f"{f}={v}" for f, v in over.items()),
                ", ".join(f"{f}={v}" for f, v in CONSERVATIVE_RISK_VALUES.items()),
            )

    def _apply_env_defaults(self, s: AppSettings) -> None:
        from backend.auth import hash_password

        env_map = {
            "GEMINI_API_KEY": ("llm", "gemini_api_key"),
            "DEEPSEEK_API_KEY": ("llm", "deepseek_api_key"),
            "OPENROUTER_API_KEY": ("llm", "openrouter_api_key"),
            "BINANCE_API_KEY": ("trading", "binance_api_key"),
            "BINANCE_API_SECRET": ("trading", "binance_api_secret"),
            "BINANCE_TESTNET_KEY": ("trading", "binance_testnet_key"),
            "BINANCE_TESTNET_SECRET": ("trading", "binance_testnet_secret"),
            "FEISHU_WEBHOOK_URL": ("notify", "feishu_webhook_url"),
            "FEISHU_SECRET": ("notify", "feishu_secret"),
            "WECOM_WEBHOOK_URL": ("notify", "wecom_webhook_url"),
            "PUSHPLUS_TOKEN": ("notify", "pushplus_token"),
        }
        for env_key, (section, field) in env_map.items():
            val = os.environ.get(env_key, "").strip()
            if val and not getattr(getattr(s, section), field):
                setattr(getattr(s, section), field, val)
        from backend.auth import MIN_PASSWORD_LENGTH

        env_pw = os.environ.get("DASHBOARD_PASSWORD", "").strip()
        if env_pw and len(env_pw) < MIN_PASSWORD_LENGTH:
            # Short env password is treated as NO password: the dashboard
            # then only binds localhost (resolve_bind_host). Never hash a
            # brute-forceable password and call the deployment protected.
            logger.warning(
                "⚠️⚠️ SECURITY: 环境变量 DASHBOARD_PASSWORD 长度不足 %d 位，已忽略并视为未设置密码"
                "（控制台将仅绑定 127.0.0.1）。请设置 >=%d 位强密码后重启。",
                MIN_PASSWORD_LENGTH,
                MIN_PASSWORD_LENGTH,
            )
            env_pw = ""
        if env_pw and not s.security.dashboard_password_hash:
            s.security.dashboard_password_hash = hash_password(env_pw)

    def _save(self, settings: AppSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(settings.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def get_public_dict(self) -> dict[str, Any]:
        raw = self.settings.model_dump()
        for section, field in SECRET_FIELDS:
            val = raw[section].get(field, "")
            raw[section][field] = mask_secret(val)
            raw[section][f"{field}_configured"] = bool(val)
        raw["security"] = {"password_enabled": bool(self.settings.security.dashboard_password_hash)}
        return raw

    def update(self, patch: dict[str, Any]) -> AppSettings:
        current = self.settings.model_dump()
        for section, values in patch.items():
            if section not in current or not isinstance(values, dict):
                continue
            for key, val in values.items():
                if (section, key) in SECRET_FIELDS:
                    # Keep existing secret if frontend submits masked placeholder or empty unchanged marker
                    if isinstance(val, str) and ("****" in val or val == "__UNCHANGED__"):
                        continue
                if key == "routes" and section == "llm" and isinstance(val, dict):
                    current["llm"]["routes"].update(val)
                elif key in current[section]:
                    current[section][key] = val

        # Apply preset if requested explicitly without custom overrides
        if "risk" in patch and isinstance(patch["risk"], dict):
            req_preset = patch["risk"].get("preset")
            if req_preset in RISK_PRESETS and len(patch["risk"]) == 1:
                current["risk"] = dict(RISK_PRESETS[req_preset])

        if "llm" in patch and isinstance(patch["llm"], dict):
            req_profile = patch["llm"].get("profile")
            if req_profile in LLM_PROFILES and "routes" not in patch["llm"]:
                current["llm"]["routes"] = dict(LLM_PROFILES[req_profile])

        self.settings = AppSettings.model_validate(current)
        self._save(self.settings)
        return self.settings

    def apply_system_profile(self, profile_id: str) -> AppSettings:
        """Apply a complete risk + trading pro profile while preserving mode, API keys, notify & security."""
        if profile_id not in SYSTEM_PROFILES:
            raise ValueError(f"未知整套方案: {profile_id}")
        prof = SYSTEM_PROFILES[profile_id]
        trading_patch = dict(prof["trading"])
        trading_patch["active_system_profile"] = profile_id
        return self.update({"risk": dict(prof["risk"]), "trading": trading_patch})


config_manager = ConfigManager()
