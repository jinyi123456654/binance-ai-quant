"""Dynamic configuration management with risk presets and JSON persistence."""

from __future__ import annotations

import json
import os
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


class AgentModelRoute(BaseModel):
    provider: Literal["gemini", "deepseek", "openrouter"] = "gemini"
    model: str = "gemini-2.5-flash-lite"
    temperature: float = 0.2


class RiskConfig(BaseModel):
    preset: Literal["conservative", "aggressive", "extreme", "custom"] = "aggressive"
    position_sizing_mode: Literal["risk_based", "fixed_margin"] = "risk_based"
    fixed_margin_pct: float = Field(default=10.0, ge=1.0, le=50.0)
    fixed_leverage: float = Field(default=20.0, ge=1.0, le=50.0)
    risk_per_trade_pct: float = Field(default=3.0, ge=0.2, le=10.0)
    max_leverage: float = Field(default=10.0, ge=1.0, le=20.0)
    max_open_positions: int = Field(default=5, ge=1, le=10)
    max_same_dir_risk_pct: float = Field(default=10.0, ge=1.0, le=50.0)
    daily_loss_limit_pct: float = Field(default=8.0, ge=1.0, le=50.0)
    max_consecutive_losses: int = Field(default=5, ge=1, le=15)
    cooldown_hours: float = Field(default=4.0, ge=0.5, le=48.0)
    min_rr_ratio: float = Field(default=1.5, ge=1.0, le=5.0)
    max_sl_distance_pct: float = Field(default=8.0, ge=1.0, le=20.0)
    min_sl_atr_multiple: float = Field(default=0.35, ge=0.1, le=3.0)
    tp1_close_ratio: float = Field(default=0.5, ge=0.1, le=0.9)
    auto_breakeven_after_tp1: bool = True
    trailing_stop_after_tp1: bool = True
    btc_trend_guard_enabled: bool = True
    symbol_loss_cooldown_hours: float = Field(default=4.0, ge=0.0, le=48.0)
    volatility_auto_deleverage: bool = True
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
        "name": "高盈亏比等风险复利方案（推荐止血 · 2%以损定仓）",
        "summary": "每次固定 2% 风险以损定仓(≤10x) · 前 25 主流币 · 精简4核心战法 · TP1平30%留70%跑大盈亏比 · 60m 稳健会诊 · 15m冷静哨兵 · 8% 日熔断",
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
        "name": "高胜率稳健复利方案（强烈推荐 · 10%×10x）",
        "summary": "每次 10% 本金 × 10x 逐仓 · 前 30 主流币 · 精简4核心战法 · 方案C智能分级 · TP1平30%留70%追踪 · 30m 均衡会诊 · 12% 日熔断",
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
        "name": "极高胜率双共振狙击方案（8x · 宁缺毋滥）",
        "summary": "每次 10% 本金 × 8x 逐仓 · 前 25 主流币 · 精简4核心战法 · 方案B严格双战法共振 · TP1平30%留70%追踪 · 60m 稳健狙击 · 10% 日熔断",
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
        "name": "进取波段加速方案（15x · 跑顺盈利后提速）",
        "summary": "每次 10% 本金 × 15x 逐仓 · 前 30 币种 · 精简4核心战法 · 方案C智能分级 · TP1平30%留70%追踪 · 45m 活跃波段 · 15% 日熔断",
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
    routes: dict[str, AgentModelRoute] = Field(
        default_factory=lambda: {
            "technical_vision": AgentModelRoute(provider="gemini", model="gemini-2.5-flash-lite", temperature=0.2),
            "derivatives_flow": AgentModelRoute(provider="gemini", model="gemini-2.5-flash-lite", temperature=0.2),
            "news_macro": AgentModelRoute(provider="gemini", model="gemini-2.5-flash-lite", temperature=0.2),
            "risk_challenger": AgentModelRoute(provider="gemini", model="gemini-2.5-flash-lite", temperature=0.3),
            "chief_trader": AgentModelRoute(provider="gemini", model="gemini-2.5-flash", temperature=0.15),
        }
    )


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
        "derivatives_flow": {"provider": "deepseek", "model": "deepseek-chat", "temperature": 0.2},
        "news_macro": {"provider": "deepseek", "model": "deepseek-chat", "temperature": 0.2},
        "risk_challenger": {"provider": "deepseek", "model": "deepseek-chat", "temperature": 0.3},
        "chief_trader": {"provider": "deepseek", "model": "deepseek-reasoner", "temperature": 0.15},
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
    daily_token_budget: int = Field(default=300_000, ge=10_000, le=5_000_000)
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


class ConfigManager:
    """Thread-safe configuration loader and saver with environment overrides."""

    def __init__(self, path: Path = SETTINGS_FILE) -> None:
        self.path = path
        self.settings = self._load()

    def _load(self) -> AppSettings:
        import secrets as _secrets

        data: dict[str, Any] = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        settings = AppSettings.model_validate(data)
        if not settings.security.auth_secret:
            settings.security.auth_secret = _secrets.token_hex(32)
        self._apply_env_defaults(settings)
        self._save(settings)
        return settings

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
        env_pw = os.environ.get("DASHBOARD_PASSWORD", "").strip()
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
