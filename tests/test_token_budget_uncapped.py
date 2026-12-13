"""Daily token budget uncapped (0 = unlimited), user decision 2026-12-13."""

import json

from backend.agents.llm_client import DailyTokenBudgetStore
from backend.config import ConfigManager, TradingConfig


def test_default_budget_is_uncapped():
    assert TradingConfig().daily_token_budget == 0


def test_legacy_default_300k_migrates_to_uncapped_with_backup(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"trading": {"daily_token_budget": 300000}}), encoding="utf-8")
    mgr = ConfigManager(path=path)
    assert mgr.settings.trading.daily_token_budget == 0
    assert list(tmp_path.glob("settings.json.bak-*"))  # backup written


def test_explicit_cap_is_not_migrated(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"trading": {"daily_token_budget": 2000000}}), encoding="utf-8")
    mgr = ConfigManager(path=path)
    assert mgr.settings.trading.daily_token_budget == 2000000
    assert not list(tmp_path.glob("settings.json.bak-*"))


def test_uncapped_check_never_blocks_but_accounting_continues(tmp_path):
    store = DailyTokenBudgetStore(tmp_path / "token_budget.json")
    store.record({"prompt_tokens": 500_000, "completion_tokens": 100_000,
                  "total_tokens": 600_000}, role="chief_trader")
    # 0 / negative / None all mean unlimited: no raise even far past old cap.
    store.check(0, role="chief_trader")
    store.check(-1, role="chief_trader")
    store.check(None, role="chief_trader")
    # Accounting still recorded.
    assert store.used_today() == 600_000
    assert store.snapshot()["by_role"]["chief_trader"] == 600_000
