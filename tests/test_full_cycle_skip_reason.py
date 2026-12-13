"""Regression: manual full-cycle must surface why the committee did not start.

Bug (2026-12-13): user clicked 一键全流程巡检, radar+indicator ran, agents stayed
待命, no session. Committee skip paths (daily token budget熔断 etc.) returned a
bare {"skipped": True} that run_full_cycle swallowed into "全流程完成 #None".
"""

import asyncio
from pathlib import Path


def test_full_cycle_surfaces_token_budget_skip(tmp_path: Path):
    from backend.config import ConfigManager
    from backend.database import Database
    from backend.trading.engine import TradingEngine

    async def _run():
        cm = ConfigManager(tmp_path / "settings.json")
        cm.update(
            {
                "trading": {
                    "mode": "paper",
                    "indicator_engine_enabled": False,
                    "daily_token_budget": 10_000,
                }
            }
        )
        test_db = Database(tmp_path / "skip.db")
        await test_db.init()
        eng = TradingEngine(cfg_mgr=cm, database=test_db)

        async def fake_radar():
            return {
                "universe_size": 100,
                "btc_price": 48551.0,
                "btc_change_24h": 2.06,
                "top_candidates": [
                    {"symbol": "XRPUSDT", "base": "XRP", "score": 96.0,
                     "quote_volume_24h": 247_000_000, "circulating_ratio": 0.6}
                ],
                "all_scores": [],
                "data_source": "binance_fapi",
            }

        eng.run_radar_scan = fake_radar
        # Simulate budget exhausted today
        eng.committee.client.daily_token_usage = lambda: {"total_tokens": 999_999}

        res = await eng.run_full_cycle()
        assert res["status"] == "committee_skipped"
        assert res["session_id"] is None
        assert "Token" in res["skipped_reason"]
        assert "未启动" in res["summary"]
        assert "#None" not in res["summary"]

        # Skip must be in the event log, not just server logger
        events = await test_db.get_events(limit=20)
        assert any("未启动" in str(e.get("message", "")) for e in events)
        await eng.stop()

    asyncio.run(_run())
