#!/usr/bin/env python3
"""Apply a turnkey full-system pro trading profile cleanly without touching API keys, Live mode, or passwords."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import SYSTEM_PROFILES, config_manager


def main() -> int:
    # No-arg default: conservative equal-risk (risk_based) profile, never the
    # fixed-margin 10x profile. Higher-leverage profiles require explicit naming.
    profile_id = sys.argv[1] if len(sys.argv) > 1 else "pro_high_rr_riskbased"
    if profile_id not in SYSTEM_PROFILES:
        print(f"未知方案: {profile_id}，可选: {', '.join(SYSTEM_PROFILES.keys())}")
        return 1
    meta = SYSTEM_PROFILES[profile_id]
    config_manager.apply_system_profile(profile_id)
    print(f"✅ 已自动套用整套实盘方案：{meta['name']}")
    print(f"   配置摘要：{meta['summary']}")
    print(f"   原有模式 ({config_manager.settings.trading.mode.upper()})、API Key、通知与密码锁均已完整保留！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
