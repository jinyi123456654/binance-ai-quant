#!/usr/bin/env python3
"""Safe server entrypoint enforcing localhost-only binding when dashboard password is unset."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.auth import resolve_bind_host
from backend.config import config_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("start_server")


def main() -> int:
    has_pw = bool(config_manager.settings.security.dashboard_password_hash)
    requested_host = os.environ.get("BIND_HOST", "0.0.0.0")
    bind_host = resolve_bind_host(has_pw, requested_host)
    port = int(os.environ.get("PORT", "8080"))
    if not has_pw:
        logger.warning(
            "SECURITY GUARD: 未配置控制台访问密码 (DASHBOARD_PASSWORD)，已强制仅绑定 127.0.0.1:%d 禁止公网裸奔！",
            port,
        )
    else:
        logger.info("Dashboard password lock active; binding %s:%d", bind_host, port)
    os.environ["BAQ_BIND_HOST"] = bind_host  # app enforces password-clear ban on public bind
    uvicorn.run("backend.app:app", host=bind_host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
