"""Multi-channel trade & risk notifier for Feishu (Interactive Card), Enterprise WeChat, and PushPlus (WeChat)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import time
from typing import Any

import httpx

from backend.config import NotifyConfig

logger = logging.getLogger(__name__)


class Notifier:
    """Sends rich trade & alert messages to Feishu, Enterprise WeChat, and PushPlus."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=4.0))

    async def close(self) -> None:
        await self._client.aclose()

    async def send_alert(
        self,
        cfg: NotifyConfig,
        title: str,
        lines: list[str],
        color: str = "blue",
    ) -> dict[str, Any]:
        """Dispatch alert across all configured channels. color in {'green', 'red', 'orange', 'blue'}."""
        results: dict[str, Any] = {}
        md_body = "\n".join(lines)

        if cfg.feishu_webhook_url.strip():
            results["feishu"] = await self._send_feishu(
                cfg.feishu_webhook_url.strip(), cfg.feishu_secret.strip(), title, md_body, color
            )
        if cfg.wecom_webhook_url.strip():
            results["wecom"] = await self._send_wecom(cfg.wecom_webhook_url.strip(), title, md_body)
        if cfg.pushplus_token.strip():
            results["pushplus"] = await self._send_pushplus(cfg.pushplus_token.strip(), title, md_body)

        if not results:
            return {"sent": False, "detail": "未配置任何飞书或微信推送通道"}
        return {"sent": True, "channels": results}

    async def _send_feishu(
        self, webhook_url: str, secret: str, title: str, markdown_content: str, color: str
    ) -> dict[str, Any]:
        template_map = {"green": "green", "red": "red", "orange": "orange", "blue": "blue"}
        payload: dict[str, Any] = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {"tag": "plain_text", "content": title},
                    "template": template_map.get(color, "blue"),
                },
                "elements": [
                    {"tag": "markdown", "content": markdown_content},
                    {
                        "tag": "note",
                        "elements": [{"tag": "plain_text", "content": "Binance AI Quant 多智能体量化交易系统"}],
                    },
                ],
            },
        }
        if secret:
            ts = str(int(time.time()))
            string_to_sign = f"{ts}\n{secret}".encode("utf-8")
            hmac_code = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
            payload["timestamp"] = ts
            payload["sign"] = base64.b64encode(hmac_code).decode("utf-8")

        try:
            resp = await self._client.post(webhook_url, json=payload)
            return {"ok": resp.status_code == 200, "status": resp.status_code, "body": resp.text[:160]}
        except Exception as exc:
            logger.warning("Feishu webhook failed: %s", exc)
            return {"ok": False, "error": str(exc)}

    async def _send_wecom(self, webhook_url: str, title: str, markdown_content: str) -> dict[str, Any]:
        payload = {
            "msgtype": "markdown",
            "markdown": {"content": f"### {title}\n{markdown_content}"},
        }
        try:
            resp = await self._client.post(webhook_url, json=payload)
            return {"ok": resp.status_code == 200, "status": resp.status_code, "body": resp.text[:160]}
        except Exception as exc:
            logger.warning("WeCom webhook failed: %s", exc)
            return {"ok": False, "error": str(exc)}

    async def _send_pushplus(self, token: str, title: str, markdown_content: str) -> dict[str, Any]:
        payload = {
            "token": token,
            "title": title,
            "content": markdown_content,
            "template": "markdown",
        }
        try:
            resp = await self._client.post("https://www.pushplus.plus/send", json=payload)
            return {"ok": resp.status_code == 200, "status": resp.status_code, "body": resp.text[:160]}
        except Exception as exc:
            logger.warning("PushPlus send failed: %s", exc)
            return {"ok": False, "error": str(exc)}


notifier = Notifier()
