"""Unified async LLM client supporting Google Gemini (native Vision), DeepSeek, and OpenRouter."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

import httpx

from backend.config import AgentModelRoute, LLMConfig

logger = logging.getLogger(__name__)


class LLMCallError(RuntimeError):
    pass


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM output, handling markdown fences and leading text."""
    cleaned = text.strip()
    if not cleaned:
        return {}

    # Strip ```json ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else {"result": parsed}
        except json.JSONDecodeError:
            pass

    logger.warning("Failed to parse strict JSON from LLM output; returning raw_text wrapper.")
    return {"raw_text": text[:1200], "parse_error": True}


class UnifiedLLMClient:
    """Routes agent calls to Gemini, DeepSeek, or OpenRouter with multimodal K-line PNG support."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0))

    async def close(self) -> None:
        await self._client.aclose()

    def has_key_for(self, llm_cfg: LLMConfig, provider: str) -> bool:
        if provider == "gemini":
            return bool(llm_cfg.gemini_api_key.strip())
        if provider == "deepseek":
            return bool(llm_cfg.deepseek_api_key.strip())
        if provider == "openrouter":
            return bool(llm_cfg.openrouter_api_key.strip())
        return False

    async def call_json(
        self,
        llm_cfg: LLMConfig,
        route: AgentModelRoute,
        system_prompt: str,
        user_prompt: str,
        image_b64: str | None = None,
    ) -> dict[str, Any]:
        """Invoke configured LLM provider and return {data, usage, latency_ms, provider, model}."""
        provider = route.provider
        model = route.model

        # Auto-upgrade deprecated Gemini 2.0/2.5 IDs (retired for new users) to current stable replacements
        deprecated_gemini_map = {
            "gemini-2.5-flash": "gemini-3.5-flash-lite",
            "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
            "gemini-2.0-flash": "gemini-3.5-flash-lite",
            "gemini-2.5-pro": "gemini-3.8-flash",
        }
        if provider == "gemini" and model in deprecated_gemini_map:
            new_model = deprecated_gemini_map[model]
            logger.info("Auto-migrating deprecated Gemini model %s -> %s", model, new_model)
            model = new_model

        # Automatic fallback if primary provider key isn't configured yet
        if not self.has_key_for(llm_cfg, provider):
            if provider != "gemini" and self.has_key_for(llm_cfg, "gemini"):
                logger.info("Provider %s key not configured; falling back to Gemini.", provider)
                provider = "gemini"
                model = "gemini-3.5-flash-lite"
            elif provider != "deepseek" and self.has_key_for(llm_cfg, "deepseek"):
                logger.info("Provider %s key not configured; falling back to DeepSeek.", provider)
                provider = "deepseek"
                model = "deepseek-chat"
            elif provider != "openrouter" and self.has_key_for(llm_cfg, "openrouter"):
                provider = "openrouter"
                model = "google/gemini-3.5-flash-lite"
            else:
                raise LLMCallError(
                    f"未配置 {provider.upper()} API Key，请在网页后台「模型与系统设置」中填写 Gemini 或 DeepSeek API Key（或运行免 Key 演示演练）。"
                )

        use_image = image_b64 if llm_cfg.vision_enabled else None
        t0 = time.perf_counter()

        last_err: Exception | None = None
        for attempt in range(2):
            try:
                if provider == "gemini":
                    raw_text, usage = await self._call_gemini(
                        api_key=llm_cfg.gemini_api_key.strip(),
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=route.temperature,
                        image_b64=use_image,
                    )
                elif provider == "deepseek":
                    raw_text, usage = await self._call_openai_compat(
                        base_url="https://api.deepseek.com/chat/completions",
                        api_key=llm_cfg.deepseek_api_key.strip(),
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=route.temperature,
                        image_b64=None,  # DeepSeek is text-only; visual analysis routes to Gemini
                    )
                elif provider == "openrouter":
                    raw_text, usage = await self._call_openai_compat(
                        base_url="https://openrouter.ai/api/v1/chat/completions",
                        api_key=llm_cfg.openrouter_api_key.strip(),
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=route.temperature,
                        image_b64=use_image,
                        extra_headers={
                            "HTTP-Referer": "https://github.com/binance-ai-quant",
                            "X-Title": "Binance AI Quant Multi-Agent",
                        },
                    )
                else:
                    raise LLMCallError(f"Unsupported provider: {provider}")

                latency_ms = int((time.perf_counter() - t0) * 1000)
                return {
                    "data": extract_json_object(raw_text),
                    "usage": usage,
                    "latency_ms": latency_ms,
                    "provider": provider,
                    "model": model,
                }
            except Exception as exc:
                last_err = exc
                if attempt == 0:
                    await asyncio.sleep(1.5)
                    continue
                raise LLMCallError(f"{provider}/{model} 调用失败: {exc}") from exc

        raise LLMCallError(str(last_err))

    async def _call_gemini(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        image_b64: str | None = None,
    ) -> tuple[str, dict[str, int]]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        parts: list[dict[str, Any]] = []
        if image_b64:
            parts.append({"inlineData": {"mimeType": "image/png", "data": image_b64}})
        parts.append({"text": user_prompt})

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        resp = await self._client.post(url, params={"key": api_key}, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini returned empty candidates: {str(body)[:240]}")
        resp_parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in resp_parts if "text" in p)
        um = body.get("usageMetadata", {})
        usage = {
            "prompt_tokens": int(um.get("promptTokenCount", 0)),
            "completion_tokens": int(um.get("candidatesTokenCount", 0)),
            "total_tokens": int(um.get("totalTokenCount", 0)),
        }
        return text, usage

    async def _call_openai_compat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        image_b64: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[str, dict[str, int]]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)

        if image_b64:
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ]
        else:
            user_content = user_prompt

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if "reasoner" not in model.lower():
            payload["temperature"] = temperature
            payload["response_format"] = {"type": "json_object"}

        resp = await self._client.post(base_url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        msg = body["choices"][0]["message"]
        text = msg.get("content") or ""
        u = body.get("usage", {})
        usage = {
            "prompt_tokens": int(u.get("prompt_tokens", 0)),
            "completion_tokens": int(u.get("completion_tokens", 0)),
            "total_tokens": int(u.get("total_tokens", 0)),
        }
        return text, usage


llm_client = UnifiedLLMClient()
