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
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(150.0, connect=15.0))
        # Throttle concurrent LLM calls to avoid triggering Google AI Studio 503/429 burst spikes
        self._sem = asyncio.Semaphore(2)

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

    async def validate_configured_models(self, llm_cfg: LLMConfig) -> dict[str, Any]:
        """Verify configured provider model IDs against live provider model lists; fail-closed on missing IDs."""
        checked: dict[str, list[str]] = {}
        invalid: list[str] = []

        if self.has_key_for(llm_cfg, "gemini"):
            resp = await self._client.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": llm_cfg.gemini_api_key.strip()},
            )
            if resp.status_code != 200:
                raise LLMCallError(f"Gemini 模型列表校验失败 (HTTP {resp.status_code}): {resp.text[:200]}")
            avail = {
                str(m.get("name", "")).replace("models/", "")
                for m in (resp.json().get("models") or [])
                if m.get("name")
            }
            checked["gemini"] = sorted(avail)
            for role, rt in llm_cfg.routes.items():
                if rt.provider == "gemini" and rt.model not in avail:
                    invalid.append(f"{role}: gemini/{rt.model}")

        if self.has_key_for(llm_cfg, "deepseek"):
            resp = await self._client.get(
                "https://api.deepseek.com/models",
                headers={"Authorization": f"Bearer {llm_cfg.deepseek_api_key.strip()}"},
            )
            if resp.status_code != 200:
                raise LLMCallError(f"DeepSeek 模型列表校验失败 (HTTP {resp.status_code}): {resp.text[:200]}")
            avail = {str(m.get("id", "")) for m in (resp.json().get("data") or []) if m.get("id")}
            checked["deepseek"] = sorted(avail)
            for role, rt in llm_cfg.routes.items():
                if rt.provider == "deepseek" and rt.model not in avail:
                    invalid.append(f"{role}: deepseek/{rt.model}")

        if invalid:
            raise LLMCallError(f"配置的模型名在官方接口中不存在，拒绝使用幻觉模型名: {', '.join(invalid)}")
        return {"ok": True, "checked_providers": list(checked.keys())}

    async def call_json(
        self,
        llm_cfg: LLMConfig,
        route: AgentModelRoute,
        system_prompt: str,
        user_prompt: str,
        image_b64: str | None = None,
        response_schema: Any | None = None,
    ) -> dict[str, Any]:
        """Invoke configured LLM provider with 429/503/timeout failover, schema validation & vision-downgrade annotation."""
        provider = route.provider
        model = route.model

        # Auto-migrate legacy unverified/fictional IDs to verified official Gemini 2.5 models
        legacy_gemini_map = {
            "gemini-2.0-flash": "gemini-2.5-flash-lite",
            "gemini-3.5-flash-lite": "gemini-2.5-flash-lite",
            "gemini-3.6-flash": "gemini-2.5-flash",
            "gemini-3.1-flash-lite": "gemini-2.5-flash-lite",
            "gemini-3.8-flash": "gemini-2.5-flash",
            "gemini-4-hydrogen": "gemini-2.5-flash",
        }
        if provider == "gemini" and model in legacy_gemini_map:
            new_model = legacy_gemini_map[model]
            logger.info("Migrating unverified/legacy Gemini model %s -> %s", model, new_model)
            model = new_model

        # Automatic fallback if primary provider key isn't configured yet
        if not self.has_key_for(llm_cfg, provider):
            if provider != "gemini" and self.has_key_for(llm_cfg, "gemini"):
                logger.info("Provider %s key not configured; falling back to Gemini.", provider)
                provider = "gemini"
                model = "gemini-2.5-flash-lite"
            elif provider != "deepseek" and self.has_key_for(llm_cfg, "deepseek"):
                logger.info("Provider %s key not configured; falling back to DeepSeek.", provider)
                provider = "deepseek"
                model = "deepseek-chat"
            elif provider != "openrouter" and self.has_key_for(llm_cfg, "openrouter"):
                provider = "openrouter"
                model = "google/gemini-2.5-flash"
            else:
                raise LLMCallError(
                    f"未配置 {provider.upper()} API Key，请在网页后台「模型与系统设置」中填写 Gemini 或 DeepSeek API Key（或运行免 Key 演示演练）。"
                )

        use_image = image_b64 if llm_cfg.vision_enabled else None
        t0 = time.perf_counter()

        # Cross-provider failover chain using ONLY verified official model IDs (triggered only on 429/503/timeout)
        candidate_targets: list[tuple[str, str]] = [(provider, model)]
        if provider == "gemini":
            for alt in ("gemini-2.5-flash-lite", "gemini-2.5-flash"):
                if alt != model:
                    candidate_targets.append(("gemini", alt))
            if self.has_key_for(llm_cfg, "deepseek"):
                ds_model = "deepseek-reasoner" if "pro" in model else "deepseek-chat"
                candidate_targets.append(("deepseek", ds_model))
                if ds_model != "deepseek-chat":
                    candidate_targets.append(("deepseek", "deepseek-chat"))
            if self.has_key_for(llm_cfg, "openrouter"):
                candidate_targets.append(("openrouter", "google/gemini-2.5-flash"))
        elif provider == "deepseek":
            if model != "deepseek-chat":
                candidate_targets.append(("deepseek", "deepseek-chat"))
            if self.has_key_for(llm_cfg, "gemini"):
                candidate_targets.append(("gemini", "gemini-2.5-flash-lite"))
                candidate_targets.append(("gemini", "gemini-2.5-flash"))
            if self.has_key_for(llm_cfg, "openrouter"):
                candidate_targets.append(("openrouter", "deepseek/deepseek-chat-v3-0324"))
        elif provider == "openrouter":
            if self.has_key_for(llm_cfg, "gemini"):
                candidate_targets.append(("gemini", "gemini-2.5-flash-lite"))
            if self.has_key_for(llm_cfg, "deepseek"):
                candidate_targets.append(("deepseek", "deepseek-chat"))

        async def _invoke_once(cur_provider: str, cur_model: str, prompt_text: str) -> tuple[str, dict[str, int], bool]:
            vision_degraded = False
            eff_prompt = prompt_text
            if cur_provider == "gemini":
                raw_text, usage = await self._call_gemini(
                    api_key=llm_cfg.gemini_api_key.strip(),
                    model=cur_model,
                    system_prompt=system_prompt,
                    user_prompt=eff_prompt,
                    temperature=route.temperature,
                    image_b64=use_image,
                )
            elif cur_provider == "deepseek":
                if use_image is not None:
                    vision_degraded = True
                    eff_prompt = (
                        "【无图决策提示：视觉模型已降级为纯文本 DeepSeek，本次未附带 K 线图片，请仅依据结构化数值指标研判，禁止声称看到图片】\n"
                        + prompt_text
                    )
                raw_text, usage = await self._call_openai_compat(
                    base_url="https://api.deepseek.com/chat/completions",
                    api_key=llm_cfg.deepseek_api_key.strip(),
                    model=cur_model,
                    system_prompt=system_prompt,
                    user_prompt=eff_prompt,
                    temperature=route.temperature,
                    image_b64=None,
                )
            elif cur_provider == "openrouter":
                raw_text, usage = await self._call_openai_compat(
                    base_url="https://openrouter.ai/api/v1/chat/completions",
                    api_key=llm_cfg.openrouter_api_key.strip(),
                    model=cur_model,
                    system_prompt=system_prompt,
                    user_prompt=eff_prompt,
                    temperature=route.temperature,
                    image_b64=use_image,
                    extra_headers={
                        "HTTP-Referer": "https://github.com/binance-ai-quant",
                        "X-Title": "Binance AI Quant Multi-Agent",
                    },
                )
            else:
                raise LLMCallError(f"Unsupported provider: {cur_provider}")
            return raw_text, usage, vision_degraded

        last_err_desc = "UnknownError"
        async with self._sem:
            for idx, (cur_provider, cur_model) in enumerate(candidate_targets):
                max_attempts = 2 if idx == 0 else 1
                for attempt in range(max_attempts):
                    try:
                        raw_text, usage, vision_degraded = await _invoke_once(cur_provider, cur_model, user_prompt)
                        parsed = extract_json_object(raw_text)

                        # 4.6 Output Schema validation + 1 retry with error feedback -> fail-closed degradation
                        if response_schema is not None:
                            valid_ok = False
                            val_err_msg = ""
                            if not parsed.get("parse_error"):
                                try:
                                    parsed = response_schema.model_validate(parsed).model_dump()
                                    valid_ok = True
                                except Exception as v_exc:
                                    val_err_msg = str(v_exc)[:240]
                            else:
                                val_err_msg = "JSON parse_error: output was not valid JSON"

                            if not valid_ok:
                                retry_prompt = (
                                    f"{user_prompt}\n\n【格式纠错重试】你上一次输出未通过严格 JSON Schema 校验（{val_err_msg}），"
                                    "请严格按系统提示的合法 JSON 对象重新输出，不要夹带多余文字。"
                                )
                                try:
                                    raw_retry, usage_retry, _ = await _invoke_once(cur_provider, cur_model, retry_prompt)
                                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                                        usage[k] = int(usage.get(k, 0)) + int(usage_retry.get(k, 0))
                                    parsed_retry = extract_json_object(raw_retry)
                                    if not parsed_retry.get("parse_error"):
                                        parsed = response_schema.model_validate(parsed_retry).model_dump()
                                        valid_ok = True
                                except Exception as r_exc:
                                    val_err_msg = str(r_exc)[:240]

                            if not valid_ok:
                                # Fail-closed degraded report (defaults to HOLD / HIGH risk / no report)
                                fallback_obj = response_schema().model_dump()
                                fallback_obj["parse_error"] = True
                                fallback_obj["degraded"] = True
                                fallback_obj["validation_error"] = val_err_msg
                                if "summary" in fallback_obj:
                                    fallback_obj["summary"] = f"模型输出解析失败，已安全降级为无报告 ({val_err_msg[:80]})"
                                if "reasoning" in fallback_obj:
                                    fallback_obj["reasoning"] = f"模型输出解析失败，fail-closed 强制观望 HOLD ({val_err_msg[:80]})"
                                parsed = fallback_obj

                        if idx > 0:
                            logger.info(
                                "Failover succeeded: %s/%s stepped in for %s/%s",
                                cur_provider,
                                cur_model,
                                provider,
                                model,
                            )
                        latency_ms = int((time.perf_counter() - t0) * 1000)
                        return {
                            "data": parsed,
                            "usage": usage,
                            "latency_ms": latency_ms,
                            "provider": cur_provider,
                            "model": cur_model,
                            "vision_degraded": vision_degraded,
                        }
                    except Exception as exc:
                        err_text = str(exc).strip()
                        err_desc = f"{type(exc).__name__}: {err_text}" if err_text else type(exc).__name__
                        last_err_desc = err_desc
                        has_more_targets = idx < len(candidate_targets) - 1
                        # Failover ONLY on transient 429/503/5xx/timeout errors (NEVER treat 404 bad model as retryable!)
                        is_net_or_timeout = isinstance(
                            exc, (httpx.TimeoutException, httpx.TransportError, asyncio.TimeoutError)
                        )
                        is_404 = "404" in err_desc or "NOT_FOUND" in err_desc
                        if is_404:
                            raise LLMCallError(f"模型名不存在 (HTTP 404): {cur_provider}/{cur_model} — {err_desc[:180]}") from exc
                        is_transient = is_net_or_timeout or any(
                            code in err_desc
                            for code in ("503", "429", "500", "502", "504", "UNAVAILABLE", "overloaded", "RESOURCE_EXHAUSTED")
                        )
                        logger.warning(
                            "LLM error on %s/%s (attempt %d): %s — %s",
                            cur_provider,
                            cur_model,
                            attempt + 1,
                            err_desc[:180],
                            "switching to backup model" if has_more_targets else "no backups left",
                        )
                        if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError)) or not is_transient:
                            break
                        if attempt + 1 < max_attempts:
                            await asyncio.sleep(2.0)
                            continue

        raise LLMCallError(f"{provider}/{model} 及全部备用模型均调用失败: {last_err_desc}")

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
        # Gemini 3/4 reasoning models may emit internal thought parts with {"thought": true}; exclude them from JSON output
        non_thought = [p.get("text", "") for p in resp_parts if "text" in p and not p.get("thought")]
        text = "".join(non_thought) if non_thought else "".join(p.get("text", "") for p in resp_parts if "text" in p)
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
