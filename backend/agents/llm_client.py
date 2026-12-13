"""Unified async LLM client supporting Google Gemini (native Vision), DeepSeek, and OpenRouter."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from backend.agents.prompts import strip_chart_claims
from backend.agents.schemas import TechnicalReportSchema
from backend.config import AgentModelRoute, LLMConfig

logger = logging.getLogger(__name__)


def _default_budget_path() -> Path:
    env = os.environ.get("LLM_TOKEN_BUDGET_PATH", "").strip()
    if env:
        return Path(env)
    # <repo>/data/token_budget.json (data/ is gitignored). File-based on purpose:
    # database.py is owned elsewhere, and this must survive process restarts so a
    # restart cannot reset the daily budget (P1).
    return Path(__file__).resolve().parents[2] / "data" / "token_budget.json"


class DailyTokenBudgetStore:
    """Persistent (JSON file) daily token accounting for ALL LLM callers.

    Every successful call_json() records usage here -- committee agents,
    Position Guardian and Review Coach alike -- so guardian/review spend can no
    longer bypass the daily budget. Accounting is by UTC date, matching the
    engine's previous in-memory counter (which reset on restart and only
    counted committee calls). A corrupt/unreadable store is fail-closed:
    load/record raise LLMCallError instead of silently resetting to zero.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else _default_budget_path()
        self._lock = threading.Lock()

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load_locked(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"date_utc": self._today(), "total_tokens": 0, "prompt_tokens": 0,
                    "completion_tokens": 0, "calls": 0, "by_role": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("budget file is not a JSON object")
        except Exception as exc:
            logger.error("TOKEN BUDGET STORE CORRUPT at %s: %s -- failing closed, refusing LLM calls", self.path, exc)
            raise LLMCallError(f"Token 预算账本损坏 ({self.path}): {exc}，fail-closed 拒绝 LLM 调用，请人工检查后删除/修复该文件") from exc
        if data.get("date_utc") != self._today():
            return {"date_utc": self._today(), "total_tokens": 0, "prompt_tokens": 0,
                    "completion_tokens": 0, "calls": 0, "by_role": {}}
        data.setdefault("by_role", {})
        return data

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._load_locked())

    def used_today(self) -> int:
        return int(self.snapshot().get("total_tokens") or 0)

    def check(self, daily_budget: int | None, role: str = "unknown") -> None:
        """Raise (fail-closed) if today's persisted usage already hit the budget."""
        if daily_budget is None or int(daily_budget) <= 0:
            return
        used = self.used_today()
        if used >= int(daily_budget):
            logger.error(
                "DAILY TOKEN BUDGET EXHAUSTED: used=%d budget=%d role=%s -- blocking LLM call",
                used, int(daily_budget), role,
            )
            raise LLMCallError(
                f"今日 LLM Token 消耗已达上限 ({used}/{int(daily_budget)})，fail-closed 熔断拒绝 {role} 调用"
            )

    def record(self, usage: dict[str, Any], role: str = "unknown") -> dict[str, Any]:
        total = int(usage.get("total_tokens") or 0)
        if total <= 0:
            total = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        with self._lock:
            data = self._load_locked()
            data["total_tokens"] = int(data.get("total_tokens") or 0) + total
            data["prompt_tokens"] = int(data.get("prompt_tokens") or 0) + int(usage.get("prompt_tokens") or 0)
            data["completion_tokens"] = int(data.get("completion_tokens") or 0) + int(usage.get("completion_tokens") or 0)
            data["calls"] = int(data.get("calls") or 0) + 1
            by_role = data.setdefault("by_role", {})
            by_role[role] = int(by_role.get(role) or 0) + total
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(self.path)  # atomic on same filesystem
            except Exception as exc:
                logger.error("TOKEN BUDGET PERSIST FAILED at %s: %s -- failing closed", self.path, exc)
                raise LLMCallError(f"Token 预算账本写入失败 ({self.path}): {exc}，fail-closed 拒绝本次 LLM 结果") from exc
            return dict(data)


class LLMCallError(RuntimeError):
    pass


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM output, handling markdown fences and leading text."""
    cleaned = (text or "").strip()
    if not cleaned:
        # Empty content is a parse failure, NOT a valid empty report: schema
        # defaults (tech NEUTRAL/50 blank, challenger EXTREME blank) must
        # never silently masquerade as a real verdict. Reasoning models
        # return empty content when max_tokens is consumed by reasoning.
        logger.error("LLM EMPTY OUTPUT: content blank (likely reasoning ate max_tokens / finish_reason=length)")
        return {"raw_text": "", "parse_error": True, "empty_output": True}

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


# Per-role output caps + call timeouts (committee latency budget).
# Unbounded generation was a main cause of >90s committee runs: reasoning
# models can emit thousands of tokens for a small JSON report. Caps are
# generous vs schema size; chief (reasoning) gets the largest budget.
ROLE_MAX_OUTPUT_TOKENS = {
    # Tech/challenger raised 1200->2000: reasoning models (deepseek-flash)
    # consumed the whole cap in reasoning_content and returned empty content,
    # which schema defaults turned into blank NEUTRAL/50 + blank EXTREME.
    "technical_vision": 2000,
    "derivatives_flow": 1200,
    "news_macro": 1200,
    "risk_challenger": 2000,
    "chief_trader": 2500,
}
ROLE_TIMEOUT_SECONDS = {
    "technical_vision": 35.0,
    "derivatives_flow": 30.0,
    "news_macro": 30.0,
    "risk_challenger": 35.0,
    "chief_trader": 55.0,
}
DEFAULT_MAX_OUTPUT_TOKENS = 1200
DEFAULT_CALL_TIMEOUT_SECONDS = 45.0


def _pro_primary_budget(remaining: float, per_call: float) -> float:
    """Reserve 12-18s for Flash if Pro can still have at least 24s."""
    reserve = min(18.0, remaining / 3) if remaining >= 36.0 else 0.0
    return max(0.0, min(per_call, remaining - reserve))


class UnifiedLLMClient:
    """Routes agent calls to Gemini, DeepSeek, or OpenRouter with multimodal K-line PNG support."""

    def __init__(self, budget_path: Path | str | None = None) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(150.0, connect=15.0))
        # Bound concurrent LLM calls (429/503 failover still applies per call).
        self._sem = asyncio.Semaphore(8)  # was 2: serialized the 11-call committee into ~6 waves
        self.token_budget = DailyTokenBudgetStore(budget_path)
        self._validated_fingerprint: str | None = None

    def daily_token_usage(self) -> dict[str, Any]:
        """Persisted today's usage (all roles). Engine should read this instead of
        its old in-memory, committee-only, restart-reset counter."""
        return self.token_budget.snapshot()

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

        # Fail-closed: a route whose provider has no API key is INVALID, not
        # "skipped" -- otherwise a missing key silently switched provider/model.
        for role, rt in llm_cfg.routes.items():
            if rt.provider not in ("gemini", "deepseek", "openrouter"):
                invalid.append(f"{role}: 未知 provider {rt.provider}/{rt.model}")
            elif not self.has_key_for(llm_cfg, rt.provider):
                invalid.append(f"{role}: {rt.provider}/{rt.model} 缺少 {rt.provider.upper()} API Key")

        if self.has_key_for(llm_cfg, "gemini"):
            avail = set()
            params = {"key": llm_cfg.gemini_api_key.strip()}
            for _ in range(100):
                resp = await self._client.get("https://generativelanguage.googleapis.com/v1beta/models", params=params)
                if resp.status_code != 200:
                    raise LLMCallError(f"Gemini 模型列表校验失败 (HTTP {resp.status_code})")
                page = resp.json()
                avail.update(str(m["name"]).removeprefix("models/") for m in page.get("models", []) if m.get("name"))
                if not page.get("nextPageToken"):
                    break
                params = dict(params, pageToken=page["nextPageToken"])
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

        if self.has_key_for(llm_cfg, "openrouter"):
            resp = await self._client.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {llm_cfg.openrouter_api_key.strip()}"},
            )
            if resp.status_code != 200:
                raise LLMCallError(f"OpenRouter 模型列表校验失败 (HTTP {resp.status_code}): {resp.text[:200]}")
            avail = {str(m.get("id", "")) for m in (resp.json().get("data") or []) if m.get("id")}
            checked["openrouter"] = sorted(avail)
            for role, rt in llm_cfg.routes.items():
                if rt.provider == "openrouter" and rt.model not in avail:
                    invalid.append(f"{role}: openrouter/{rt.model}")

        if invalid:
            avail_hint = "; ".join(
                f"{prov} 可用模型: {', '.join(models[:12])}"
                for prov, models in checked.items()
            )
            raise LLMCallError(
                "模型配置校验失败（模型名不存在/缺 API Key/未知 provider），拒绝静默切换 provider 或模型: "
                + ", ".join(invalid)
                + (f"；{avail_hint}" if avail_hint else "")
            )
        return {"ok": True, "checked_providers": list(checked.keys())}

    def _config_fingerprint(self, llm_cfg: LLMConfig) -> str:
        routes = sorted((role, rt.provider, rt.model) for role, rt in llm_cfg.routes.items())
        key_hash = hashlib.sha256(
            "|".join([llm_cfg.gemini_api_key, llm_cfg.deepseek_api_key, llm_cfg.openrouter_api_key]).encode()
        ).hexdigest()
        return hashlib.sha256(repr((routes, key_hash)).encode()).hexdigest()

    async def ensure_models_validated(self, llm_cfg: LLMConfig) -> dict[str, Any]:
        """Run validate_configured_models() once per distinct config (cached on success).

        Wired from TradingCommittee.convene() startup (non-demo). Failure is logged
        loudly and re-raised -- never cached, never silently worked around.
        Hook for engine owner: also call this once at engine startup so guardian/
        review paths are covered before the first committee run.
        """
        fp = self._config_fingerprint(llm_cfg)
        if self._validated_fingerprint == fp:
            return {"ok": True, "cached": True}
        try:
            result = await self.validate_configured_models(llm_cfg)
        except Exception as exc:
            logger.error("MODEL VALIDATION FAILED -- blocking LLM trading until config is fixed: %s", exc)
            raise
        self._validated_fingerprint = fp
        logger.info("Configured LLM models validated: %s", result)
        return result

    async def call_json(
        self,
        llm_cfg: LLMConfig,
        route: AgentModelRoute,
        system_prompt: str,
        user_prompt: str,
        image_b64: str | None = None,
        response_schema: Any | None = None,
        role: str = "unknown",
        daily_token_budget: int | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        committee_deadline: float | None = None,
        on_attempt: Callable[[str, str, float], None] | None = None,
        expected_symbol: str | None = None,
    ) -> dict[str, Any]:
        """Invoke configured LLM provider with 429/503/timeout failover, schema validation & vision-downgrade annotation.

        Fail-closed rules (P1):
        - Missing API key for the CONFIGURED provider raises; we never silently
          switch provider/model (the old auto-fallback + legacy fictional-model
          migration are removed -- fix the config, validate_configured_models
          will tell you exactly what is wrong).
        - Daily token budget is checked against the PERSISTED store before the
          call and usage is recorded after it, for every role (committee,
          guardian, review coach).
        Transient 429/503/timeout failover to a backup model remains, and is
        logged + reported via provider/model in the result (not silent).
        """
        provider = route.provider
        model = route.model
        eff_max_tokens = max_output_tokens or ROLE_MAX_OUTPUT_TOKENS.get(role, DEFAULT_MAX_OUTPUT_TOKENS)
        eff_timeout = timeout_seconds or ROLE_TIMEOUT_SECONDS.get(role, DEFAULT_CALL_TIMEOUT_SECONDS)
        chief_mode = llm_cfg.chief_speed_for(route) if role == "chief_trader" else "default"
        technical = role == "technical_vision" and response_schema is TechnicalReportSchema

        def validate_output(raw: str, finish: str | None) -> tuple[dict[str, Any], str]:
            try:
                if technical:
                    return TechnicalReportSchema.read_report(raw, expected_symbol, finish), ""
                obj = extract_json_object(raw)
                if response_schema is None:
                    return obj, ""
                if obj.get("parse_error"):
                    return {}, "JSON parse_error: output was not valid JSON"
                return response_schema.model_validate(obj).model_dump(), ""
            except ValueError as exc:
                return {}, str(exc)[:240]

        if provider not in ("gemini", "deepseek", "openrouter"):
            raise LLMCallError(f"未知 LLM provider: {provider}/{model}（role={role}），拒绝调用")
        if not self.has_key_for(llm_cfg, provider):
            logger.error(
                "MISSING API KEY for configured provider %s/%s (role=%s) -- refusing silent provider/model switch",
                provider, model, role,
            )
            raise LLMCallError(
                f"未配置 {provider.upper()} API Key（role={role} 配置为 {provider}/{model}），"
                "拒绝静默切换到其他 provider/模型；请在「模型与系统设置」中填写该 provider 的 Key 或改路由配置"
                "（或运行免 Key 演示演练）。"
            )

        # Budget pre-check against persisted usage (covers guardian/review too).
        self.token_budget.check(daily_token_budget, role=role)

        use_image = image_b64 if llm_cfg.vision_enabled else None
        image_dropped = bool(image_b64) and use_image is None
        t0 = time.perf_counter()

        # Cross-provider failover chain using ONLY verified official model IDs (triggered only on 429/503/timeout)
        candidate_targets: list[tuple[str, str]] = [(provider, model)]
        if provider == "gemini":
            for alt in ("gemini-2.5-flash-lite", "gemini-2.5-flash"):
                if alt != model:
                    candidate_targets.append(("gemini", alt))
            if self.has_key_for(llm_cfg, "deepseek"):
                ds_model = "deepseek-v4-pro" if "pro" in model else "deepseek-flash"
                candidate_targets.append(("deepseek", ds_model))
                if ds_model != "deepseek-flash":
                    candidate_targets.append(("deepseek", "deepseek-flash"))
            if self.has_key_for(llm_cfg, "openrouter"):
                candidate_targets.append(("openrouter", "google/gemini-2.5-flash"))
        elif provider == "deepseek":
            if model != "deepseek-flash":
                candidate_targets.append(("deepseek", "deepseek-flash"))
            if self.has_key_for(llm_cfg, "gemini"):
                candidate_targets.append(("gemini", "gemini-2.5-flash-lite"))
                candidate_targets.append(("gemini", "gemini-2.5-flash"))
            if self.has_key_for(llm_cfg, "openrouter"):
                candidate_targets.append(("openrouter", "deepseek/deepseek-chat-v3-0324"))
        elif provider == "openrouter":
            if self.has_key_for(llm_cfg, "gemini"):
                candidate_targets.append(("gemini", "gemini-2.5-flash-lite"))
            if self.has_key_for(llm_cfg, "deepseek"):
                candidate_targets.append(("deepseek", "deepseek-flash"))

        response_models = {}
        async def _invoke_once(cur_provider: str, cur_model: str, prompt_text: str, max_tokens: int | None = None) -> tuple[str, dict[str, Any], bool]:
            # Only a directly configured Flash vision analyst gets a DeepSeek
            # image. Never forward another provider's chart to a text fallback.
            ds_vision = (technical and provider == cur_provider == "deepseek"
                         and model == cur_model == "deepseek-flash")
            vision_degraded = image_dropped or (
                cur_provider == "deepseek" and use_image is not None and not ds_vision
            )
            if vision_degraded:
                eff_system, eff_prompt = strip_chart_claims(system_prompt, prompt_text)
                logger.warning(
                    "VISION DEGRADED role=%s provider=%s: chart dropped, no-chart prompt variant used",
                    role, cur_provider,
                )
            else:
                eff_system, eff_prompt = system_prompt, prompt_text
            if cur_provider == "gemini":
                raw_text, usage = await self._call_gemini(
                    api_key=llm_cfg.gemini_api_key.strip(),
                    model=cur_model,
                    system_prompt=eff_system,
                    user_prompt=eff_prompt,
                    temperature=route.temperature,
                    image_b64=use_image,
                    max_output_tokens=max_tokens or eff_max_tokens,
                )
            elif cur_provider == "deepseek":
                raw_text, usage = await self._call_openai_compat(
                    base_url="https://api.deepseek.com/chat/completions",
                    api_key=llm_cfg.deepseek_api_key.strip(),
                    model=cur_model,
                    system_prompt=eff_system,
                    user_prompt=eff_prompt,
                    temperature=route.temperature,
                    image_b64=use_image if ds_vision else None,
                    max_output_tokens=max_tokens or eff_max_tokens,
                    thinking_mode=("fast" if technical and cur_model in {"deepseek-flash", "deepseek-v4-pro"}
                                   else chief_mode),
                )
            elif cur_provider == "openrouter":
                raw_text, usage = await self._call_openai_compat(
                    base_url="https://openrouter.ai/api/v1/chat/completions",
                    api_key=llm_cfg.openrouter_api_key.strip(),
                    model=cur_model,
                    system_prompt=eff_system,
                    user_prompt=eff_prompt,
                    temperature=route.temperature,
                    image_b64=use_image,
                    max_output_tokens=max_tokens or eff_max_tokens,
                    extra_headers={
                        "HTTP-Referer": "https://github.com/binance-ai-quant",
                        "X-Title": "Binance AI Quant Multi-Agent",
                    },
                )
            else:
                raise LLMCallError(f"Unsupported provider: {cur_provider}")
            resolved = usage.pop("_resolved_model", None)
            if resolved:
                response_models[(cur_provider, cur_model)] = resolved
            return raw_text, usage, vision_degraded

        last_err_desc = "UnknownError"
        async with self._sem:
            # Account for analyst work, queueing and any retry on the same primary.
            # The enclosing committee timeout remains authoritative for all calls.
            pro_deadline = None
            if committee_deadline is not None and chief_mode != "default" and model == "deepseek-v4-pro":
                now = time.perf_counter()
                pro_deadline = now + _pro_primary_budget(committee_deadline - now, eff_timeout)

            for idx, (cur_provider, cur_model) in enumerate(candidate_targets):
                cutoff = pro_deadline if idx == 0 and pro_deadline is not None else committee_deadline

                def remaining_timeout() -> float:
                    if cutoff is None:
                        return eff_timeout
                    return max(0.0, min(eff_timeout, cutoff - time.perf_counter()))

                max_attempts = 2 if idx == 0 else 1
                for attempt in range(max_attempts):
                    timeout = remaining_timeout()
                    if timeout <= 0:
                        if committee_deadline is not None and time.perf_counter() >= committee_deadline:
                            raise asyncio.TimeoutError()
                        break
                    if on_attempt:
                        kind = "重试" if attempt else ("备用" if idx else "主模型")
                        on_attempt(f"{cur_provider}/{cur_model}", kind, timeout)
                    try:
                        raw_text, usage, vision_degraded = await asyncio.wait_for(
                            _invoke_once(cur_provider, cur_model, user_prompt), timeout=timeout
                        )
                        finish = usage.pop("_finish_reason", None)
                        parsed, val_err_msg = validate_output(raw_text, finish)
                        first_error = val_err_msg
                        budget_snapshot = None

                        # Retry a rejected answer once. Never splice partial reports together.
                        if response_schema is not None:
                            if val_err_msg:
                                if technical:
                                    # Persist the spent tokens even if the retry gets cancelled.
                                    budget_snapshot = self.token_budget.record(usage, role=role)
                                    self.token_budget.check(daily_token_budget, role=role)
                                    logger.warning("Technical report %s rejected (%s); requesting a fresh JSON object",
                                                   expected_symbol, val_err_msg)
                                retry_prompt = (
                                    f"{user_prompt}\n\n【格式纠错重试】你上一次输出未通过严格 JSON Schema 校验（{val_err_msg}），"
                                    "请严格按系统提示的合法 JSON 对象重新输出，不要夹带多余文字。"
                                )
                                if technical:
                                    retry_prompt += (
                                        f"\n请针对 {expected_symbol or '输入交易对'} 独立重写完整的 13 字段 JSON。"
                                        "每条描述只写一句，价格用数字，tech_score 用整数，不要代码块和解释。"
                                    )
                                try:
                                    retry_timeout = remaining_timeout()
                                    if on_attempt:
                                        on_attempt(f"{cur_provider}/{cur_model}", "格式纠错", retry_timeout)
                                    raw_retry, usage_retry, retry_vision_degraded = await asyncio.wait_for(
                                        _invoke_once(cur_provider, cur_model, retry_prompt, max_tokens=min(eff_max_tokens * 2, 4000)),
                                        timeout=retry_timeout,
                                    )
                                    vision_degraded = vision_degraded or retry_vision_degraded
                                    retry_finish = usage_retry.pop("_finish_reason", None)
                                    if technical:
                                        budget_snapshot = self.token_budget.record(usage_retry, role=role)
                                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                                        usage[k] = int(usage.get(k, 0)) + int(usage_retry.get(k, 0))
                                    parsed, val_err_msg = validate_output(raw_retry, retry_finish)
                                except LLMCallError:
                                    raise
                                except (asyncio.TimeoutError, httpx.TimeoutException):
                                    val_err_msg = "格式纠错请求超时"
                                except Exception as r_exc:
                                    val_err_msg = f"格式纠错请求失败 ({type(r_exc).__name__})"

                            if val_err_msg:
                                # Never expose a synthetic NEUTRAL/50 or placeholder prices
                                # to the other agents as if they were a technical report.
                                fallback_obj = ({"symbol": expected_symbol or "", "summary": ""}
                                                if technical else response_schema().model_dump())
                                fallback_obj["parse_error"] = True
                                fallback_obj["degraded"] = True
                                fallback_obj["validation_error"] = val_err_msg
                                if "summary" in fallback_obj:
                                    fallback_obj["summary"] = f"模型输出解析失败，已安全降级为无报告 ({val_err_msg[:80]})"
                                if "top_threats" in fallback_obj and not fallback_obj["top_threats"]:
                                    fallback_obj["top_threats"] = [f"挑刺员输出解析失败，fail-closed 默认 EXTREME（非真实评级）: {val_err_msg[:80]}"]
                                if "recommended_caution" in fallback_obj and not fallback_obj["recommended_caution"]:
                                    fallback_obj["recommended_caution"] = "解析失败降级：本轮禁止开仓，请查日志 LLM EMPTY/TRUNCATED/DEGRADED"
                                if "reasoning" in fallback_obj:
                                    fallback_obj["reasoning"] = f"模型输出解析失败，fail-closed 强制观望 HOLD ({val_err_msg[:80]})"
                                if "market_pulse" in fallback_obj:  # guardian: no decisions = no action
                                    fallback_obj["market_pulse"] = f"模型输出解析失败，fail-closed 全部 HOLD ({val_err_msg[:80]})"
                                    fallback_obj["decisions"] = []
                                if "actionable_rule" in fallback_obj:  # review coach: never inject a rule
                                    fallback_obj["actionable_rule"] = ""
                                # Schema defaults are already fail-closed vetoes
                                # (challenger=EXTREME, news=HIGH_RISK, chief=HOLD).
                                logger.error(
                                    "LLM OUTPUT DEGRADED role=%s provider=%s/%s: %s -- fail-closed defaults applied",
                                    role, cur_provider, cur_model, val_err_msg[:160],
                                )
                                parsed = fallback_obj
                        elif parsed.get("parse_error"):
                            # No schema supplied: still flag degraded so callers
                            # cannot mistake garbage for a real verdict.
                            parsed["degraded"] = True
                            logger.error("LLM OUTPUT PARSE_ERROR (no schema) role=%s provider=%s/%s", role, cur_provider, cur_model)

                        if idx > 0:
                            logger.info(
                                "Failover succeeded: %s/%s stepped in for %s/%s",
                                cur_provider,
                                cur_model,
                                provider,
                                model,
                            )
                        # Persist token usage for EVERY role (incl. guardian/review
                        # and degraded outputs -- tokens were spent either way).
                        if budget_snapshot is None:
                            budget_snapshot = self.token_budget.record(usage, role=role)
                        latency_ms = int((time.perf_counter() - t0) * 1000)
                        return {
                            "data": parsed,
                            "usage": usage,
                            "latency_ms": latency_ms,
                            "provider": cur_provider,
                            "model": cur_model,
                            "resolved_model": response_models.get((cur_provider, cur_model)),
                            "vision_degraded": vision_degraded,
                            "image_sent": bool(use_image) and not vision_degraded,
                            "technical_retry_reason": first_error if technical else "",
                            "role": role,
                            "daily_token_usage": budget_snapshot,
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
                        # Budget-ledger failures are fail-closed, not failover-able.
                        if isinstance(exc, LLMCallError) and ("预算" in err_desc or "Token 消耗已达上限" in err_desc):
                            raise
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
                            await asyncio.sleep(min(2.0, remaining_timeout()))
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
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> tuple[str, dict[str, Any]]:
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
                "maxOutputTokens": max_output_tokens,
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
        usage["_finish_reason"] = candidates[0].get("finishReason")
        if body.get("modelVersion"):
            usage["_resolved_model"] = body["modelVersion"]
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
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        thinking_mode: str = "default",
    ) -> tuple[str, dict[str, Any]]:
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
            "max_tokens": max_output_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if "reasoner" not in model.lower():
            payload["temperature"] = temperature
            payload["response_format"] = {"type": "json_object"}
        if thinking_mode == "balanced":
            payload.pop("temperature", None)
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = "low"
        elif thinking_mode == "fast":
            payload["thinking"] = {"type": "disabled"}

        resp = await self._client.post(base_url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        choice = body["choices"][0]
        msg = choice["message"]
        text = msg.get("content") or ""
        finish_reason = choice.get("finish_reason")
        if not text.strip() or finish_reason == "length":
            logger.error(
                "LLM TRUNCATED/EMPTY model=%s finish_reason=%s content_len=%d reasoning_len=%d max_tokens=%d",
                model,
                finish_reason,
                len(text),
                len(msg.get("reasoning_content") or ""),
                max_output_tokens,
            )
        u = body.get("usage", {})
        usage = {
            "prompt_tokens": int(u.get("prompt_tokens", 0)),
            "completion_tokens": int(u.get("completion_tokens", 0)),
            "total_tokens": int(u.get("total_tokens", 0)),
        }
        usage["_finish_reason"] = finish_reason
        if body.get("model"):
            usage["_resolved_model"] = body["model"]
        return text, usage


llm_client = UnifiedLLMClient()
