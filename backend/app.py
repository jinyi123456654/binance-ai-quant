"""FastAPI application serving the Web Dashboard, K-line chart snapshots, and Trading Engine API."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.agents.llm_client import LLMCallError
from backend.auth import (
    MIN_PASSWORD_LENGTH,
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    can_clear_password,
    create_session_token,
    hash_password,
    is_localhost_host,
    resolve_bind_host,
    verify_password,
    verify_session_token,
)
from backend.config import BASE_DIR, CHARTS_DIR, LLM_PROFILES, RISK_PRESETS, SYSTEM_PROFILES, config_manager
from backend.database import db
from backend.live_state import live_hub
from backend.trading.engine import engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

FRONTEND_DIR = BASE_DIR / "frontend"


def _resolve_and_store_bind_host() -> str:
    """Resolve the effective bind host once at startup and store it in app state.

    Mirrors scripts/start_server.py: requested host from BIND_HOST (default
    0.0.0.0), forced to 127.0.0.1 when no dashboard password is configured.
    BAQ_BIND_HOST, if set by the launcher, is the already-resolved host and
    wins. The stored value is what the password-clear guard enforces against;
    it is intentionally NOT recomputed per request (changing the password
    does not rebind the listening socket).
    """
    explicit = os.environ.get("BAQ_BIND_HOST", "").strip()
    if explicit:
        bind_host = explicit
    else:
        has_pw = bool(config_manager.settings.security.dashboard_password_hash)
        requested = os.environ.get("BIND_HOST", "").strip() or "0.0.0.0"
        bind_host = resolve_bind_host(has_pw, requested)
    app.state.bind_host = bind_host
    return bind_host


def _stored_bind_host() -> str:
    bind_host = getattr(app.state, "bind_host", None)
    if not bind_host:
        bind_host = _resolve_and_store_bind_host()
    return str(bind_host)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bind_host = _resolve_and_store_bind_host()
    logger.info("Dashboard bind host (resolved at startup): %s", bind_host)
    if not is_localhost_host(bind_host) and not config_manager.settings.security.dashboard_password_hash:
        logger.warning(
            "⚠️⚠️ SECURITY: 非本地绑定 (%s) 且未设置控制台密码！请立即设置 >=%d 位 DASHBOARD_PASSWORD 并重启。",
            bind_host,
            MIN_PASSWORD_LENGTH,
        )
    if not config_manager.settings.security.dashboard_password_hash:
        logger.warning(
            "SECURITY NOTICE: 未设置控制台访问密码，生产部署请务必在 .env 中设置 >=10 位 DASHBOARD_PASSWORD（默认仅允许本地 127.0.0.1 访问）。"
        )
    owner = not engine._started
    if owner:
        await engine.start()
    try:
        yield
    finally:
        if owner:
            await engine.stop()


app = FastAPI(
    title="Binance AI Quant — 多智能体永续合约量化交易系统",
    version="1.0.0",
    lifespan=lifespan,
)

_cors_env = os.environ.get("CORS_ALLOWED_ORIGINS", "").strip()
_cors_origins = (
    [o.strip() for o in _cors_env.split(",") if o.strip() and o.strip() != "*"]
    if _cors_env
    else ["http://127.0.0.1:8080", "http://localhost:8080"]
)
_resolve_and_store_bind_host()

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


def _is_authenticated_cookie(token: str | None) -> bool:
    sec = config_manager.settings.security
    if not sec.dashboard_password_hash:
        return True
    return verify_session_token(token, sec.auth_secret, sec.dashboard_password_hash)


PUBLIC_AUTH_PATHS = {"/", "/favicon.ico", "/api/health", "/api/auth/status", "/api/auth/login", "/api/auth/logout"}


@app.middleware("http")
async def auth_and_cache_middleware(request: Request, call_next):
    path = request.url.path
    if config_manager.settings.security.dashboard_password_hash:
        if path not in PUBLIC_AUTH_PATHS and not path.startswith("/static/"):
            token = request.cookies.get(SESSION_COOKIE_NAME)
            if not _is_authenticated_cookie(token):
                return JSONResponse(status_code=401, content={"detail": "请先输入控制台访问密码登录"})
    response = await call_next(request)
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


CHARTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/charts", StaticFiles(directory=str(CHARTS_DIR)), name="charts")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class CommitteeRunRequest(BaseModel):
    demo_mode: bool = False


class PauseRequest(BaseModel):
    paused: bool


class ResetPaperRequest(BaseModel):
    initial_balance: float = 10000.0


class LoginRequest(BaseModel):
    password: str


class PasswordUpdateRequest(BaseModel):
    new_password: str = ""
    current_password: str = ""


@app.get("/")
async def index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return {"status": "ok", "message": "Binance AI Quant API running"}
    return FileResponse(str(index_file))


@app.get("/api/health")
async def health():
    return {"status": "ok", "mode": config_manager.settings.trading.mode,
            "paused": config_manager.settings.trading.paused, "stream": engine.stream_state,
            "last_sync_at": engine.last_sync_at, "sync_error": engine.sync_error}


@app.get("/api/auth/status")
async def auth_status(request: Request) -> dict[str, Any]:
    enabled = bool(config_manager.settings.security.dashboard_password_hash)
    authed = _is_authenticated_cookie(request.cookies.get(SESSION_COOKIE_NAME))
    return {"password_enabled": enabled, "authenticated": authed}


_LOGIN_FAILURES: dict[str, list[float]] = {}
_LOGIN_MAX_ATTEMPTS = 8
_LOGIN_WINDOW_SEC = 300.0


def _client_ip(request: Request) -> str:
    direct_ip = request.client.host if request.client else "unknown"
    trusted_raw = os.environ.get("TRUSTED_PROXY_IPS", "").strip()
    if trusted_raw:
        trusted_set = {ip.strip() for ip in trusted_raw.split(",") if ip.strip()}
        if direct_ip in trusted_set:
            fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            if fwd:
                return fwd
    return direct_ip


def _is_https_request(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    trusted_raw = os.environ.get("TRUSTED_PROXY_IPS", "").strip()
    direct_ip = request.client.host if request.client else ""
    if trusted_raw and direct_ip in {ip.strip() for ip in trusted_raw.split(",") if ip.strip()}:
        return request.headers.get("x-forwarded-proto", "").lower() == "https"
    return False


@app.post("/api/auth/login")
async def auth_login(req: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
    import time as _time

    sec = config_manager.settings.security
    if not sec.dashboard_password_hash:
        return {"ok": True, "authenticated": True}
    ip = _client_ip(request)
    now = _time.time()
    recent = [ts for ts in _LOGIN_FAILURES.get(ip, []) if (now - ts) < _LOGIN_WINDOW_SEC]
    _LOGIN_FAILURES[ip] = recent
    if len(recent) >= _LOGIN_MAX_ATTEMPTS:
        wait_min = max(1, int((_LOGIN_WINDOW_SEC - (now - recent[0])) / 60) + 1)
        raise HTTPException(status_code=429, detail=f"密码错误次数过多，为防暴力破解已临时锁定 {wait_min} 分钟")
    if not verify_password(req.password, sec.dashboard_password_hash):
        recent.append(now)
        _LOGIN_FAILURES[ip] = recent
        rem = max(0, _LOGIN_MAX_ATTEMPTS - len(recent))
        raise HTTPException(status_code=401, detail=f"访问密码错误，请重新输入（剩余尝试次数 {rem}）")
    _LOGIN_FAILURES.pop(ip, None)
    token = create_session_token(sec.auth_secret, sec.dashboard_password_hash)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=_is_https_request(request),
        samesite="lax",
        max_age=SESSION_TTL_SECONDS,
    )
    return {"ok": True, "authenticated": True}


@app.post("/api/auth/logout")
async def auth_logout(response: Response) -> dict[str, Any]:
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"ok": True}


@app.post("/api/auth/password")
async def update_dashboard_password(req: PasswordUpdateRequest, request: Request, response: Response) -> dict[str, Any]:
    sec = config_manager.settings.security
    if sec.dashboard_password_hash:
        if not verify_password(req.current_password, sec.dashboard_password_hash):
            raise HTTPException(status_code=400, detail="当前原密码验证失败")
    new_pw = req.new_password.strip()
    if new_pw == "":
        bind_host = _stored_bind_host()
        if not can_clear_password(bind_host):
            raise HTTPException(
                status_code=403,
                detail=(
                    f"当前服务绑定在非本地地址 ({bind_host})，禁止通过 API 清除控制台密码"
                    "（清除后公网将无密码裸奔）。如确需关闭，请改绑 127.0.0.1 后重启再操作，"
                    "或直接设置一个新密码。"
                ),
            )
        config_manager.update({"security": {"dashboard_password_hash": ""}})
        response.delete_cookie(SESSION_COOKIE_NAME)
        await db.log_event("WARN", "SECURITY", "已关闭网页控制台访问密码锁")
        return {"ok": True, "password_enabled": False, "message": "已关闭控制台访问密码锁"}
    if len(new_pw) < MIN_PASSWORD_LENGTH:
        raise HTTPException(status_code=400, detail=f"新密码长度不能少于 {MIN_PASSWORD_LENGTH} 位")
    hashed = hash_password(new_pw)
    config_manager.update({"security": {"dashboard_password_hash": hashed}})
    token = create_session_token(config_manager.settings.security.auth_secret, hashed)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=_is_https_request(request),
        samesite="lax",
        max_age=SESSION_TTL_SECONDS,
    )
    await db.log_event("INFO", "SECURITY", "已开启/更新网页控制台访问密码锁")
    return {"ok": True, "password_enabled": True, "message": "控制台访问密码锁已生效！以后外网打开必须先验证密码。"}


@app.get("/api/live-status")
async def get_live_status() -> dict[str, Any]:
    return live_hub.snapshot()


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    if config_manager.settings.security.dashboard_password_hash:
        if not _is_authenticated_cookie(ws.cookies.get(SESSION_COOKIE_NAME)):
            await ws.close(code=4401)
            return
    await live_hub.connect(ws)
    try:
        while True:
            # Keep-alive listener; client pings or disconnects cleanly
            await ws.receive_text()
    except WebSocketDisconnect:
        live_hub.disconnect(ws)
    except Exception:
        live_hub.disconnect(ws)


@app.get("/api/dashboard")
async def get_dashboard() -> dict[str, Any]:
    mode = config_manager.settings.trading.mode
    account = await engine.get_account_summary()
    performance = await engine.get_performance_metrics()
    open_positions = await db.get_open_positions(mode)
    pending_orders = await db.get_pending_orders(mode)
    equity_curve = await db.get_equity_curve(mode, limit=240)
    latest_radar = await db.get_latest_radar_scan()
    events = await db.get_events(limit=30)
    sessions = await db.get_committee_sessions(limit=5)
    strategy_decay = await engine.get_strategy_decay_status(mode=mode)
    return {
        "account": account,
        "performance": performance,
        "open_positions": open_positions,
        "pending_orders": pending_orders,
        "equity_curve": equity_curve,
        "latest_radar": latest_radar,
        "events": events,
        "recent_sessions": sessions,
        "strategy_decay": strategy_decay,
        "settings": config_manager.get_public_dict(),
        "risk_presets": RISK_PRESETS,
        "llm_profiles": LLM_PROFILES,
        "data_source": getattr(engine.market, "last_source", None) or "unavailable",
        "live_status": live_hub.snapshot(),
    }


@app.get("/api/sessions")
async def get_sessions(limit: int = 30) -> dict[str, Any]:
    return {"sessions": await db.get_committee_sessions(limit=min(limit, 100))}


@app.get("/api/trades/history")
async def get_trade_history(limit: int = 100) -> dict[str, Any]:
    mode = config_manager.settings.trading.mode
    return {
        "closed_positions": await db.get_closed_positions(mode, limit=min(limit, 200)),
        "lessons": await db.get_recent_lessons(mode, limit=30),
    }


@app.get("/api/settings")
async def get_settings() -> dict[str, Any]:
    return {
        "settings": config_manager.get_public_dict(),
        "risk_presets": RISK_PRESETS,
        "llm_profiles": LLM_PROFILES,
    }


@app.post("/api/settings")
async def update_settings(patch: dict[str, Any]) -> dict[str, Any]:
    try:
        safe_patch = {k: v for k, v in patch.items() if k != "security"}
        async with engine._order_exec_lock:
            current = config_manager.settings.trading
            trading = safe_patch.get("trading") or {}
            switching = trading.get("mode", current.mode) != current.mode
            if current.mode != "paper":
                prefix = "binance_testnet_" if current.mode == "testnet" else "binance_api_"
                changed = any(k.startswith(prefix) and v != getattr(current, k, None)
                              and "****" not in str(v) and v != "__UNCHANGED__" for k, v in trading.items())
                disabling = current.mode == "live" and current.live_confirmed and not trading.get("live_confirmed", True)
                if switching or changed or disabling:
                    if not current.paused or await db.get_open_positions(current.mode) or await db.get_pending_orders(current.mode):
                        raise ValueError("请先暂停并核对当前账户的持仓和挂单，再切换交易模式或账户")
                    if await db.get_order_intents(current.mode, statuses=engine.binance_broker.RECOVERABLE_INTENT_STATUSES):
                        raise ValueError("尚有未结订单意图，请先完成对账")
            if switching:
                safe_patch["trading"] = dict(trading, paused=True)
            config_manager.update(safe_patch)
        if switching:
            await engine._startup_recovery()
        engine.sync_agent_models()
        engine.reschedule_jobs()
        await db.log_event("INFO", "CONFIG", "用户通过网页后台更新了系统配置（定时器已热重载）")
        return {"ok": True, "settings": config_manager.get_public_dict()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"配置更新失败: {exc}") from exc


class SystemProfileRequest(BaseModel):
    profile_id: str = "pro_high_rr_riskbased"


@app.post("/api/actions/apply-system-profile")
async def apply_system_profile(req: SystemProfileRequest) -> dict[str, Any]:
    if req.profile_id not in SYSTEM_PROFILES:
        raise HTTPException(status_code=400, detail=f"未知整套方案: {req.profile_id}")
    meta = SYSTEM_PROFILES[req.profile_id]
    config_manager.apply_system_profile(req.profile_id)
    engine.sync_agent_models()
    engine.reschedule_jobs()
    msg = f"已一键套用「{meta['name']}」：{meta['summary']}"
    await db.log_event("INFO", "CONFIG", msg)
    return {"ok": True, "profile_id": req.profile_id, "message": msg, "settings": config_manager.get_public_dict()}


@app.post("/api/actions/radar")
async def trigger_radar() -> dict[str, Any]:
    scan = await engine.run_radar_scan()
    return {"ok": True, "scan": scan}


@app.post("/api/actions/indicator-scan")
async def trigger_indicator_scan() -> dict[str, Any]:
    try:
        result = await engine.run_indicator_strategy_scan(force=True)
        return {"ok": True, "result": result}
    except Exception as exc:
        logger.exception("Manual indicator strategy scan failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"指标策略扫描失败: {exc}") from exc


@app.post("/api/actions/full-cycle")
async def trigger_full_cycle() -> dict[str, Any]:
    try:
        result = await engine.run_full_cycle()
        return {"ok": True, "result": result}
    except Exception as exc:
        logger.exception("Manual full cycle failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"全流程巡检失败: {exc}") from exc


@app.post("/api/actions/committee")
async def trigger_committee(req: CommitteeRunRequest) -> dict[str, Any]:
    if req.demo_mode and config_manager.settings.trading.mode != "paper":
        raise HTTPException(
            status_code=400,
            detail="实盘/币安模拟盘模式下已禁用「演示演练」，防止模拟信号触发真实交易所下单。",
        )
    try:
        result = await engine.run_committee_cycle(
            trigger_type="manual_demo" if req.demo_mode else "manual",
            demo_mode=req.demo_mode,
        )
        return {"ok": True, "result": result}
    except LLMCallError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Manual committee trigger failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"会诊执行失败: {exc}") from exc


@app.post("/api/actions/pause")
async def toggle_pause(req: PauseRequest) -> dict[str, Any]:
    config_manager.update({"trading": {"paused": req.paused}})
    await db.log_event("WARN" if req.paused else "INFO", "CONTROL", "交易系统已暂停自动开单" if req.paused else "交易系统已恢复自动运行")
    return {"ok": True, "paused": config_manager.settings.trading.paused}


@app.post("/api/actions/clear-halt")
async def clear_halt() -> dict[str, Any]:
    mode = config_manager.settings.trading.mode
    await db.update_account(mode, halted_reason=None, cooldown_until=None, consecutive_losses=0)
    await db.log_event("INFO", "RISK", f"已人工解除 {mode.upper()} 账户风控熔断与连亏冷静期")
    return {"ok": True}


@app.post("/api/actions/guard-positions")
async def trigger_position_guard() -> dict[str, Any]:
    try:
        res = await engine.run_position_guard(force=True)
        return {"ok": True, "result": res}
    except LLMCallError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Manual position guard error")
        raise HTTPException(status_code=500, detail=f"持仓 AI 体检异常: {exc}") from exc


@app.post("/api/actions/close-position/{position_id}")
async def close_single_position(position_id: int) -> dict[str, Any]:
    settings = config_manager.settings
    async with engine._order_exec_lock:
        pos = await db.get_position(position_id)
        if not pos or pos["status"] != "OPEN":
            raise HTTPException(status_code=404, detail="持仓不存在或已平仓")
        if pos["mode"] == "paper":
            prices = await engine.market.get_mark_prices([pos["symbol"]])
            px = prices.get(pos["symbol"]) or float(pos["mark_price"])
            res = await engine.paper_broker.close_position(settings, position_id, px, reason="网页后台手动平仓")
            engine.schedule_post_trade_review(position_id, res.get("lesson_id"))
        else:
            res = await engine.binance_broker.close_symbol_market(
                settings, pos["mode"], pos["symbol"], reason="网页后台手动平仓"
            )
            for pid, lid in zip(res.get("position_ids", []), res.get("lesson_ids", [])):
                engine.schedule_post_trade_review(pid, lid)
    await db.log_event("INFO", "MANUAL", res.get("summary", "手动平仓完成"))
    return {"ok": True, "result": res}


@app.post("/api/actions/cancel-order/{order_id}")
async def cancel_single_order(order_id: int) -> dict[str, Any]:
    settings = config_manager.settings
    order = await db.get_pending_order(order_id)
    if not order or order["status"] != "PENDING":
        raise HTTPException(status_code=404, detail="限价挂单不存在或已结束")
    if order["mode"] == "paper":
        res = await engine.paper_broker.cancel_pending_order(order_id)
    else:
        res = await engine.cancel_pending_order_locked(order)
    await db.log_event("INFO", "MANUAL", res.get("summary", f"已撤销限价挂单 #{order_id}"))
    return {"ok": True, "result": res}


@app.post("/api/actions/cleanup-orphan-orders")
async def cleanup_orphan_orders() -> dict[str, Any]:
    settings = config_manager.settings
    mode = settings.trading.mode
    if mode == "paper":
        return {"ok": True, "result": {"cleaned_count": 0, "summary": "当前为本地模拟盘，无需清理交易所残留挂单"}}
    try:
        res = await engine.cleanup_orphan_orders_locked()
        await db.log_event("INFO", "EXCHANGE", res["summary"])
        return {"ok": True, "result": res}
    except Exception as exc:
        logger.exception("Cleanup orphan orders failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"清理残留挂单失败: {exc}") from exc


@app.post("/api/actions/emergency-close-all")
async def emergency_close_all() -> dict[str, Any]:
    settings = config_manager.settings
    config_manager.update({"trading": {"paused": True}})
    mode = settings.trading.mode
    async with engine._order_exec_lock:
        if mode == "paper":
            open_pos = await db.get_open_positions("paper")
            prices = await engine.market.get_mark_prices([p["symbol"] for p in open_pos]) if open_pos else {}
            results = await engine.paper_broker.emergency_close_all(settings, prices)
        else:
            results = await engine.binance_broker.emergency_close_all(settings, mode)
    errors = [r for r in results if isinstance(r, dict) and r.get("error")]
    await db.log_event("WARN", "EMERGENCY", f"用户触发一键紧急全平并暂停交易（处理 {len(results)} 笔，失败 {len(errors)} 笔）")
    await engine.notify.send_alert(
        settings.notify,
        "紧急全平执行完成" if not errors else "紧急全平部分失败，请人工处理",
        [f"模式: `{mode.upper()}`", f"已处理持仓/挂单: `{len(results)} 笔`", f"失败: `{len(errors)} 笔`"]
        + [f"失败 {e.get('symbol')}: {e.get('error')}" for e in errors[:5]]
        + ["自动交易已切换为暂停状态。"],
        color="red",
    )
    return {"ok": not errors, "closed": results, "errors": errors,
            "confirmed": sum(bool(r.get("closed_qty")) or r.get("status") == "closed" for r in results if not r.get("error")),
            "cancelled": sum(bool(r.get("cancelled_pending_order_id") or r.get("cancelled_entry_order_id")
                                  or r.get("type") == "cancelled_order") for r in results if not r.get("error"))}


@app.post("/api/actions/reset-paper")
async def reset_paper(req: ResetPaperRequest) -> dict[str, Any]:
    if req.initial_balance < 100:
        raise HTTPException(status_code=400, detail="初始模拟资金不得低于 100 USDT")
    config_manager.update({"trading": {"initial_paper_balance": req.initial_balance}})
    await db.reset_paper_account(req.initial_balance)
    await db.log_event("INFO", "PAPER", f"模拟盘账户已重置，初始资金 ${req.initial_balance:,.2f}")
    return {"ok": True}


@app.post("/api/actions/test-notify")
async def test_notify() -> dict[str, Any]:
    res = await engine.notify.send_alert(
        config_manager.settings.notify,
        "通知通道联调成功",
        [
            "你的 **Binance AI Quant** 量化交易系统通知已连通！",
            f"当前运行模式: `{config_manager.settings.trading.mode.upper()}`",
            f"当前风控档位: `{config_manager.settings.risk.preset}`（单笔风险 {config_manager.settings.risk.risk_per_trade_pct}% / 最高 {config_manager.settings.risk.max_leverage:.0f}x 杠杆）",
        ],
        color="green",
    )
    return {"ok": True, "result": res}


@app.post("/api/actions/test-binance")
async def test_binance() -> dict[str, Any]:
    settings = config_manager.settings
    mode = settings.trading.mode
    if mode == "paper":
        return {
            "ok": True,
            "result": {
                "message": "当前处于「本地模拟盘 Paper」模式，无需币安 API Key。请先选择「币安官方模拟交易」或「实盘 Live」并保存 API Key 后再测试连通性。",
            },
        }
    try:
        res = await engine.binance_broker.test_connection(settings, mode)
        await db.log_event("INFO", "EXCHANGE", res["message"])
        return {"ok": True, "result": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"币安接口连通失败: {exc}") from exc

