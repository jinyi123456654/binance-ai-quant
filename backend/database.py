"""Async SQLite persistence layer for positions, orders, AI committee logs, lessons, and equity."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from backend.config import DB_FILE


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS account_state (
    mode TEXT PRIMARY KEY,
    wallet_balance REAL NOT NULL,
    initial_balance REAL NOT NULL,
    daily_start_equity REAL NOT NULL,
    daily_start_date TEXT NOT NULL,
    consecutive_losses INTEGER NOT NULL DEFAULT 0,
    cooldown_until TEXT,
    halted_reason TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    strategy TEXT NOT NULL,
    regime TEXT NOT NULL,
    status TEXT NOT NULL,
    entry_price REAL NOT NULL,
    mark_price REAL NOT NULL,
    peak_price REAL,
    quantity REAL NOT NULL,
    remaining_qty REAL NOT NULL,
    notional_usdt REAL NOT NULL,
    margin_usdt REAL NOT NULL,
    leverage REAL NOT NULL,
    stop_loss REAL NOT NULL,
    initial_stop_loss REAL NOT NULL,
    tp1_price REAL NOT NULL,
    tp2_price REAL NOT NULL,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    breakeven_moved INTEGER NOT NULL DEFAULT 0,
    realized_pnl REAL NOT NULL DEFAULT 0.0,
    unrealized_pnl REAL NOT NULL DEFAULT 0.0,
    fees_paid REAL NOT NULL DEFAULT 0.0,
    funding_paid REAL NOT NULL DEFAULT 0.0,
    risk_usdt REAL NOT NULL DEFAULT 0.0,
    rr_ratio REAL NOT NULL DEFAULT 0.0,
    decision_id INTEGER,
    exchange_order_id TEXT,
    exchange_sl_id TEXT,
    exchange_tp_id TEXT,
    exchange_tp2_id TEXT,
    settlement_status TEXT NOT NULL DEFAULT 'legacy',
    close_reason TEXT,
    opened_at TEXT NOT NULL,
    closed_at TEXT
);

CREATE TABLE IF NOT EXISTS pending_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    strategy TEXT NOT NULL,
    regime TEXT NOT NULL,
    order_type TEXT NOT NULL,
    status TEXT NOT NULL,
    limit_price REAL NOT NULL,
    quantity REAL NOT NULL,
    notional_usdt REAL NOT NULL,
    margin_usdt REAL NOT NULL,
    leverage REAL NOT NULL,
    stop_loss REAL NOT NULL,
    tp1_price REAL NOT NULL,
    tp2_price REAL NOT NULL,
    risk_usdt REAL NOT NULL,
    rr_ratio REAL NOT NULL,
    decision_id INTEGER,
    exchange_order_id TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS committee_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    trigger_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    candidate_symbols_json TEXT NOT NULL,
    chosen_symbol TEXT,
    market_regime TEXT,
    selected_strategy TEXT,
    action TEXT NOT NULL,
    confidence INTEGER NOT NULL DEFAULT 0,
    chart_paths_json TEXT NOT NULL,
    technical_reports_json TEXT NOT NULL,
    derivatives_reports_json TEXT NOT NULL,
    news_report_json TEXT NOT NULL,
    challenger_report_json TEXT NOT NULL,
    chief_decision_json TEXT NOT NULL,
    risk_passed INTEGER NOT NULL DEFAULT 0,
    risk_audit_json TEXT NOT NULL,
    execution_summary TEXT,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    models_used_json TEXT NOT NULL,
    token_usage_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trade_lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    position_id INTEGER,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    strategy TEXT NOT NULL,
    regime TEXT NOT NULL,
    pnl_usdt REAL NOT NULL,
    pnl_pct REAL NOT NULL,
    outcome TEXT NOT NULL,
    close_reason TEXT NOT NULL,
    lesson_summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS equity_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    wallet_balance REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    equity REAL NOT NULL,
    open_positions INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS radar_scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    universe_size INTEGER NOT NULL,
    btc_price REAL NOT NULL,
    btc_change_24h REAL NOT NULL,
    top_candidates_json TEXT NOT NULL,
    data_source TEXT NOT NULL DEFAULT 'unavailable',
    all_scores_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    level TEXT NOT NULL,
    category TEXT NOT NULL,
    message TEXT NOT NULL,
    meta_json TEXT
);

CREATE TABLE IF NOT EXISTS order_intents (
    client_order_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    exchange_order_id TEXT,
    error_msg TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_positions_open_unique
ON positions(mode, symbol) WHERE status = 'OPEN';
"""


class Database:
    """Async SQLite manager."""

    def __init__(self, db_path: Path = DB_FILE) -> None:
        self.db_path = db_path
        self._initialized = False

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA_SQL)
            cur = await db.execute("PRAGMA table_info(positions)")
            cols = {row[1] for row in await cur.fetchall()}
            if "peak_price" not in cols:
                await db.execute("ALTER TABLE positions ADD COLUMN peak_price REAL")
                await db.execute(
                    "UPDATE positions SET peak_price = COALESCE(mark_price, entry_price) WHERE peak_price IS NULL"
                )
            for field, spec in (("exchange_tp2_id", "TEXT"), ("settlement_status", "TEXT NOT NULL DEFAULT 'legacy'")):
                if field not in cols:
                    await db.execute(f"ALTER TABLE positions ADD COLUMN {field} {spec}")
            radar = await db.execute("PRAGMA table_info(radar_scans)")
            if "data_source" not in {row[1] for row in await radar.fetchall()}:
                await db.execute("ALTER TABLE radar_scans ADD COLUMN data_source TEXT NOT NULL DEFAULT 'unavailable'")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_intent_exchange ON order_intents(mode,symbol,exchange_order_id)")
            await db.commit()
        self._initialized = True

    async def _connect(self) -> aiosqlite.Connection:
        if not self._initialized:
            await self.init()
        conn = await aiosqlite.connect(self.db_path, timeout=30.0)
        await conn.execute("PRAGMA busy_timeout=30000;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        conn.row_factory = aiosqlite.Row
        return conn

    async def prune_old_records(
        self, keep_radar: int = 400, keep_events: int = 2000, keep_snapshots: int = 4000
    ) -> dict[str, int]:
        """Bound 24/7 SQLite growth on small cloud disks while preserving all trade & lesson history."""
        conn = await self._connect()
        removed = {"radar_scans": 0, "system_events": 0, "equity_snapshots": 0}
        try:
            for table, keep in (
                ("radar_scans", keep_radar),
                ("system_events", keep_events),
                ("equity_snapshots", keep_snapshots),
            ):
                cur = await conn.execute(
                    f"DELETE FROM {table} WHERE id NOT IN (SELECT id FROM {table} ORDER BY id DESC LIMIT ?)",
                    (keep,),
                )
                removed[table] = max(0, cur.rowcount or 0)
            await conn.commit()
            return removed
        finally:
            await conn.close()

    # ---- Account State ----
    async def ensure_account(self, mode: str, initial_balance: float) -> dict[str, Any]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        now = utc_now_iso()
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM account_state WHERE mode = ?", (mode,))
            row = await cur.fetchone()
            if row is None:
                await conn.execute(
                    """
                    INSERT INTO account_state
                    (mode, wallet_balance, initial_balance, daily_start_equity, daily_start_date, consecutive_losses, updated_at)
                    VALUES (?, ?, ?, ?, ?, 0, ?)
                    """,
                    (mode, initial_balance, initial_balance, initial_balance, today, now),
                )
                await conn.commit()
                cur = await conn.execute("SELECT * FROM account_state WHERE mode = ?", (mode,))
                row = await cur.fetchone()
            return dict(row)
        finally:
            await conn.close()

    async def update_account(self, mode: str, **fields: Any) -> dict[str, Any]:
        if not fields:
            return await self.ensure_account(mode, 10000.0)
        fields["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [mode]
        conn = await self._connect()
        try:
            await conn.execute(f"UPDATE account_state SET {cols} WHERE mode = ?", vals)
            await conn.commit()
            cur = await conn.execute("SELECT * FROM account_state WHERE mode = ?", (mode,))
            row = await cur.fetchone()
            return dict(row)
        finally:
            await conn.close()

    async def reset_paper_account(self, initial_balance: float) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        now = utc_now_iso()
        conn = await self._connect()
        try:
            await conn.execute("DELETE FROM positions WHERE mode = 'paper'")
            await conn.execute("DELETE FROM pending_orders WHERE mode = 'paper'")
            await conn.execute("DELETE FROM equity_snapshots WHERE mode = 'paper'")
            await conn.execute("DELETE FROM trade_lessons WHERE mode = 'paper'")
            await conn.execute(
                """
                INSERT INTO account_state
                (mode, wallet_balance, initial_balance, daily_start_equity, daily_start_date, consecutive_losses, cooldown_until, halted_reason, updated_at)
                VALUES ('paper', ?, ?, ?, ?, 0, NULL, NULL, ?)
                ON CONFLICT(mode) DO UPDATE SET
                    wallet_balance = excluded.wallet_balance,
                    initial_balance = excluded.initial_balance,
                    daily_start_equity = excluded.daily_start_equity,
                    daily_start_date = excluded.daily_start_date,
                    consecutive_losses = 0,
                    cooldown_until = NULL,
                    halted_reason = NULL,
                    updated_at = excluded.updated_at
                """,
                (initial_balance, initial_balance, initial_balance, today, now),
            )
            await conn.execute(
                """
                INSERT INTO equity_snapshots (mode, timestamp, wallet_balance, unrealized_pnl, equity, open_positions)
                VALUES ('paper', ?, ?, 0.0, ?, 0)
                """,
                (now, initial_balance, initial_balance),
            )
            await conn.commit()
        finally:
            await conn.close()

    # ---- Positions ----
    async def create_position(self, data: dict[str, Any]) -> int:
        payload = dict(data)
        if payload.get("peak_price") is None and "entry_price" in payload:
            payload["peak_price"] = payload["entry_price"]
        cols = ", ".join(payload.keys())
        placeholders = ", ".join("?" for _ in payload)
        conn = await self._connect()
        try:
            cur = await conn.execute(
                f"INSERT INTO positions ({cols}) VALUES ({placeholders})",
                list(payload.values()),
            )
            # Commit protection, promotion of a resting entry and its intent together.
            if payload.get("exchange_order_id") and payload.get("exchange_sl_id"):
                keys = (utc_now_iso(), payload["mode"], payload["symbol"], str(payload["exchange_order_id"]))
                await conn.execute(
                    "UPDATE pending_orders SET status='FILLED', updated_at=? "
                    "WHERE mode=? AND symbol=? AND exchange_order_id=? AND status='PENDING'", keys)
                await conn.execute(
                    "UPDATE order_intents SET status='FILLED_PROTECTED', updated_at=? "
                    "WHERE mode=? AND symbol=? AND exchange_order_id=? "
                    "AND status IN ('PENDING_LIMIT','FILLED_ATTACHING_SL')", keys)
            await conn.commit()
            return int(cur.lastrowid)
        finally:
            await conn.close()

    async def update_position(self, position_id: int, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [position_id]
        conn = await self._connect()
        try:
            await conn.execute(f"UPDATE positions SET {cols} WHERE id = ?", vals)
            await conn.commit()
        finally:
            await conn.close()

    async def get_open_positions(self, mode: str) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM positions WHERE mode = ? AND status = 'OPEN' ORDER BY opened_at DESC",
                (mode,),
            )
            return [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()

    async def get_position(self, position_id: int) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM positions WHERE id = ?", (position_id,))
            row = await cur.fetchone()
            return dict(row) if row else None
        finally:
            await conn.close()

    async def get_closed_positions(self, mode: str, limit: int = 100) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM positions WHERE mode = ? AND status = 'CLOSED' ORDER BY closed_at DESC LIMIT ?",
                (mode, limit),
            )
            return [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()

    async def get_recent_symbol_loss(
        self, mode: str, symbol: str, within_hours: float
    ) -> dict[str, Any] | None:
        """Check whether a symbol suffered a true losing stop-out within the last N hours."""
        if within_hours <= 0:
            return None
        conn = await self._connect()
        try:
            cur = await conn.execute(
                """
                SELECT * FROM positions
                WHERE mode = ? AND symbol = ? AND status = 'CLOSED'
                  AND (realized_pnl - funding_paid) < -0.2
                  AND breakeven_moved = 0
                ORDER BY closed_at DESC LIMIT 1
                """,
                (mode, symbol),
            )
            row = await cur.fetchone()
            if not row:
                return None
            rec = dict(row)
            closed_at = rec.get("closed_at")
            if not closed_at:
                return None
            try:
                closed_dt = datetime.fromisoformat(closed_at)
                if closed_dt.tzinfo is None:
                    closed_dt = closed_dt.replace(tzinfo=timezone.utc)
                elapsed_h = (datetime.now(timezone.utc) - closed_dt).total_seconds() / 3600.0
                if elapsed_h < within_hours:
                    rem_min = max(1, int(round((within_hours - elapsed_h) * 60.0)))
                    return {
                        "active": True,
                        "remaining_minutes": rem_min,
                        "last_pnl": round(float(rec["realized_pnl"]) - float(rec["funding_paid"]), 2),
                        "closed_at": closed_at,
                    }
            except Exception:
                return None
            return None
        finally:
            await conn.close()

    # ---- Pending Orders ----
    async def create_pending_order(self, data: dict[str, Any]) -> int:
        cols = ", ".join(data.keys())
        placeholders = ", ".join("?" for _ in data)
        conn = await self._connect()
        try:
            cur = await conn.execute(
                f"INSERT INTO pending_orders ({cols}) VALUES ({placeholders})",
                list(data.values()),
            )
            await conn.commit()
            return int(cur.lastrowid)
        finally:
            await conn.close()

    async def get_pending_orders(self, mode: str) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM pending_orders WHERE mode = ? AND status = 'PENDING' ORDER BY created_at DESC",
                (mode,),
            )
            return [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()

    async def get_pending_order(self, order_id: int) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM pending_orders WHERE id = ?", (order_id,))
            row = await cur.fetchone()
            return dict(row) if row else None
        finally:
            await conn.close()

    async def flag_cancel_unknown(self, mode: str, symbol: str, exchange_id: str) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                """UPDATE order_intents SET status='CANCEL_UNKNOWN', updated_at=?
                   WHERE mode=? AND symbol=? AND exchange_order_id=? AND status='PENDING_LIMIT'""",
                (utc_now_iso(), mode, symbol, str(exchange_id)))
            await conn.commit()
        finally:
            await conn.close()

    async def update_pending_order(self, order_id: int, **fields: Any) -> None:
        fields["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [order_id]
        conn = await self._connect()
        try:
            await conn.execute(f"UPDATE pending_orders SET {cols} WHERE id = ?", vals)
            if fields.get("status") in ("CANCELLED", "EXPIRED"):
                await conn.execute(
                    """UPDATE order_intents SET status='FAILED', updated_at=?, error_msg=?
                       WHERE status='PENDING_LIMIT' AND (mode, symbol, exchange_order_id) IN
                       (SELECT mode,symbol,exchange_order_id FROM pending_orders WHERE id=?)""",
                    (utc_now_iso(), fields["status"], order_id))
            await conn.commit()
        finally:
            await conn.close()

    # ---- Committee Sessions ----
    async def save_committee_session(self, data: dict[str, Any]) -> int:
        payload = {
            "mode": data["mode"],
            "trigger_type": data["trigger_type"],
            "created_at": data.get("created_at") or utc_now_iso(),
            "candidate_symbols_json": json.dumps(data.get("candidate_symbols", []), ensure_ascii=False),
            "chosen_symbol": data.get("chosen_symbol"),
            "market_regime": data.get("market_regime"),
            "selected_strategy": data.get("selected_strategy"),
            "action": data.get("action", "HOLD"),
            "confidence": int(data.get("confidence", 0)),
            "chart_paths_json": json.dumps(data.get("chart_paths", {}), ensure_ascii=False),
            "technical_reports_json": json.dumps(data.get("technical_reports", {}), ensure_ascii=False),
            "derivatives_reports_json": json.dumps(data.get("derivatives_reports", {}), ensure_ascii=False),
            "news_report_json": json.dumps(data.get("news_report", {}), ensure_ascii=False),
            "challenger_report_json": json.dumps(data.get("challenger_report", {}), ensure_ascii=False),
            "chief_decision_json": json.dumps(data.get("chief_decision", {}), ensure_ascii=False),
            "risk_passed": 1 if data.get("risk_passed") else 0,
            "risk_audit_json": json.dumps(data.get("risk_audit", {}), ensure_ascii=False),
            "execution_summary": data.get("execution_summary", ""),
            "latency_ms": int(data.get("latency_ms", 0)),
            "models_used_json": json.dumps(data.get("models_used", {}), ensure_ascii=False),
            "token_usage_json": json.dumps(data.get("token_usage", {}), ensure_ascii=False),
        }
        cols = ", ".join(payload.keys())
        placeholders = ", ".join("?" for _ in payload)
        conn = await self._connect()
        try:
            cur = await conn.execute(
                f"INSERT INTO committee_sessions ({cols}) VALUES ({placeholders})",
                list(payload.values()),
            )
            await conn.commit()
            return int(cur.lastrowid)
        finally:
            await conn.close()

    async def get_committee_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM committee_sessions ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            rows = await cur.fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                for key in [
                    "candidate_symbols",
                    "chart_paths",
                    "technical_reports",
                    "derivatives_reports",
                    "news_report",
                    "challenger_report",
                    "chief_decision",
                    "risk_audit",
                    "models_used",
                    "token_usage",
                ]:
                    raw_val = d.pop(f"{key}_json", "{}")
                    try:
                        d[key] = json.loads(raw_val)
                    except Exception:
                        d[key] = {}
                d["risk_passed"] = bool(d["risk_passed"])
                out.append(d)
            return out
        finally:
            await conn.close()

    async def get_committee_session(self, session_id: int) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM committee_sessions WHERE id = ?", (session_id,))
            row = await cur.fetchone()
            if not row:
                return None
            d = dict(row)
            for key in [
                "candidate_symbols",
                "chart_paths",
                "technical_reports",
                "derivatives_reports",
                "news_report",
                "challenger_report",
                "chief_decision",
                "risk_audit",
                "models_used",
                "token_usage",
            ]:
                raw_val = d.pop(f"{key}_json", "{}")
                try:
                    d[key] = json.loads(raw_val)
                except Exception:
                    d[key] = {}
            d["risk_passed"] = bool(d["risk_passed"])
            return d
        finally:
            await conn.close()

    # ---- Trade Lessons ----
    async def save_lesson(self, data: dict[str, Any]) -> int:
        data.setdefault("created_at", utc_now_iso())
        cols = ", ".join(data.keys())
        placeholders = ", ".join("?" for _ in data)
        conn = await self._connect()
        try:
            cur = await conn.execute(
                f"INSERT INTO trade_lessons ({cols}) VALUES ({placeholders})",
                list(data.values()),
            )
            await conn.commit()
            return int(cur.lastrowid)
        finally:
            await conn.close()

    async def update_lesson(self, lesson_id: int, lesson_summary: str) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "UPDATE trade_lessons SET lesson_summary = ? WHERE id = ?",
                (lesson_summary, lesson_id),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def get_lesson_by_position(self, position_id: int) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM trade_lessons WHERE position_id = ? ORDER BY id DESC LIMIT 1",
                (position_id,),
            )
            row = await cur.fetchone()
            return dict(row) if row else None
        finally:
            await conn.close()

    async def get_recent_lessons(self, mode: str, limit: int = 12) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM trade_lessons WHERE mode = ? ORDER BY id DESC LIMIT ?",
                (mode, limit),
            )
            return [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()

    # ---- Equity Snapshots ----
    async def add_equity_snapshot(
        self, mode: str, wallet_balance: float, unrealized_pnl: float, equity: float, open_positions: int
    ) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT INTO equity_snapshots (mode, timestamp, wallet_balance, unrealized_pnl, equity, open_positions)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (mode, utc_now_iso(), wallet_balance, unrealized_pnl, equity, open_positions),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def get_equity_curve(self, mode: str, limit: int = 300) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM equity_snapshots WHERE mode = ? ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (mode, limit),
            )
            return [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()

    # ---- Radar Scans ----
    async def save_radar_scan(
        self,
        universe_size: int,
        btc_price: float,
        btc_change_24h: float,
        top_candidates: list[dict[str, Any]],
        all_scores: list[dict[str, Any]],
        data_source: str = "unavailable",
    ) -> int:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                """
                INSERT INTO radar_scans (timestamp, universe_size, btc_price, btc_change_24h, top_candidates_json, all_scores_json, data_source)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now_iso(),
                    universe_size,
                    btc_price,
                    btc_change_24h,
                    json.dumps(top_candidates, ensure_ascii=False),
                    json.dumps(all_scores, ensure_ascii=False),
                    data_source or "unavailable",
                ),
            )
            await conn.commit()
            return int(cur.lastrowid)
        finally:
            await conn.close()

    async def get_latest_radar_scan(self) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM radar_scans ORDER BY id DESC LIMIT 1")
            row = await cur.fetchone()
            if not row:
                return None
            d = dict(row)
            d["top_candidates"] = json.loads(d.pop("top_candidates_json", "[]"))
            d["all_scores"] = json.loads(d.pop("all_scores_json", "[]"))
            return d
        finally:
            await conn.close()

    # ---- System Events ----
    async def log_event(self, level: str, category: str, message: str, meta: dict[str, Any] | None = None) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "INSERT INTO system_events (timestamp, level, category, message, meta_json) VALUES (?, ?, ?, ?, ?)",
                (utc_now_iso(), level, category, message, json.dumps(meta or {}, ensure_ascii=False)),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def get_events(self, limit: int = 50) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM system_events ORDER BY id DESC LIMIT ?", (limit,))
            rows = []
            for r in await cur.fetchall():
                d = dict(r)
                try:
                    d["meta"] = json.loads(d.pop("meta_json") or "{}")
                except Exception:
                    d["meta"] = {}
                rows.append(d)
            return rows
        finally:
            await conn.close()


    async def adjust_wallet_balance(self, mode: str, delta: float) -> float:
        """Atomically adjust wallet_balance in SQLite without read-modify-write races."""
        conn = await self._connect()
        try:
            await conn.execute(
                """
                UPDATE account_state
                SET wallet_balance = ROUND(wallet_balance + ?, 4), updated_at = ?
                WHERE mode = ?
                """,
                (float(delta), utc_now_iso(), mode),
            )
            await conn.commit()
            cur = await conn.execute("SELECT wallet_balance FROM account_state WHERE mode = ?", (mode,))
            row = await cur.fetchone()
            return float(row["wallet_balance"]) if row else 0.0
        finally:
            await conn.close()

    # ---- Order Intents (Idempotency WAL) ----
    # Terminal intent states: once reached, an intent must never be reset or
    # transitioned again by a retry/recovery pass (fail-closed idempotency).
    TERMINAL_INTENT_STATUSES = (
        "FILLED_PROTECTED",
        "FAILED",
        "SL_FAILED_EMERGENCY_CLOSED",
        "FILLED_CLOSED_ON_EXCHANGE",
    )

    async def create_order_intent(
        self,
        client_order_id: str,
        mode: str,
        symbol: str,
        side: str,
        payload: dict[str, Any],
    ) -> bool:
        """Insert a new intent; return False (leaving the existing row untouched)
        if this client_order_id was already recorded by an earlier attempt."""
        now = utc_now_iso()
        conn = await self._connect()
        try:
            cur = await conn.execute(
                """
                INSERT OR IGNORE INTO order_intents
                (client_order_id, mode, symbol, side, status, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'PENDING_SUBMIT', ?, ?, ?)
                """,
                (client_order_id, mode, symbol, side, json.dumps(payload, ensure_ascii=False), now, now),
            )
            await conn.commit()
            return bool(cur.rowcount)
        finally:
            await conn.close()

    async def get_order_intent(self, client_order_id: str) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM order_intents WHERE client_order_id = ?", (client_order_id,)
            )
            row = await cur.fetchone()
            if not row:
                return None
            d = dict(row)
            try:
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
            except Exception:
                d["payload"] = {}
            return d
        finally:
            await conn.close()

    async def update_order_intent(
        self,
        client_order_id: str,
        status: str,
        exchange_order_id: str | None = None,
        error_msg: str | None = None,
    ) -> bool:
        """Explicit state transition. Never regresses to PENDING_SUBMIT, never
        leaves a terminal state, and never overwrites a recorded exchange id."""
        if status == "PENDING_SUBMIT":
            return False
        placeholders = ", ".join("?" for _ in self.TERMINAL_INTENT_STATUSES)
        conn = await self._connect()
        try:
            cur = await conn.execute(
                f"""
                UPDATE order_intents
                SET status = ?,
                    exchange_order_id = COALESCE(exchange_order_id, ?),
                    error_msg = COALESCE(?, error_msg),
                    updated_at = ?
                WHERE client_order_id = ?
                  AND status NOT IN ({placeholders})
                """,
                (
                    status,
                    exchange_order_id,
                    error_msg,
                    utc_now_iso(),
                    client_order_id,
                    *self.TERMINAL_INTENT_STATUSES,
                ),
            )
            await conn.commit()
            return bool(cur.rowcount)
        finally:
            await conn.close()

    async def get_order_intents(
        self,
        mode: str,
        status: str | None = None,
        limit: int = 50,
        statuses: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            if statuses:
                placeholders = ", ".join("?" for _ in statuses)
                cur = await conn.execute(
                    f"SELECT * FROM order_intents WHERE mode = ? AND status IN ({placeholders}) "
                    "ORDER BY updated_at ASC, client_order_id ASC LIMIT ?",
                    (mode, *statuses, limit),
                )
            elif status:
                cur = await conn.execute(
                    "SELECT * FROM order_intents WHERE mode = ? AND status = ? ORDER BY updated_at DESC LIMIT ?",
                    (mode, status, limit),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM order_intents WHERE mode = ? ORDER BY updated_at DESC LIMIT ?",
                    (mode, limit),
                )
            rows = []
            for r in await cur.fetchall():
                d = dict(r)
                try:
                    d["payload"] = json.loads(d.pop("payload_json") or "{}")
                except Exception:
                    d["payload"] = {}
                rows.append(d)
            return rows
        finally:
            await conn.close()


db = Database()
