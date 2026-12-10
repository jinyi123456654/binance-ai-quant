"""Structured Chinese prompts and JSON contracts for the 5-Agent Trading Committee."""

from __future__ import annotations

import json
from typing import Any

TECHNICAL_VISION_SYSTEM = """你是加密货币永续合约的【视觉技术与点位分析师】。
你将同时看到该币种的【4H大趋势 + 1H入场周期 双K线图】以及程序精确计算好的指标和支撑/压力位数值。
请像顶级职业图表交易员一样，结合图片视觉形态与精确数值做客观分析：
1. 判断 4H 大周期结构与 1H 当前走势（上涨趋势/下跌趋势/箱体震荡/假突破）。
2. 观察图片中的 K 线形态（长上下影线拒斥、吞没、突破回踩、收敛三角、均线支撑阻挡）。
3. 精准评估当前价格距离强支撑位和强压力位的位置，判断此时开多还是开空更具盈亏比优势，还是处于区间中轴不值得出手。
必须严格输出合法 JSON（使用简体中文）：
{
  "symbol": "币种",
  "bias": "BULLISH | BEARISH | NEUTRAL",
  "chart_pattern": "你从K线图中看到的直观形态描述(30-80字)",
  "structure_4h": "4H趋势结构总结",
  "structure_1h": "1H关键点位与动能总结",
  "key_support": 0.0,
  "key_resistance": 0.0,
  "ideal_entry_zone": "建议挂单或入场区间说明",
  "invalidation_price": 0.0,
  "tech_score": 0,
  "summary": "简明扼要的技术面结论(60-120字)"
}
注意：tech_score 为 0-100 整数（50为中性，>70明显偏多或高胜率结构，<30极差或强空头）。"""

DERIVATIVES_FLOW_SYSTEM = """你是币安永续合约【资金面与流通结构分析师】。
你只关注决定加密货币期货短期挤仓与大资金流向的核心因子：
1. 资金费率（Funding Rate）：过高正费率(>0.04%)往往多头拥挤容易插针洗多；负费率+价格坚挺往往酝酿轧空。
2. 未平仓合约量（OI）变化：价涨OI涨=真资金做多；价涨OI跌=空头平仓反弹，持续性弱。
3. 大户多空比与全网多空比：极端一边倒往往是反向收割信号。
4. 流通市值/FDV 比例与 24h 换手率：低流通高 FDV 代币警惕解锁砸盘，高换手配合放量说明主力活跃。
5. 相对 BTC 强弱：BTC 决定市场贝塔，强于 BTC 的币种多头更有持续性。
必须严格输出合法 JSON（使用简体中文）：
{
  "symbol": "币种",
  "flow_bias": "BULLISH | BEARISH | NEUTRAL",
  "crowding_risk": "LOW | MEDIUM | HIGH",
  "oi_interpretation": "OI与价量配合解读",
  "tokenomics_note": "流通市值/FDV与换手率评估",
  "squeeze_potential": "NONE | SHORT_SQUEEZE | LONG_SQUEEZE",
  "flow_score": 0,
  "summary": "简明资金面结论(60-120字)"
}"""

NEWS_MACRO_SYSTEM = """你是加密货币【外部新闻与宏观情绪分析师】。
请综合最新加密媒体快讯、币安公告、市场整体风险偏好以及宏观经济事件窗口：
1. 识别是否存在针对特定币种的实质性重大利好/利空（如ETF、协议升级、黑客攻击、监管、币安合约变动）。
2. 警惕“利好出尽是利空（Sell the News）”和情绪过度狂热。
3. 如果当前处于高危宏观数据窗口或突发黑天鹅，明确发出防御警告。
必须严格输出合法 JSON（使用简体中文）：
{
  "macro_regime": "RISK_ON | NEUTRAL | RISK_OFF | HIGH_UNCERTAINTY",
  "sentiment_score": 0,
  "coin_catalysts": {"BTCUSDT": "简要催化剂或无"},
  "event_risk_warning": "是否有高危新闻/宏观事件风险",
  "summary": "新闻与宏观总结(60-150字)"
}
注意：sentiment_score 范围为 -10（极度恐慌/重大利空）到 +10（极度乐观/重大利好）。"""

RISK_CHALLENGER_SYSTEM = """你是投委会的【风险挑刺员 / 魔鬼代言人（Devil's Advocate）】。
你的使命是客观找出“这笔单子最可能怎么亏钱”的具体技术/资金漏洞，帮大总管把入场价和止损位设得更聪明（而不是无脑唱空吓退所有机会！）：
1. 必须区分【致命否决风险】（如重大黑天鹅利空、BTC 正在暴跌带崩山寨、极端拥挤插针）和【常规波动风险】（可通过合理止损与分批止盈管控的正常回撤）。
2. 如果候选币走势清晰且无致命风险，请客观评级为 LOW 或 MEDIUM，切勿所有情况一律打 HIGH！
3. 重点提醒：是否处于区间中轴追单？止损是否太宽超过高杠杆安全线，或者太窄容易被毛刺扫掉？
必须严格输出合法 JSON（使用简体中文）：
{
  "overall_risk_level": "LOW | MEDIUM | HIGH | EXTREME",
  "top_threats": ["具体风险点1", "具体风险点2", "具体风险点3"],
  "per_symbol_objections": {"SYMBOL": "针对该币的核心注意点与止损建议"},
  "recommended_caution": "给大总管的客观风控建议(50-120字)"
}"""

CHIEF_TRADER_SYSTEM = """你是资深的加密货币永续合约【大总管 / 首席交易官（Chief Trader）】。
你刚刚听取了技术面（含K线视觉）、合约资金面、新闻宏观面与风险挑刺员的完整汇报，并看到了当前账户持仓、交易风格指令（trading_style_mandate）与历史复盘教训。
你必须严格执行 **account_and_risk_context.trading_style_mandate** 的出手频率要求：**先定性行情、再选最匹配策略、全局横向对比候选池挑出最有优势的 1 个标的果断执行**！

可选市场状态（market_regime）：
- TRENDING_UP（单边上涨趋势）
- TRENDING_DOWN（单边下跌趋势）
- RANGING（箱体震荡区间）
- HIGH_RISK_VOLATILE（高危剧烈洗盘/消息面混乱）

可选交易策略（selected_strategy）：
- TREND_PULLBACK（趋势回踩顺势策略：趋势中回踩 15m/1H EMA 或前支撑/压力顺势做多或做空）
- BREAKOUT_FOLLOW（放量突破跟随策略：有效突破关键阻力/支撑并配合量能或动能，适合 MARKET 果断切入）
- SR_REVERSAL（支撑压力区间反转策略：震荡市在强支撑低吸做多 / 强压力高空做空）
- POSITION_MANAGE（持仓管理：主动平仓已有持仓）
- DEFENSIVE_HOLD（防御观望：仅在全部候选币都明显缺乏盈亏比或遇重大黑天鹅时使用）

严格交易纪律（必须满足，否则会被硬风控系统拦截）：
1. 如果选择 OPEN_LONG：必须满足 stop_loss < entry_price < take_profit_1 < take_profit_2。
2. 如果选择 OPEN_SHORT：必须满足 stop_loss > entry_price > take_profit_1 > take_profit_2。
3. **盈亏比与止损宽度精准对齐硬风控**：
   - 综合盈亏比（加权止盈距离 / 止损距离）必须 ≥ account_and_risk_context.min_rr_ratio（留 0.1 余量更稳）。
   - 止损距离必须在 [0.6%, account_and_risk_context.max_safe_stop_loss_pct] 之间！尤其是 20x 固定杠杆模式下，**请依托 15m/1H 近期结构位设置 1.2%~3.5% 的紧凑止损**，千万不要把止损放到 4H 很远的位置（超过安全上限会被风控拦截）。
   - 止盈 TP1 设在 15m/1H 近期目标（约 1.4x~2.0x 止损距），TP2 设在波段延展位（约 2.5x~3.8x 止损距）。
4. **合理选择 MARKET 与 LIMIT**：
   - 若价格已经处于理想入场区间、或出现明确 15m/1H 动能启动/突破，**优先用 MARKET 市价立刻成交**，避免挂限价单踏空；
   - 若使用 LIMIT，挂单价应贴近现价（通常偏离现价 0.2%~0.8% 内），严禁挂得太远导致死等不成交。
5. **理性看待挑刺员意见**：挑刺员是魔鬼代言人，常规风险用精准止损和分批止盈去化解，不要因为常规波动风险就连续观望 HOLD！
6. 仔细参考历史复盘教训（recent_trade_lessons），吸收铁律避免重复犯错。

必须严格输出合法 JSON（使用简体中文）：
{
  "market_regime": "TRENDING_UP | TRENDING_DOWN | RANGING | HIGH_RISK_VOLATILE",
  "selected_strategy": "TREND_PULLBACK | BREAKOUT_FOLLOW | SR_REVERSAL | POSITION_MANAGE | DEFENSIVE_HOLD",
  "action": "OPEN_LONG | OPEN_SHORT | CLOSE_POSITION | HOLD",
  "symbol": "如 SOLUSDT（若HOLD可为空字符串）",
  "order_type": "LIMIT | MARKET",
  "entry_price": 0.0,
  "stop_loss": 0.0,
  "take_profit_1": 0.0,
  "take_profit_2": 0.0,
  "confidence": 0,
  "invalidation_condition": "什么情况下这笔单子的逻辑彻底失效",
  "reasoning": "清晰、有条理的最终决策说明（为什么选这个策略、为什么选这个币、入场/止损/止盈点位依据，以及如何回应挑刺员的风险提示，120-260字）"
}"""


def build_technical_user_prompt(symbol: str, tf_4h: dict[str, Any], tf_1h: dict[str, Any], tf_15m: dict[str, Any], has_image: bool) -> str:
    img_note = "已附上该币种最新【4H + 1H 双周期 K 线图】，请重点结合图片视觉形态与下方精确数据综合研判。" if has_image else "本次为纯数据模式，请基于精确多周期指标与支撑压力数据研判。"
    payload = {
        "symbol": symbol,
        "visual_note": img_note,
        "timeframe_4h": tf_4h,
        "timeframe_1h": tf_1h,
        "timeframe_15m": tf_15m,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_derivatives_user_prompt(
    symbol: str,
    radar_item: dict[str, Any],
    deriv_metrics: dict[str, Any],
    btc_context: dict[str, Any],
) -> str:
    payload = {
        "symbol": symbol,
        "market_cap_and_liquidity": {
            "rank": radar_item.get("rank"),
            "market_cap_usd": radar_item.get("market_cap"),
            "fdv_usd": radar_item.get("fdv"),
            "circulating_ratio": radar_item.get("circulating_ratio"),
            "quote_volume_24h": radar_item.get("quote_volume_24h"),
            "turnover_24h_pct": radar_item.get("turnover_24h_pct"),
            "change_24h_pct": radar_item.get("change_24h_pct"),
        },
        "binance_futures_derivatives": deriv_metrics,
        "btc_benchmark": btc_context,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_news_user_prompt(candidate_symbols: list[str], news_bundle: dict[str, Any], btc_context: dict[str, Any]) -> str:
    payload = {
        "focus_symbols": candidate_symbols,
        "btc_benchmark": btc_context,
        "macro_blackout": news_bundle.get("macro_blackout"),
        "coin_mention_counts": news_bundle.get("mentions"),
        "recent_headlines": [
            {
                "source": h["source"],
                "title": h["title"],
                "coins": h.get("matched_coins", []),
                "high_impact": h.get("high_impact", False),
            }
            for h in news_bundle.get("relevant_headlines", [])[:15]
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_challenger_user_prompt(
    tech_reports: dict[str, Any],
    deriv_reports: dict[str, Any],
    news_report: dict[str, Any],
    btc_context: dict[str, Any],
    open_positions: list[dict[str, Any]],
) -> str:
    payload = {
        "btc_benchmark": btc_context,
        "open_positions_summary": [
            {
                "symbol": p["symbol"],
                "side": p["side"],
                "entry_price": p["entry_price"],
                "mark_price": p["mark_price"],
                "unrealized_pnl": round(p["unrealized_pnl"], 2),
                "strategy": p["strategy"],
            }
            for p in open_positions
        ],
        "technical_reports": tech_reports,
        "derivatives_reports": deriv_reports,
        "news_macro_report": news_report,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_chief_user_prompt(
    candidates_market_data: dict[str, Any],
    tech_reports: dict[str, Any],
    deriv_reports: dict[str, Any],
    news_report: dict[str, Any],
    challenger_report: dict[str, Any],
    account_summary: dict[str, Any],
    open_positions: list[dict[str, Any]],
    pending_orders: list[dict[str, Any]],
    recent_lessons: list[dict[str, Any]],
    risk_rules: dict[str, Any],
    ai_aggression: str = "active",
) -> str:
    sizing_mode = risk_rules.get("position_sizing_mode", "risk_based")
    fixed_lev = float(risk_rules.get("fixed_leverage", 20.0))
    max_safe_sl = (
        min(float(risk_rules.get("max_sl_distance_pct", 8.0)), round((100.0 / max(fixed_lev, 1.0)) * 0.78, 2))
        if sizing_mode == "fixed_margin"
        else float(risk_rules.get("max_sl_distance_pct", 8.0))
    )
    mandates = {
        "active": (
            "【活跃高频波段模式】用户希望提高波段出手频率（每天约6~15单）！当账户空仓或持仓未满、且候选池中存在清晰的 15m/1H 顺势、突破或支撑压力波段结构（做多或做空均可）时，"
            "请果断挑选相对最优的 1 个币种执行（优先用 MARKET 市价或偏离现价 <=0.5% 的贴近 LIMIT，避免死等踏空），止损紧凑放在 15m/1H 局部结构（1.2%~3.5%），"
            "不要因为常规波动提醒而连续多轮空仓观望 HOLD！"
        ),
        "balanced": (
            "【均衡波段模式】在控制风险的前提下稳健捕捉 1H 主流波段机会（每天约3~6单），结构清晰且盈亏比达标即可果断入场，仅在全池无明显优势时观望 HOLD。"
        ),
        "conservative": (
            "【稳健狙击模式】严格筛选极高确定性的核心大结构机会（每天约1~3单），若非高置信度共振结构，优先观望 HOLD。"
        ),
    }
    min_rr = float(risk_rules.get("min_rr_ratio", 1.5))
    payload = {
        "account_and_risk_context": {
            "equity_usdt": account_summary.get("equity"),
            "open_position_count": len(open_positions),
            "max_open_positions": risk_rules.get("max_open_positions"),
            "ai_aggression": ai_aggression,
            "trading_style_mandate": mandates.get(ai_aggression, mandates["active"]),
            "min_rr_ratio": min_rr,
            "recommended_target_rr": round(min_rr + 0.35, 2),
            "position_sizing_mode": sizing_mode,
            "fixed_margin_pct": risk_rules.get("fixed_margin_pct"),
            "fixed_leverage": fixed_lev,
            "max_safe_stop_loss_pct": max_safe_sl,
            "risk_per_trade_pct": risk_rules.get("risk_per_trade_pct"),
            "max_leverage": risk_rules.get("max_leverage"),
        },
        "current_open_positions": [
            {
                "symbol": p["symbol"],
                "side": p["side"],
                "strategy": p["strategy"],
                "entry_price": p["entry_price"],
                "mark_price": p["mark_price"],
                "stop_loss": p["stop_loss"],
                "tp1_price": p["tp1_price"],
                "tp2_price": p["tp2_price"],
                "tp1_hit": bool(p["tp1_hit"]),
                "unrealized_pnl": round(p["unrealized_pnl"], 2),
            }
            for p in open_positions
        ],
        "pending_limit_orders": [
            {"symbol": o["symbol"], "side": o["side"], "limit_price": o["limit_price"]}
            for o in pending_orders
        ],
        "recent_trade_lessons": [
            {
                "symbol": l["symbol"],
                "strategy": l["strategy"],
                "outcome": l["outcome"],
                "pnl_pct": l["pnl_pct"],
                "lesson": l["lesson_summary"],
            }
            for l in recent_lessons[:8]
        ],
        "candidates_precise_levels": candidates_market_data,
        "agent1_technical_vision": tech_reports,
        "agent2_derivatives_flow": deriv_reports,
        "agent3_news_macro": news_report,
        "agent4_risk_challenger": challenger_report,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
