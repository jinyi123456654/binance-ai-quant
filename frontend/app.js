/* Binance AI Quant — Frontend Controller */

const STATE = {
  dashboard: null,
  liveStatus: null,
  ws: null,
  sessions: [],
  selectedSessionId: null,
  history: null,
  activeTab: "overview",
  settingsLoaded: false,
};

const NODE_ORDER = [
  "radar",
  "technical_vision",
  "derivatives_flow",
  "news_macro",
  "risk_challenger",
  "chief_trader",
  "risk_executor",
];

const STATUS_LABELS = {
  idle: "待命",
  working: "执行中",
  done: "完成",
  blocked: "拦截",
  error: "异常",
};

const PHASE_LABELS = {
  MONITORING: "24/7 自动巡航守护中",
  SCANNING: "全市场雷达高速扫描中...",
  COMMITTEE: "AI 投委会 5 智能体实时激辩中...",
  EXECUTING: "铁血风控审核与执行中...",
};

const TAB_TITLES = {
  overview: "总览看板",
  positions: "持仓与挂单",
  committee: "AI 投委会直播室",
  risk: "风控与策略中心",
  settings: "模型与系统设置",
};

const AGENT_META = [
  { key: "technical_vision", label: "1. 视觉技术分析师" },
  { key: "derivatives_flow", label: "2. 合约资金分析师" },
  { key: "news_macro", label: "3. 外部新闻分析师" },
  { key: "risk_challenger", label: "4. 风险挑刺员" },
  { key: "chief_trader", label: "5. 大总管 / 首席交易官" },
];

const MODEL_SUGGESTIONS = {
  gemini: ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"],
  deepseek: ["deepseek-flash", "deepseek-v4-pro"],
  openrouter: [
    "google/gemini-2.5-flash-lite",
    "google/gemini-2.5-flash",
    "deepseek/deepseek-chat-v3-0324",
    "deepseek/deepseek-r1",
    "anthropic/claude-3.7-sonnet",
  ],
};

const PRESET_LABELS = {
  conservative: "稳健档 3x",
  aggressive: "进取档 10x",
  extreme: "激进档 15x",
  custom: "自定义风控",
};

const REGIME_META = {
  HIGH_VOL_CHAOS: { label: "高波混沌", cls: "regime-chaos" },
  SQUEEZE_COIL: { label: "挤压蓄势", cls: "regime-squeeze" },
  TRENDING_UP: { label: "上升趋势", cls: "regime-up" },
  TRENDING_DOWN: { label: "下降趋势", cls: "regime-down" },
  RANGING: { label: "箱体震荡", cls: "regime-range" },
};

function getRegimeMeta(regime) {
  const key = String(regime || "").trim().toUpperCase();
  return REGIME_META[key] || { label: String(regime || "--"), cls: "regime-neutral" };
}

function fmtUSD(v) {
  const n = Number(v || 0);
  const sign = n < 0 ? "-" : "";
  return `${sign}$${Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function fmtSignedUSD(v) {
  const n = Number(v || 0);
  const sign = n >= 0 ? "+" : "-";
  return `${sign}$${Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function fmtPrice(v) {
  const n = Number(v || 0);
  if (!n) return "--";
  if (n >= 1000) return n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (n >= 10) return n.toFixed(3);
  if (n >= 0.5) return n.toFixed(4);
  return n.toFixed(6);
}

function fmtTime(iso) {
  if (!iso) return "--";
  try {
    const d = new Date(iso);
    return d.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  } catch {
    return iso;
  }
}

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showToast(msg, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.borderColor = isError ? "rgba(246,70,93,0.6)" : "rgba(240,185,11,0.55)";
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 4200);
}

async function api(url, opts = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    credentials: "same-origin",
    ...opts,
  });
  const data = await resp.json().catch(() => ({}));
  if (resp.status === 401 && url !== "/api/auth/login") {
    document.getElementById("auth-overlay")?.classList.remove("hidden");
  }
  if (!resp.ok) {
    throw new Error(data.detail || `请求失败 (${resp.status})`);
  }
  return data;
}

/* ---- Navigation ---- */
function switchTab(tab) {
  STATE.activeTab = tab;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
  document.getElementById("page-title").textContent = TAB_TITLES[tab] || tab;
  document.getElementById("sidebar").classList.remove("open");
  window.scrollTo({ top: 0, behavior: "instant" });

  if (tab === "committee") loadSessions();
  if (tab === "positions") loadHistory();
  if (tab === "overview" && STATE.dashboard) drawEquityCurve(STATE.dashboard.equity_curve);
}

/* ---- Data Loading ---- */
async function refreshDashboard(hydrateForms = false) {
  try {
    const data = await api("/api/dashboard");
    STATE.dashboard = data;
    renderTopbarAndSidebar(data);
    renderOverview(data);
    renderOpenPositions(data.open_positions, data.pending_orders);
    if (data.live_status) {
      STATE.liveStatus = data.live_status;
      renderMissionControl(data.live_status);
    }
    if (hydrateForms || !STATE.settingsLoaded) {
      hydrateSettingsForms(data.settings);
      STATE.settingsLoaded = true;
    }
  } catch (err) {
    console.error("Dashboard load failed:", err);
  }
}

/* ---- Real-Time WebSocket Telemetry ---- */
function connectLiveWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${location.host}/ws/live`;
  const wsStateEl = document.getElementById("sidebar-ws-state");

  try {
    const ws = new WebSocket(wsUrl);
    STATE.ws = ws;
    ws.onopen = () => {
      if (wsStateEl) {
        wsStateEl.textContent = "● 实时已连";
        wsStateEl.className = "mono status-val bull";
      }
      // Periodic ping so proxies keep socket alive
      clearInterval(connectLiveWebSocket._ping);
      connectLiveWebSocket._ping = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) ws.send("ping");
      }, 25000);
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "snapshot" && msg.payload) {
          STATE.liveStatus = msg.payload;
          renderMissionControl(msg.payload);
        }
      } catch (e) {
        console.error(e);
      }
    };
    ws.onclose = () => {
      if (wsStateEl) {
        wsStateEl.textContent = "● 重连中...";
        wsStateEl.className = "mono status-val accent-gold";
      }
      setTimeout(connectLiveWebSocket, 3000);
    };
    ws.onerror = () => ws.close();
  } catch {
    setTimeout(connectLiveWebSocket, 5000);
  }
}

function renderMissionControl(live) {
  if (!live) return;
  const phaseEl = document.getElementById("mission-phase");
  if (phaseEl) {
    phaseEl.textContent = PHASE_LABELS[live.phase] || live.phase;
    phaseEl.classList.toggle("phase-busy", live.phase !== "MONITORING");
  }
  const targetsEl = document.getElementById("mission-targets");
  if (targetsEl) {
    const syms = live.active_symbols || [];
    targetsEl.textContent = syms.length ? `当前锁定标的: ${syms.map((s) => s.replace("USDT", "")).join(" / ")}` : "";
  }

  const matrix = document.getElementById("live-agent-matrix");
  if (matrix && live.nodes) {
    matrix.innerHTML = NODE_ORDER.map((id) => {
      const n = live.nodes[id];
      if (!n) return "";
      const st = n.status || "idle";
      const dur = n.duration_ms ? ` · ${(n.duration_ms / 1000).toFixed(1)}s` : "";
      return `
        <article class="node-card status-${esc(st)}" data-node="${esc(id)}" title="点击查看详情">
          <div class="node-top">
            <span class="node-step">${esc(n.step)}</span>
            <span class="node-status-pill"><span class="node-dot"></span>${esc(STATUS_LABELS[st] || st)}</span>
          </div>
          <div class="node-name">${esc(n.name)}</div>
          <div class="node-model">${esc(n.model || "--")}${dur}</div>
          <div class="node-task">${esc(n.task || "待命中")}</div>
          <div class="node-detail" title="${esc(n.detail || "")}">${esc(n.detail || n.role)}</div>
          <div class="node-scan-bar"></div>
        </article>`;
    }).join("");
    matrix.querySelectorAll(".node-card").forEach((card) => {
      card.addEventListener("click", () => {
        const nid = card.dataset.node;
        if (nid === "radar") {
          document.getElementById("radar-panel-title")?.scrollIntoView({ behavior: "smooth", block: "center" });
        } else if (nid === "risk_executor") {
          switchTab("risk");
        } else {
          switchTab("committee");
        }
      });
    });
  }

  const linesBox = document.getElementById("telemetry-lines");
  const countEl = document.getElementById("telemetry-count");
  const items = live.telemetry || [];
  if (countEl) countEl.textContent = `最近 ${items.length} 条实时神经电报`;
  if (linesBox) {
    if (!items.length) {
      linesBox.innerHTML = `<div class="t-line muted"><span class="t-time">--:--:--</span><span>实时链路已就绪。点上方「立即扫描雷达」或「立即召集 AI 投委会」，可实时观看 7 大模块逐个亮起运行！</span></div>`;
    } else {
      linesBox.innerHTML = items
        .slice(0, 14)
        .map((it) => {
          const t = fmtTime(it.timestamp).split(" ").pop() || fmtTime(it.timestamp);
          return `
            <div class="t-line">
              <span class="t-time">[${esc(t)}]</span>
              <span class="t-node lvl-${esc(it.level)}">[${esc(it.node)}]</span>
              <span>${esc(it.message)}</span>
            </div>`;
        })
        .join("");
    }
  }
  updateCountdowns();
}

function fmtCountdown(iso) {
  if (!iso) return "--:--";
  const diff = Math.max(0, Math.floor((new Date(iso).getTime() - Date.now()) / 1000));
  const m = Math.floor(diff / 60);
  const s = diff % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function updateCountdowns() {
  const live = STATE.liveStatus;
  if (!live) return;
  const rEl = document.getElementById("cd-radar");
  const cEl = document.getElementById("cd-committee");
  const hEl = document.getElementById("cd-heartbeat");
  if (rEl) rEl.textContent = fmtCountdown(live.next_radar_at);
  if (cEl) cEl.textContent = fmtCountdown(live.next_committee_at);
  if (hEl && live.last_heartbeat) {
    const ago = Math.max(0, Math.floor((Date.now() - new Date(live.last_heartbeat).getTime()) / 1000));
    hEl.textContent = ago < 60 ? `${ago}s 前同步` : "ONLINE";
  }
}

function renderTickerTape(allScores) {
  const track = document.getElementById("ticker-track");
  if (!track || !allScores || !allScores.length) return;
  const top15 = allScores.slice(0, 16);
  const chunk = top15
    .map(
      (c) => `
    <span class="ticker-item mono">
      <span class="ticker-sym">${esc(c.base)}</span>
      <span>${fmtPrice(c.price)}</span>
      <span class="${c.change_24h_pct >= 0 ? "bull" : "bear"}">${c.change_24h_pct >= 0 ? "+" : ""}${Number(c.change_24h_pct).toFixed(2)}%</span>
    </span>`
    )
    .join("");
  // Duplicate once for seamless infinite scroll
  track.innerHTML = chunk + chunk;
  track.classList.add("scrolling");
}

async function loadSessions() {
  try {
    const data = await api("/api/sessions?limit=30");
    STATE.sessions = data.sessions || [];
    if (!STATE.selectedSessionId && STATE.sessions.length > 0) {
      STATE.selectedSessionId = STATE.sessions[0].id;
    }
    renderSessions();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadHistory() {
  try {
    const data = await api("/api/trades/history?limit=100");
    STATE.history = data;
    renderHistory(data);
  } catch (err) {
    console.error(err);
  }
}

/* ---- Rendering ---- */
function renderTopbarAndSidebar(d) {
  const acc = d.account;
  const s = d.settings;
  const mode = s.trading.mode;
  const isPaper = mode === "paper";
  const badge = document.getElementById("mode-badge");
  badge.className = `mode-badge mode-${mode}`;
  badge.textContent = isPaper ? "模拟盘 PAPER" : mode === "testnet" ? "币安模拟 DEMO" : "实盘 LIVE";

  // Hide paper-only demo & reset buttons automatically in Live / Binance Demo modes to prevent accidental clicks
  ["btn-run-demo", "btn-committee-demo", "btn-reset-paper"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle("hidden", !isPaper);
  });
  const curveMeta = document.getElementById("curve-meta");
  if (curveMeta) {
    curveMeta.textContent = isPaper ? "模拟盘实时跟踪" : mode === "testnet" ? "币安官方模拟盘实时跟踪" : "币安实盘实时跟踪";
  }

  const haltBadge = document.getElementById("halt-badge");
  const clearBtn = document.getElementById("btn-clear-halt");
  if (acc.halted_reason || acc.cooldown_until) {
    haltBadge.classList.remove("hidden");
    haltBadge.textContent = acc.halted_reason ? "风控熔断中" : "连亏冷静期";
    clearBtn.classList.remove("hidden");
  } else {
    haltBadge.classList.add("hidden");
    clearBtn.classList.add("hidden");
  }

  document.getElementById("top-equity").textContent = fmtUSD(acc.equity);
  const deltaEl = document.getElementById("top-daily-pnl");
  deltaEl.textContent = `${acc.daily_pnl_pct >= 0 ? "+" : ""}${acc.daily_pnl_pct.toFixed(2)}%`;
  deltaEl.className = `qe-delta mono ${acc.daily_pnl_pct >= 0 ? "bull" : "bear"}`;

  const pauseBtn = document.getElementById("btn-toggle-pause");
  pauseBtn.textContent = s.trading.paused ? "恢复自动运行" : "暂停自动开单";
  pauseBtn.className = s.trading.paused ? "btn btn-primary" : "btn btn-secondary";

  document.getElementById("nav-pos-count").textContent = String(d.open_positions.length);
  document.getElementById("sidebar-datasource").textContent = d.data_source || "--";
  document.getElementById("sidebar-profile").textContent =
    s.llm.profile === "gemini_only" ? "纯 Gemini 多模态" : s.llm.profile === "gemini_deepseek_hybrid" ? "Gemini + DeepSeek" : s.llm.profile;
  const sysProfLabels = {
    pro_high_rr_riskbased: "等风险保守 2%",
    pro_steady_10x: "固定保证金 10x",
    pro_sniper_8x: "正交双共振 8x",
    pro_growth_15x: "高波动 15x",
  };
  const activeSysProf = s.trading.active_system_profile || "";
  document.getElementById("sidebar-risk-preset").textContent =
    sysProfLabels[activeSysProf] ||
    (s.risk.position_sizing_mode === "fixed_margin"
      ? `固定 ${s.risk.fixed_margin_pct}% × ${s.risk.fixed_leverage}x`
      : PRESET_LABELS[s.risk.preset] || `${s.risk.risk_per_trade_pct}% / ${s.risk.max_leverage}x`);
}

function renderOverview(d) {
  const acc = d.account;
  const perf = d.performance;

  document.getElementById("kpi-equity").textContent = fmtUSD(acc.equity);
  const totEl = document.getElementById("kpi-total-pnl");
  totEl.textContent = `累计收益 ${fmtSignedUSD(acc.total_pnl)} (${acc.total_pnl_pct >= 0 ? "+" : ""}${acc.total_pnl_pct.toFixed(2)}%)`;
  totEl.className = `metric-sub mono ${acc.total_pnl >= 0 ? "bull" : "bear"}`;

  const dpEl = document.getElementById("kpi-daily-pnl");
  dpEl.textContent = fmtSignedUSD(acc.daily_pnl);
  dpEl.className = `metric-val mono ${acc.daily_pnl >= 0 ? "bull" : "bear"}`;
  document.getElementById("kpi-unrealized").textContent = `当前浮盈 ${fmtSignedUSD(acc.unrealized_pnl)} · 可用 ${fmtUSD(acc.available_balance)}`;

  document.getElementById("kpi-winrate").textContent = `${perf.win_rate.toFixed(1)}%`;
  document.getElementById("kpi-rr").textContent = `最近 ${perf.total_trades} 笔已平仓 · 实际盈亏比 ${perf.realized_rr.toFixed(2)}:1`;

  document.getElementById("kpi-drawdown").textContent = `${perf.max_drawdown_pct.toFixed(2)}%`;
  const pf = Number.isFinite(perf.profit_factor) ? perf.profit_factor.toFixed(2) : "暂无亏损样本";
  document.getElementById("kpi-fees").textContent = `手续费 ${fmtUSD(perf.total_fees_paid)} · 盈利因子 ${pf}`;
  document.getElementById("kpi-drawdown").title = perf.drawdown_since
    ? `自 ${new Date(perf.drawdown_since).toLocaleString()} 起 · ${perf.equity_samples} 个快照` : "暂无净值快照";

  drawEquityCurve(d.equity_curve);

  // Strategy attribution
  const stratBox = document.getElementById("strategy-stats");
  if (!perf.by_strategy || perf.by_strategy.length === 0) {
    stratBox.innerHTML = `<div class="empty-state">平仓记录产生后，这里将按策略（趋势回踩 / 突破跟随 / 支撑阻力反转）自动汇总胜率与净利。</div>`;
  } else {
    stratBox.innerHTML = perf.by_strategy
      .map(
        (st) => `
      <div class="strat-row">
        <div>
          <div class="strat-name">${esc(st.strategy)}</div>
          <div class="strat-meta mono">${st.trades} 笔 · 胜率 ${st.win_rate}%</div>
        </div>
        <div class="mono ${st.net_pnl >= 0 ? "bull" : "bear"}" style="font-weight:600">${fmtSignedUSD(st.net_pnl)}</div>
      </div>`
      )
      .join("");
  }

  // Dynamic Top-N Radar Header & Quick Switch Highlight
  const topN = Number(d.settings?.trading?.top_n_market_cap || 50);
  const titleEl = document.getElementById("radar-panel-title");
  if (titleEl) titleEl.textContent = `市值前 ${topN} 量化雷达（剔除稳定币）`;
  document.querySelectorAll(".topn-quick-btn").forEach((btn) => {
    const active = Number(btn.dataset.topn) === topN;
    btn.classList.toggle("btn-primary", active);
    btn.classList.toggle("btn-secondary", !active);
  });

  // Latest Radar
  const radar = d.latest_radar;
  const regimeEl = document.getElementById("radar-regime-pill");
  if (radar) {
    renderTickerTape(radar.all_scores || []);
    const btcEl = document.getElementById("btc-benchmark");
    btcEl.innerHTML = `BTC ${fmtPrice(radar.btc_price)} <span class="${radar.btc_change_24h >= 0 ? "bull" : "bear"}">${radar.btc_change_24h >= 0 ? "+" : ""}${Number(radar.btc_change_24h).toFixed(2)}%</span>`;
    if (regimeEl) {
      const top0 = Array.isArray(radar.top_candidates) ? radar.top_candidates[0] : null;
      const reg = top0?.regime;
      if (reg) {
        const meta = getRegimeMeta(reg);
        const symPrefix = top0.base ? `${top0.base} ` : "";
        regimeEl.className = `regime-pill mono ${meta.cls}`;
        regimeEl.textContent = `Regime · ${symPrefix}${meta.label} (${reg})`;
        const extras = [];
        if (top0.ker14 !== undefined && top0.ker14 !== null) extras.push(`KER ${top0.ker14}`);
        if (top0.chop14 !== undefined && top0.chop14 !== null) extras.push(`CHOP ${top0.chop14}`);
        regimeEl.title = extras.length ? `${reg} · ${extras.join(" / ")}` : String(reg);
      } else {
        regimeEl.className = "regime-pill hidden mono";
        regimeEl.textContent = "";
        regimeEl.removeAttribute("title");
      }
    }
    document.getElementById("radar-updated").textContent = `上次雷达扫描: ${fmtTime(radar.timestamp)} (${radar.universe_size} 币种)`;
    document.getElementById("radar-count").textContent = `已扫 ${radar.universe_size} 币，展示前 20`;

    const tbody = document.getElementById("radar-tbody");
    tbody.innerHTML = (radar.all_scores || [])
      .slice(0, 20)
      .map((c) => {
        const scoreCls = c.score >= 75 ? "score-high" : c.score >= 55 ? "score-mid" : "";
        const rowRegimeHtml = c.regime
          ? `<div class="radar-regime-row"><span class="regime-pill regime-pill-sm mono ${getRegimeMeta(c.regime).cls}" title="${esc(c.regime)}">${esc(getRegimeMeta(c.regime).label)}</span></div>`
          : "";
        return `
        <tr>
          <td><strong class="mono">#${c.rank} ${esc(c.base)}</strong>${rowRegimeHtml}</td>
          <td class="mono">${fmtPrice(c.price)}</td>
          <td class="mono ${c.change_24h_pct >= 0 ? "bull" : "bear"}">${c.change_24h_pct >= 0 ? "+" : ""}${c.change_24h_pct.toFixed(2)}%</td>
          <td class="mono">${c.rsi14} / ${c.adx14}</td>
          <td class="mono"><span class="bull">${fmtPrice(c.nearest_support)}</span> / <span class="bear">${fmtPrice(c.nearest_resistance)}</span></td>
          <td><span class="score-pill ${scoreCls}">${c.score}</span></td>
          <td><div class="signal-wrap">${(c.signals || []).slice(0, 3).map((t) => `<span class="signal-tag">${esc(t)}</span>`).join("")}</div></td>
        </tr>`;
      })
      .join("");
  } else if (regimeEl) {
    regimeEl.className = "regime-pill hidden mono";
    regimeEl.textContent = "";
    regimeEl.removeAttribute("title");
  }

  // Events
  const evBox = document.getElementById("event-feed");
  if (!d.events || d.events.length === 0) {
    evBox.innerHTML = `<div class="empty-state">暂无系统运行日志</div>`;
  } else {
    evBox.innerHTML = d.events
      .map(
        (ev) => `
      <div class="event-item">
        <div class="event-top">
          <span class="lvl-${esc(ev.level)}">[${esc(ev.category)}]</span>
          <span class="mono">${fmtTime(ev.timestamp)}</span>
        </div>
        <div>${esc(ev.message)}</div>
      </div>`
      )
      .join("");
  }
}

function drawEquityCurve(points) {
  const canvas = document.getElementById("equity-canvas");
  if (!canvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(300, rect.width);
  const H = 240;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const validPoints = (points || []).filter((p) => Number(p.equity) > 0);
  if (validPoints.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px Inter, sans-serif";
    ctx.fillText("暂无净值历史曲线", 20, H / 2);
    return;
  }

  const vals = validPoints.map((p) => Number(p.equity));
  if (vals.length === 1) vals.push(vals[0]);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const pad = Math.max((maxV - minV) * 0.18, maxV * 0.005, 10);
  const yMin = minV - pad;
  const yMax = maxV + pad;

  const left = 64, right = 18, top = 16, bottom = 26;
  const plotW = W - left - right;
  const plotH = H - top - bottom;

  // Grid & Y labels
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "11px JetBrains Mono, monospace";
  for (let i = 0; i <= 4; i++) {
    const y = top + (plotH * i) / 4;
    const val = yMax - ((yMax - yMin) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(W - right, y);
    ctx.stroke();
    ctx.fillText(`$${val.toFixed(0)}`, 6, y + 4);
  }

  const isUp = vals[vals.length - 1] >= vals[0];
  const strokeColor = isUp ? "#0ecb81" : "#f6465d";

  // Fill gradient
  const grad = ctx.createLinearGradient(0, top, 0, top + plotH);
  grad.addColorStop(0, isUp ? "rgba(14,203,129,0.22)" : "rgba(246,70,93,0.22)");
  grad.addColorStop(1, "rgba(14,203,129,0.0)");

  ctx.beginPath();
  vals.forEach((v, idx) => {
    const x = left + (plotW * idx) / (vals.length - 1);
    const y = top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.lineTo(W - right, top + plotH);
  ctx.lineTo(left, top + plotH);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();
}

function renderOpenPositions(positions, pending) {
  const box = document.getElementById("open-positions-list");
  if (!positions || positions.length === 0) {
    box.innerHTML = `<div class="empty-state">当前空仓。系统每小时自动巡检前 30 币种，或在触发异动时提前唤醒 AI 投委会。</div>`;
  } else {
    box.innerHTML = positions
      .map((p) => {
        const pnl = Number(p.unrealized_pnl || 0);
        const roi = p.margin_usdt > 0 ? (pnl / p.margin_usdt) * 100 : 0;
        return `
        <div class="pos-card">
          <div class="pos-head">
            <div class="pos-sym mono">
              <span>${esc(p.symbol)}</span>
              <span class="side-tag side-${esc(p.side)}">${esc(p.side)} ${p.leverage}x</span>
              ${p.breakeven_moved ? `<span class="badge-inline ok">已移保本损</span>` : ""}
            </div>
            <button class="btn btn-danger btn-sm" onclick="closePosition(${p.id})">市价平仓</button>
          </div>
          <div class="pos-kv-grid mono">
            <div><div class="kv-k">开仓均价</div><div class="kv-v">${fmtPrice(p.entry_price)}</div></div>
            <div><div class="kv-k">最新标记价</div><div class="kv-v">${fmtPrice(p.mark_price)}</div></div>
            <div><div class="kv-k">未实现盈亏</div><div class="kv-v ${pnl >= 0 ? "bull" : "bear"}">${fmtSignedUSD(pnl)} (${roi >= 0 ? "+" : ""}${roi.toFixed(1)}%)</div></div>
            <div><div class="kv-k">策略模式</div><div class="kv-v">${esc(p.strategy)}</div></div>
            <div><div class="kv-k">占用保证金</div><div class="kv-v">${fmtUSD(p.margin_usdt)}</div></div>
            <div><div class="kv-k">预计盈亏比</div><div class="kv-v">${Number(p.rr_ratio || 0).toFixed(2)}:1</div></div>
          </div>
          <div class="price-track mono">
            <span class="bear">SL ${fmtPrice(p.stop_loss)}</span>
            <span>入场 ${fmtPrice(p.entry_price)}</span>
            <span class="bull">TP1 ${fmtPrice(p.tp1_price)}${p.tp1_hit ? " ✓" : ""}</span>
            <span class="bull">TP2 ${fmtPrice(p.tp2_price)}</span>
          </div>
        </div>`;
      })
      .join("");
  }

  const ptbody = document.getElementById("pending-orders-tbody");
  if (!pending || pending.length === 0) {
    ptbody.innerHTML = `<tr><td colspan="7" class="empty-cell">当前无限价挂单</td></tr>`;
  } else {
    ptbody.innerHTML = pending
      .map(
        (o) => `
      <tr>
        <td class="mono"><strong>${esc(o.symbol)}</strong> <span class="side-tag side-${esc(o.side)}">${esc(o.side)}</span></td>
        <td>${esc(o.strategy)}</td>
        <td class="mono">${fmtPrice(o.limit_price)}</td>
        <td class="mono"><span class="bear">${fmtPrice(o.stop_loss)}</span> / <span class="bull">${fmtPrice(o.tp1_price)}</span> / <span class="bull">${fmtPrice(o.tp2_price)}</span></td>
        <td class="mono">${o.leverage}x · ${fmtUSD(o.notional_usdt)}</td>
        <td class="mono">${fmtTime(o.expires_at)}</td>
        <td><button class="btn btn-secondary btn-sm" onclick="cancelOrder(${o.id})">撤单</button></td>
      </tr>`
      )
      .join("");
  }
}

function renderHistory(data) {
  const tbody = document.getElementById("closed-trades-tbody");
  const closed = data.closed_positions || [];
  if (closed.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">暂无已平仓历史</td></tr>`;
  } else {
    tbody.innerHTML = closed
      .map((p) => {
        const net = Number(p.realized_pnl || 0) - Number(p.funding_paid || 0);
        return `
        <tr>
          <td class="mono"><strong>${esc(p.symbol)}</strong> <span class="side-tag side-${esc(p.side)}">${esc(p.side)}</span></td>
          <td>${esc(p.strategy)}</td>
          <td class="mono">${fmtPrice(p.entry_price)} → ${fmtPrice(p.mark_price)}</td>
          <td class="mono ${net >= 0 ? "bull" : "bear"}" style="font-weight:600">${fmtSignedUSD(net)}</td>
          <td>${esc(p.close_reason || "--")}${p.settlement_status === "estimated" ? " · 金额待核对" : ""}</td>
        </tr>`;
      })
      .join("");
  }

  const lbox = document.getElementById("lessons-list");
  const lessons = data.lessons || [];
  if (lessons.length === 0) {
    lbox.innerHTML = `<div class="empty-state">每笔交易结束后，系统会自动沉淀盈亏原因供大总管学习避坑。</div>`;
  } else {
    lbox.innerHTML = lessons
      .map(
        (l) => `
      <div class="lesson-item">
        <div class="event-top">
          <span class="mono ${l.pnl_usdt >= 0 ? "bull" : "bear"}">${esc(l.outcome)} · ${fmtSignedUSD(l.pnl_usdt)}</span>
          <span class="mono">${fmtTime(l.created_at)}</span>
        </div>
        <div>${esc(l.lesson_summary)}</div>
      </div>`
      )
      .join("");
  }
}

/* ---- AI Committee Live Room ---- */
function renderSessions() {
  const listEl = document.getElementById("session-list");
  if (!STATE.sessions.length) {
    listEl.innerHTML = `<div class="empty-state">暂无会诊记录，点击右上角按钮立即演练一次！</div>`;
    return;
  }

  listEl.innerHTML = STATE.sessions
    .map((s) => {
      const actColor = s.action === "OPEN_LONG" ? "bull" : s.action === "OPEN_SHORT" ? "bear" : "muted";
      return `
      <button class="session-item ${s.id === STATE.selectedSessionId ? "active" : ""}" onclick="selectSession(${s.id})">
        <div class="event-top">
          <span class="mono">#${s.id} · ${esc(s.trigger_type)}</span>
          <span class="mono">${fmtTime(s.created_at)}</span>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px;">
          <strong class="mono ${actColor}">${esc(s.action)} ${esc(s.chosen_symbol || "")}</strong>
          <span class="badge-inline ${s.risk_passed ? "ok" : ""}">${s.risk_passed ? "风控通过" : "风控拦截"}</span>
        </div>
        <div class="muted" style="font-size:11.5px;margin-top:4px;">${esc(s.selected_strategy || "--")} · 耗时 ${(s.latency_ms / 1000).toFixed(1)}s</div>
      </button>`;
    })
    .join("");

  const cur = STATE.sessions.find((s) => s.id === STATE.selectedSessionId) || STATE.sessions[0];
  renderSessionDetail(cur);
}

window.selectSession = function (id) {
  STATE.selectedSessionId = id;
  renderSessions();
};

function technicalInputLabel(report) {
  if (report?.image_sent === true) return "已发送 K 线图";
  if (report?.image_sent === false || report?.vision_degraded) return "仅发送指标";
  return "K 线参考图";
}

function renderTechnicalReport(tech, focusSym, model) {
  const report = tech[focusSym];
  const failed = !report || report.degraded || report.parse_error;
  const warnings = Object.entries(tech)
    .filter(([sym, r]) => sym !== focusSym && (r?.degraded || r?.parse_error))
    .map(([sym, r]) => `<div class="bear">${esc(sym)} 无有效报告 · ${esc(r.validation_error || "解析失败")}</div>`)
    .join("");
  return `
    <div class="agent-role">1. 技术与点位分析师
      <span class="agent-model-tag">${esc(report?.model_used || model || "")}</span>
      ${failed ? '<span class="bear">⚠ 无有效报告</span>' : ""}
    </div>
    <div class="agent-body">
      ${failed ? `<strong>${esc(focusSym)}：</strong>${esc(report?.validation_error || report?.summary || "未收到该币种报告")}<br/>
        <span class="bear">本轮无有效技术评分，禁止新开仓。</span>` : `
        <strong>方向偏向：</strong>${esc(report.bias || "--")} (评分 ${esc(String(report.tech_score ?? "--"))})<br/>
        <strong>技术形态：</strong>${esc(report.chart_pattern || "--")}<br/>
        <strong>理想入场区：</strong>${esc(report.ideal_entry_zone || "--")}<br/>
        <strong>结论：</strong>${esc(report.summary || "--")}`}
      ${report?.retry_reason ? `<div class="muted">首次${esc(report.retry_reason)} · ${failed ? "重试未通过" : "重试校验通过"}</div>` : ""}
      ${warnings}
    </div>`;
}

function renderSessionDetail(s) {
  const box = document.getElementById("session-detail");
  if (!s) return;

  const dec = s.chief_decision || {};
  const charts = s.chart_paths || {};
  const tech = s.technical_reports || {};
  const deriv = s.derivatives_reports || {};
  const news = s.news_report || {};
  const chal = s.challenger_report || {};
  const audit = s.risk_audit || {};
  const models = s.models_used || {};
  const focusSym = s.chosen_symbol || (s.candidate_symbols || [])[0] || "";

  const chartCards = Object.entries(charts)
    .map(
      ([sym, url]) => `
    <div class="chart-thumb" onclick="openChartModal('${esc(url)}')">
      <img src="${esc(url)}" alt="${esc(sym)} 4H+1H 双周期 K 线图" loading="lazy" />
      <div class="chart-caption">
        <span class="mono"><strong>${esc(sym)}</strong> · ${technicalInputLabel(tech[sym])}</span>
        <span>点击放大查看</span>
      </div>
    </div>`
    )
    .join("");

  const techModels = [...new Set(Object.values(tech).map(r => r?.model_used).filter(Boolean))];
  const derivFocus = deriv[focusSym] || Object.values(deriv)[0] || {};

  const checksHtml = (audit.checks || [])
    .map(
      (c) => `
    <div class="audit-row">
      <span><strong>${esc(c.name)}</strong> · <span class="muted">${esc(c.detail)}</span></span>
      <span class="mono ${c.passed ? "bull" : "bear"}">${c.passed ? "✓ 通过" : "✕ 拦截"}</span>
    </div>`
    )
    .join("");

  box.innerHTML = `
    <div class="panel">
      <div class="panel-header">
        <div>
          <h3>会诊 #${s.id} 最终决议：<span class="mono accent-gold">${esc(s.action)} ${esc(s.chosen_symbol || "")}</span></h3>
          <p class="muted">行情定性：<strong>${esc(dec.market_regime || "--")}</strong> · 选用策略：<strong>${esc(dec.selected_strategy || "--")}</strong> · 信心度：<strong class="mono">${dec.confidence || 0}/100</strong></p>
        </div>
        <span class="badge-inline ${s.risk_passed ? "ok" : ""}" style="font-size:12px;padding:4px 10px;">${s.risk_passed ? "硬风控审核通过" : "硬风控已拦截"}</span>
      </div>
      <div class="price-track mono" style="margin-bottom:12px;">
        <span>下单方式: ${esc(dec.order_type || "--")}</span>
        <span>入场价: ${fmtPrice(dec.entry_price)}</span>
        <span class="bear">止损 SL: ${fmtPrice(dec.stop_loss)}</span>
        <span class="bull">TP1: ${fmtPrice(dec.take_profit_1)}</span>
        <span class="bull">TP2: ${fmtPrice(dec.take_profit_2)}</span>
      </div>
      <div class="agent-body" style="background:var(--bg-elevated);padding:12px 14px;border-radius:6px;margin-bottom:10px;">
        <strong>大总管决策理由：</strong>${esc(dec.reasoning || "--")}<br/>
        <strong>执行结果：</strong><span class="accent-gold">${esc(s.execution_summary || "--")}</span>
      </div>
    </div>

    ${chartCards ? `
    <div class="panel">
      <div class="panel-header">
        <h3>多周期 K 线图（4H 大趋势 + 1H 点位与支撑阻力）</h3>
        <span class="panel-meta mono">${esc(techModels.join(" · ") || models.technical_vision || "")}</span>
      </div>
      <div class="chart-gallery">${chartCards}</div>
    </div>` : ""}

    <div class="panel">
      <div class="panel-header">
        <h3>5 位智能体投委会辩论实录（焦点标的：${esc(focusSym || "--")}）</h3>
        <span class="panel-meta mono">总 Token: ${(s.token_usage || {}).total_tokens || 0}</span>
      </div>
      <div class="agent-grid">
        <div class="agent-card">
          ${renderTechnicalReport(tech, focusSym, models.technical_vision)}
        </div>
        <div class="agent-card">
          <div class="agent-role">2. 合约资金与流通分析师 <span class="agent-model-tag">${esc(models.derivatives_flow || "")}</span></div>
          <div class="agent-body">
            <strong>资金偏向：</strong>${esc(derivFocus.flow_bias || "--")} · 拥挤风险：${esc(derivFocus.crowding_risk || "--")}<br/>
            <strong>OI 与费率：</strong>${esc(derivFocus.oi_interpretation || "--")}<br/>
            <strong>流通结构：</strong>${esc(derivFocus.tokenomics_note || "--")}<br/>
            <strong>结论：</strong>${esc(derivFocus.summary || "--")}
          </div>
        </div>
        <div class="agent-card">
          <div class="agent-role">3. 外部新闻与宏观分析师 <span class="agent-model-tag">${esc(models.news_macro || "")}</span></div>
          <div class="agent-body">
            <strong>宏观状态：</strong>${esc(news.macro_regime || "--")} · 情绪分：${news.sentiment_score ?? 0}<br/>
            <strong>事件警告：</strong>${esc(news.event_risk_warning || "无")}<br/>
            <strong>总结：</strong>${esc(news.summary || "--")}
          </div>
        </div>
        <div class="agent-card">
          <div class="agent-role">4. 风险挑刺员（魔鬼代言人） <span class="agent-model-tag">${esc(models.risk_challenger || "")}</span>${chal.degraded || chal.parse_error ? ' <span class="bear">⚠ 解析失败默认EXTREME（非真实评级）</span>' : ""}</div>
          <div class="agent-body">
            <strong>风险评级：</strong><span class="bear">${esc(chal.overall_risk_level || "--")}</span><br/>
            <strong>核心隐患：</strong>${(chal.top_threats || []).map((t) => `• ${esc(t)}`).join("<br/>") || "--"}<br/>
            <strong>忠告：</strong>${esc(chal.recommended_caution || "--")}
          </div>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h3>硬代码风控官逐项安检清单（AI 无法绕过）</h3>
        <span class="panel-meta ${s.risk_passed ? "bull" : "bear"}">${s.risk_passed ? "全部红线通过" : esc(audit.rejection_reason || "拦截")}</span>
      </div>
      <div class="audit-list">${checksHtml || `<div class="muted">无安检项</div>`}</div>
    </div>
  `;
}

/* ---- Forms Hydration ---- */
function updateSizingModeUI() {
  const mode = document.getElementById("position_sizing_mode")?.value || "risk_based";
  const isFixed = mode === "fixed_margin";
  document.querySelectorAll(".sizing-fixed-field").forEach((el) => el.classList.toggle("hidden", !isFixed));
  document.querySelectorAll(".sizing-risk-field").forEach((el) => el.classList.toggle("hidden", isFixed));
  const preview = document.getElementById("sizing-preview-box");
  if (!preview) return;
  preview.classList.toggle("hidden", !isFixed);
  if (isFixed) {
    const eq = Number(STATE.dashboard?.account?.equity || 100);
    const pct = Number(document.getElementById("fixed_margin_pct")?.value || 10);
    const lev = Number(document.getElementById("fixed_leverage")?.value || 20);
    const margin = (eq * pct) / 100;
    const notional = margin * lev;
    const maxSl = Math.min(8.0, Number(((100 / Math.max(lev, 1)) * 0.78).toFixed(2)));
    const estRisk2 = Math.min(margin, notional * 0.025);
    preview.innerHTML = `<strong>实时算仓预览（按当前总权益 ${fmtUSD(eq)}）：</strong> 每单投入逐仓保证金 <span class="mono accent-gold">${fmtUSD(margin)}</span>（${pct}%） × <span class="mono accent-gold">${lev}x</span> = 名义仓位 <span class="mono">${fmtUSD(notional)}</span>；防爆仓护盾会自动把止损锁在 <span class="mono bull">≤ ${maxSl}%</span>（远早于约 ${(100 / Math.max(lev, 1) * 0.9).toFixed(1)}% 强平线），常规 2.5% 止损约亏 <span class="mono">${fmtUSD(estRisk2)}</span>。`;
  }
}

function hydrateSettingsForms(s) {
  // Risk form
  const r = s.risk;
  let activeProfile = s.trading?.active_system_profile || "";
  if (!activeProfile && r.position_sizing_mode === "risk_based" && Number(r.risk_per_trade_pct) === 2 && Number(r.min_rr_ratio) >= 2) {
    activeProfile = "pro_high_rr_riskbased";
  } else if (!activeProfile && r.position_sizing_mode === "fixed_margin") {
    if (Number(r.fixed_leverage) === 10 && s.trading?.indicator_execution_mode === "smart_tiered") activeProfile = "pro_steady_10x";
    else if (Number(r.fixed_leverage) === 8 && s.trading?.indicator_execution_mode === "strict_confluence") activeProfile = "pro_sniper_8x";
    else if (Number(r.fixed_leverage) === 15 && s.trading?.indicator_execution_mode === "smart_tiered") activeProfile = "pro_growth_15x";
  }
  document.querySelectorAll(".system-profile-card").forEach((c) => c.classList.toggle("active", c.dataset.profile === activeProfile));
  const modeSel = document.getElementById("position_sizing_mode");
  if (modeSel) modeSel.value = r.position_sizing_mode || "risk_based";
  ["fixed_margin_pct", "fixed_leverage", "risk_per_trade_pct", "max_leverage", "max_open_positions", "max_same_dir_risk_pct", "daily_loss_limit_pct", "max_consecutive_losses", "min_rr_ratio", "tp1_close_ratio", "symbol_loss_cooldown_hours"].forEach((k) => {
    const el = document.getElementById(k);
    if (el && r[k] !== undefined) el.value = r[k];
  });
  ["auto_breakeven_after_tp1", "trailing_stop_after_tp1", "btc_trend_guard_enabled", "volatility_auto_deleverage", "funding_guard_enabled", "macro_blackout_enabled"].forEach((k) => {
    const el = document.getElementById(k);
    if (el) el.checked = Boolean(r[k]);
  });
  updateSizingModeUI();

  // LLM form
  const l = s.llm;
  document.getElementById("llm_profile").value = l.profile;
  document.getElementById("vision_enabled").checked = Boolean(l.vision_enabled);
  setSecretBadge("badge-gemini-key", l.gemini_api_key_configured, l.gemini_api_key);
  setSecretBadge("badge-deepseek-key", l.deepseek_api_key_configured, l.deepseek_api_key);
  setSecretBadge("badge-openrouter-key", l.openrouter_api_key_configured, l.openrouter_api_key);
  document.getElementById("deepseek_chief_mode").value = l.deepseek_chief_mode || "balanced";
  renderAgentRoutes(l.routes);

  // Trading form
  const t = s.trading;
  document.getElementById("trading_mode").value = t.mode;
  document.getElementById("top_n_market_cap").value = t.top_n_market_cap;
  document.getElementById("radar_top_k").value = t.radar_top_k;
  const rInt = document.getElementById("radar_interval_minutes");
  if (rInt) rInt.value = t.radar_interval_minutes ?? 15;
  document.getElementById("committee_interval_minutes").value = t.committee_interval_minutes;
  document.getElementById("limit_order_expiry_hours").value = t.limit_order_expiry_hours;
  const dtb = document.getElementById("daily_token_budget");
  if (dtb) dtb.value = t.daily_token_budget ?? 0;
  const aggSel = document.getElementById("ai_aggression");
  if (aggSel) aggSel.value = t.ai_aggression || "active";
  const indMode = document.getElementById("indicator_execution_mode");
  if (indMode) indMode.value = t.indicator_execution_mode || "smart_tiered";
  const indInt = document.getElementById("indicator_scan_interval_minutes");
  if (indInt) indInt.value = String(t.indicator_scan_interval_minutes || 5);
  [
    "indicator_engine_enabled",
    "regime_filter_enabled",
    "strat_boll_reversion",
    "strat_macd_zero_cross",
    "strat_macd_zero_breakout",
    "strat_rsi_wick_reversal",
    "strat_supertrend_kdj",
    "strat_squeeze_breakout",
    "strat_holy_grail_pullback",
    "strat_sfp_sweep",
  ].forEach((k) => {
    const el = document.getElementById(k);
    if (el) el.checked = t[k] !== undefined ? Boolean(t[k]) : true;
  });
  const gInt = document.getElementById("position_guard_interval_minutes");
  if (gInt) gInt.value = String(t.position_guard_interval_minutes || 5);
  const gEn = document.getElementById("position_guard_enabled");
  if (gEn) gEn.checked = Boolean(t.position_guard_enabled);
  const gFast = document.getElementById("position_guard_fast_trigger");
  if (gFast) gFast.checked = Boolean(t.position_guard_fast_trigger);
  const gRev = document.getElementById("position_guard_allow_reverse");
  if (gRev) gRev.checked = Boolean(t.position_guard_allow_reverse);
  const gBadge = document.getElementById("guard-status-badge");
  if (gBadge) {
    if (!t.position_guard_enabled) {
      gBadge.className = "badge-inline";
      gBadge.textContent = "持仓 AI 哨兵: 已关闭";
    } else {
      gBadge.className = "badge-inline ok";
      gBadge.textContent = `持仓 AI 哨兵: 每 ${t.position_guard_interval_minutes || 5}m${t.position_guard_fast_trigger ? " + 1m 急变唤醒" : ""}${t.position_guard_allow_reverse ? " · 允许反手" : " · 仅平仓/锁盈"}`;
    }
  }
  document.getElementById("live_confirmed").checked = Boolean(t.live_confirmed);
  setSecretBadge("badge-bn-live", t.binance_api_key_configured, t.binance_api_key);

  // Notify form
  const n = s.notify;
  document.getElementById("feishu_webhook_url").value = n.feishu_webhook_url || "";
  document.getElementById("wecom_webhook_url").value = n.wecom_webhook_url || "";

  // Security password lock panel
  const pwEnabled = Boolean(s.security?.password_enabled);
  const lockBadge = document.getElementById("badge-security-lock");
  if (lockBadge) {
    lockBadge.className = `badge-inline ${pwEnabled ? "ok" : ""}`;
    lockBadge.textContent = pwEnabled ? "已开启密码锁（外网已保护）" : "未开启密码锁";
  }
  document.getElementById("current-pw-wrap")?.classList.toggle("hidden", !pwEnabled);
  document.getElementById("btn-logout-now")?.classList.toggle("hidden", !pwEnabled);
}

function setSecretBadge(id, ok, masked) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = `badge-inline ${ok ? "ok" : ""}`;
  el.textContent = ok ? `已配置 (${masked})` : "未配置";
}

function renderAgentRoutes(routes) {
  const grid = document.getElementById("agent-routes-grid");
  grid.innerHTML = AGENT_META.map((a) => {
    const rt = (routes && routes[a.key]) || { provider: "gemini", model: "gemini-2.5-flash" };
    return `
      <div class="route-row" data-agent="${a.key}">
        <span class="route-label">${a.label}</span>
        <select class="route-provider" data-agent="${a.key}">
          <option value="gemini" ${rt.provider === "gemini" ? "selected" : ""}>Gemini</option>
          <option value="deepseek" ${rt.provider === "deepseek" ? "selected" : ""}>DeepSeek</option>
          <option value="openrouter" ${rt.provider === "openrouter" ? "selected" : ""}>OpenRouter</option>
        </select>
        <input type="text" class="route-model mono" data-agent="${a.key}" value="${esc(rt.model)}" />
      </div>`;
  }).join("");

  grid.querySelectorAll(".route-provider").forEach((sel) => {
    sel.addEventListener("change", () => {
      const agent = sel.dataset.agent;
      const inp = grid.querySelector(`.route-model[data-agent="${agent}"]`);
      const list = MODEL_SUGGESTIONS[sel.value] || [];
      if (list.length && inp) {
        inp.value = agent === "chief_trader" && list[1] ? list[1] : list[0];
      }
      document.getElementById("llm_profile").value = "custom";
    });
  });
}

/* ---- Actions ---- */
window.openChartModal = function (url) {
  document.getElementById("modal-img").src = url;
  document.getElementById("chart-modal").classList.remove("hidden");
};

window.closePosition = async function (id) {
  if (!confirm("确定立即按当前市价平掉该持仓吗？")) return;
  try {
    const res = await api(`/api/actions/close-position/${id}`, { method: "POST" });
    showToast(res.result?.summary || "平仓完成");
    await refreshDashboard();
    await loadHistory();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.cancelOrder = async function (id) {
  try {
    await api(`/api/actions/cancel-order/${id}`, { method: "POST" });
    showToast("挂单已撤销");
    await refreshDashboard();
  } catch (err) {
    showToast(err.message, true);
  }
};

async function runCommittee(demoMode) {
  const btns = ["btn-run-demo", "btn-run-full-cycle", "btn-committee-demo", "btn-committee-live"]
    .map((id) => document.getElementById(id))
    .filter(Boolean);
  btns.forEach((b) => (b.disabled = true));
  showToast(demoMode ? "正在抓取行情、绘制 4H+1H K 线图并运行 5 智能体演示演练..." : "正在运行多智能体会诊，请稍候…");
  try {
    const res = await api("/api/actions/committee", {
      method: "POST",
      body: JSON.stringify({ demo_mode: demoMode }),
    });
    const r = res.result;
    showToast(`会诊 #${r.session_id} 完成：${r.execution_summary}`);
    STATE.selectedSessionId = r.session_id;
    await refreshDashboard();
    await loadSessions();
    switchTab("committee");
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btns.forEach((b) => (b.disabled = false));
  }
}

async function runFullCycle() {
  const btns = ["btn-run-full-cycle", "btn-run-demo", "btn-committee-live"]
    .map((id) => document.getElementById(id))
    .filter(Boolean);
  btns.forEach((b) => (b.disabled = true));
  showToast("全流程巡检已启动：1.全网市值雷达 → 2.八大战法指标直驱 → 3.五智能体 AI 会诊...");
  try {
    const res = await api("/api/actions/full-cycle", { method: "POST" });
    const r = res.result || {};
    showToast(r.summary || "全流程巡检完成", Boolean(r.llm_error || r.skipped_reason));
    if (r.session_id) STATE.selectedSessionId = r.session_id;
    await refreshDashboard();
    if (r.session_id) await loadSessions();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btns.forEach((b) => (b.disabled = false));
  }
}

/* ---- Event Listeners ---- */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.addEventListener("click", () => switchTab(b.dataset.tab));
  });

  document.getElementById("mobile-menu-btn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  document.getElementById("modal-close").addEventListener("click", () => document.getElementById("chart-modal").classList.add("hidden"));
  document.getElementById("modal-backdrop").addEventListener("click", () => document.getElementById("chart-modal").classList.add("hidden"));

  document.getElementById("btn-run-full-cycle")?.addEventListener("click", () => runFullCycle());

  document.querySelectorAll(".topn-quick-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const topN = Number(btn.dataset.topn);
      btn.disabled = true;
      showToast(`正在切换为市值前 ${topN}（剔除稳定币）并重新扫描...`);
      try {
        await api("/api/settings", { method: "POST", body: JSON.stringify({ trading: { top_n_market_cap: topN } }) });
        const res = await api("/api/actions/radar", { method: "POST" });
        showToast(`已切换为市值前 ${topN}：本次扫描 ${res.scan.universe_size} 个币种`);
        await refreshDashboard(true);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false;
      }
    });
  });

  document.getElementById("btn-run-demo")?.addEventListener("click", () => runCommittee(true));
  document.getElementById("btn-committee-demo")?.addEventListener("click", () => runCommittee(true));
  document.getElementById("btn-committee-live")?.addEventListener("click", () => runCommittee(false));

  document.getElementById("btn-toggle-pause").addEventListener("click", async () => {
    const currentlyPaused = STATE.dashboard?.settings?.trading?.paused || false;
    try {
      await api("/api/actions/pause", { method: "POST", body: JSON.stringify({ paused: !currentlyPaused }) });
      showToast(!currentlyPaused ? "已暂停自动开单（现有止损保护继续生效）" : "已恢复 24/7 自动运行");
      await refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-emergency-close").addEventListener("click", async () => {
    if (!confirm("紧急安全确认：这将立即按市价平掉所有活跃持仓、撤销所有限价挂单，并暂停自动交易。确定执行？")) return;
    const status = document.getElementById("close-status");
    const button = document.getElementById("btn-emergency-close");
    button.disabled = true;
    status.hidden = false;
    status.textContent = "正在核对仓位与挂单…";
    try {
      const res = await api("/api/actions/emergency-close-all", { method: "POST" });
      const failed = res.errors || [];
      const counts = `已确认平仓 ${res.confirmed ?? 0} 笔，撤单 ${res.cancelled ?? 0} 笔`;
      if (res.ok !== true || failed.length) {
        const details = failed.map(r => `${r.symbol || "账户"} ${r.error}`).join(" · ");
        status.textContent = `全平未确认！${counts}，异常 ${failed.length} 项。请立即核查交易所仓位与挂单。${details}`;
        showToast(status.textContent, true);
      } else {
        status.hidden = true;
        showToast(`紧急全平完成，${counts}，自动交易已暂停。`);
      }
      await Promise.allSettled([refreshDashboard(), loadHistory()]);
    } catch (err) {
      status.textContent = `全平结果未知，请立即核查交易所。 ${err.message}`;
      showToast(status.textContent, true);
    } finally {
      button.disabled = false;
    }
  });

  document.getElementById("btn-clear-halt").addEventListener("click", async () => {
    try {
      await api("/api/actions/clear-halt", { method: "POST" });
      showToast("已人工解除风控熔断与连亏冷静期");
      await refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-reset-paper").addEventListener("click", async () => {
    const val = prompt("请输入重置后的模拟盘初始资金 (USDT)：", "10000");
    if (!val) return;
    const num = Number(val);
    if (!Number.isFinite(num) || num < 100) return showToast("请输入大于 100 的数字", true);
    try {
      await api("/api/actions/reset-paper", { method: "POST", body: JSON.stringify({ initial_balance: num }) });
      showToast(`模拟盘已重置为 $${num.toLocaleString()} USDT`);
      await refreshDashboard();
      await loadHistory();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Turnkey Full-System Pro Profiles (1-click syncs Risk + Trading + Indicator + Guard)
  document.querySelectorAll(".system-profile-card").forEach((card) => {
    card.addEventListener("click", async () => {
      const profileId = card.dataset.profile;
      card.disabled = true;
      showToast("正在一键套用整套风控与策略方案（保留原有 API Key 与实盘模式）...");
      try {
        const res = await api("/api/actions/apply-system-profile", {
          method: "POST",
          body: JSON.stringify({ profile_id: profileId }),
        });
        showToast(res.message || "整套方案已一键生效！");
        await refreshDashboard(true);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        card.disabled = false;
      }
    });
  });

  // Position Sizing Mode live UI switcher & formula preview listeners
  ["position_sizing_mode", "fixed_margin_pct", "fixed_leverage"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener(id === "position_sizing_mode" ? "change" : "input", updateSizingModeUI);
  });

  // Save custom Risk Form
  document.getElementById("risk-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const risk = {
      preset: "custom",
      position_sizing_mode: document.getElementById("position_sizing_mode").value,
      fixed_margin_pct: Number(document.getElementById("fixed_margin_pct").value),
      fixed_leverage: Number(document.getElementById("fixed_leverage").value),
      risk_per_trade_pct: Number(document.getElementById("risk_per_trade_pct").value),
      max_leverage: Number(document.getElementById("max_leverage").value),
      max_open_positions: Number(document.getElementById("max_open_positions").value),
      max_same_dir_risk_pct: Number(document.getElementById("max_same_dir_risk_pct").value),
      daily_loss_limit_pct: Number(document.getElementById("daily_loss_limit_pct").value),
      max_consecutive_losses: Number(document.getElementById("max_consecutive_losses").value),
      min_rr_ratio: Number(document.getElementById("min_rr_ratio").value),
      tp1_close_ratio: Number(document.getElementById("tp1_close_ratio").value),
      symbol_loss_cooldown_hours: Number(document.getElementById("symbol_loss_cooldown_hours")?.value ?? 4),
      auto_breakeven_after_tp1: document.getElementById("auto_breakeven_after_tp1").checked,
      trailing_stop_after_tp1: Boolean(document.getElementById("trailing_stop_after_tp1")?.checked),
      btc_trend_guard_enabled: Boolean(document.getElementById("btc_trend_guard_enabled")?.checked),
      volatility_auto_deleverage: Boolean(document.getElementById("volatility_auto_deleverage")?.checked),
      funding_guard_enabled: Boolean(document.getElementById("funding_guard_enabled")?.checked),
      macro_blackout_enabled: document.getElementById("macro_blackout_enabled").checked,
    };
    try {
      await api("/api/settings", { method: "POST", body: JSON.stringify({ risk, trading: { active_system_profile: "" } }) });
      showToast(
        risk.position_sizing_mode === "fixed_margin"
          ? `已启用固定投入模式：每次 ${risk.fixed_margin_pct}% 本金 × ${risk.fixed_leverage}x 逐仓`
          : "自定义风控红线已保存生效"
      );
      await refreshDashboard(true);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // LLM Profile change auto-populates route fields
  document.getElementById("llm_profile").addEventListener("change", (e) => {
    const prof = e.target.value;
    const map = STATE.dashboard?.llm_profiles?.[prof];
    if (map) renderAgentRoutes(map);
  });

  // Save LLM Form
  document.getElementById("llm-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const routes = {};
    document.querySelectorAll(".route-row").forEach((row) => {
      const key = row.dataset.agent;
      routes[key] = {
        provider: row.querySelector(".route-provider").value,
        model: row.querySelector(".route-model").value.trim(),
        temperature: key === "chief_trader" ? 0.15 : 0.2,
      };
    });
    const llmPatch = {
      profile: document.getElementById("llm_profile").value,
      vision_enabled: document.getElementById("vision_enabled").checked,
      deepseek_chief_mode: document.getElementById("deepseek_chief_mode").value,
      routes,
    };
    const gk = document.getElementById("gemini_api_key").value.trim();
    const dk = document.getElementById("deepseek_api_key").value.trim();
    const ok = document.getElementById("openrouter_api_key").value.trim();
    if (gk) llmPatch.gemini_api_key = gk;
    if (dk) llmPatch.deepseek_api_key = dk;
    if (ok) llmPatch.openrouter_api_key = ok;

    try {
      await api("/api/settings", { method: "POST", body: JSON.stringify({ llm: llmPatch }) });
      document.getElementById("gemini_api_key").value = "";
      document.getElementById("deepseek_api_key").value = "";
      document.getElementById("openrouter_api_key").value = "";
      showToast("模型与 K 线视觉配置已保存");
      await refreshDashboard(true);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Save Trading Form
  document.getElementById("trading-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const trading = {
      mode: document.getElementById("trading_mode").value,
      top_n_market_cap: Number(document.getElementById("top_n_market_cap").value),
      radar_top_k: Number(document.getElementById("radar_top_k").value),
      radar_interval_minutes: Number(document.getElementById("radar_interval_minutes")?.value || 15),
      committee_interval_minutes: Number(document.getElementById("committee_interval_minutes").value),
      limit_order_expiry_hours: Number(document.getElementById("limit_order_expiry_hours").value),
      daily_token_budget: Math.max(0, Number(document.getElementById("daily_token_budget")?.value || 0)),
      ai_aggression: document.getElementById("ai_aggression")?.value || "active",
      indicator_engine_enabled: Boolean(document.getElementById("indicator_engine_enabled")?.checked),
      regime_filter_enabled: Boolean(document.getElementById("regime_filter_enabled")?.checked),
      indicator_execution_mode: document.getElementById("indicator_execution_mode")?.value || "smart_tiered",
      indicator_scan_interval_minutes: Number(document.getElementById("indicator_scan_interval_minutes")?.value || 5),
      strat_boll_reversion: Boolean(document.getElementById("strat_boll_reversion")?.checked),
      strat_macd_zero_cross: Boolean(document.getElementById("strat_macd_zero_cross")?.checked),
      strat_macd_zero_breakout: Boolean(document.getElementById("strat_macd_zero_breakout")?.checked),
      strat_rsi_wick_reversal: Boolean(document.getElementById("strat_rsi_wick_reversal")?.checked),
      strat_supertrend_kdj: Boolean(document.getElementById("strat_supertrend_kdj")?.checked),
      strat_squeeze_breakout: Boolean(document.getElementById("strat_squeeze_breakout")?.checked),
      strat_holy_grail_pullback: Boolean(document.getElementById("strat_holy_grail_pullback")?.checked),
      strat_sfp_sweep: Boolean(document.getElementById("strat_sfp_sweep")?.checked),
      position_guard_enabled: Boolean(document.getElementById("position_guard_enabled")?.checked),
      position_guard_interval_minutes: Number(document.getElementById("position_guard_interval_minutes")?.value || 5),
      position_guard_fast_trigger: Boolean(document.getElementById("position_guard_fast_trigger")?.checked),
      position_guard_allow_reverse: Boolean(document.getElementById("position_guard_allow_reverse")?.checked),
      live_confirmed: document.getElementById("live_confirmed").checked,
    };
    for (const id of ["binance_api_key", "binance_api_secret"]) {
      const el = document.getElementById(id);
      const val = el ? el.value.trim() : "";
      if (val) trading[id] = val;
    }
    try {
      await api("/api/settings", { method: "POST", body: JSON.stringify({ trading }) });
      showToast("交易模式与持仓哨兵参数已保存生效");
      await refreshDashboard(true);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-cleanup-orphans")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    showToast("正在扫描并彻底清理币安已平仓币种的残留止盈/止损条件单...");
    try {
      const res = await api("/api/actions/cleanup-orphan-orders", { method: "POST" });
      showToast(res.result?.summary || "残留挂单巡检完成");
      await refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("btn-guard-positions")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    showToast("持仓 AI 哨兵正在扫描当前持仓币种的 5m/15m 盘口与 BTC 联动...");
    try {
      const res = await api("/api/actions/guard-positions", { method: "POST" });
      showToast(res.result?.summary || "持仓体检完成");
      await refreshDashboard();
      await loadHistory();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  });

  // Save Notify Form
  document.getElementById("notify-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const notify = {
      feishu_webhook_url: document.getElementById("feishu_webhook_url").value.trim(),
      wecom_webhook_url: document.getElementById("wecom_webhook_url").value.trim(),
    };
    const fs = document.getElementById("feishu_secret").value.trim();
    const pp = document.getElementById("pushplus_token").value.trim();
    if (fs) notify.feishu_secret = fs;
    if (pp) notify.pushplus_token = pp;
    try {
      await api("/api/settings", { method: "POST", body: JSON.stringify({ notify }) });
      showToast("通知通道配置已保存");
      await refreshDashboard(true);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-test-notify").addEventListener("click", async () => {
    try {
      const res = await api("/api/actions/test-notify", { method: "POST" });
      showToast(res.result.sent ? "测试消息已发出，请查看飞书/微信！" : res.result.detail, !res.result.sent);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-test-binance").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    showToast("正在连接币安合约接口校验权限与余额...");
    try {
      const res = await api("/api/actions/test-binance", { method: "POST" });
      const msg = res.result?.warning ? `${res.result.message} ⚠️ ${res.result.warning}` : res.result?.message || "币安接口连通成功";
      showToast(msg, Boolean(res.result?.warning));
      await refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  });

  // Security Password Lock Form
  document.getElementById("security-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const curPw = document.getElementById("current_dashboard_password")?.value || "";
    const newPw = document.getElementById("new_dashboard_password")?.value || "";
    try {
      const res = await api("/api/auth/password", {
        method: "POST",
        body: JSON.stringify({ current_password: curPw, new_password: newPw }),
      });
      document.getElementById("current_dashboard_password").value = "";
      document.getElementById("new_dashboard_password").value = "";
      showToast(res.message || "密码锁设置已更新");
      await refreshDashboard(true);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-logout-now")?.addEventListener("click", async () => {
    await api("/api/auth/logout", { method: "POST" }).catch(() => {});
    if (STATE.ws) STATE.ws.close();
    document.getElementById("auth-overlay")?.classList.remove("hidden");
    showToast("控制台已锁屏");
  });

  document.getElementById("login-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = document.getElementById("login-error");
    const pw = document.getElementById("login_password")?.value || "";
    errEl?.classList.add("hidden");
    try {
      await api("/api/auth/login", { method: "POST", body: JSON.stringify({ password: pw }) });
      document.getElementById("login_password").value = "";
      document.getElementById("auth-overlay")?.classList.add("hidden");
      showToast("验证通过，欢迎回到实盘控制台");
      await refreshDashboard(true);
      connectLiveWebSocket();
    } catch (err) {
      if (errEl) {
        errEl.textContent = err.message;
        errEl.classList.remove("hidden");
      }
    }
  });

  async function bootApp() {
    try {
      const st = await api("/api/auth/status");
      if (st.password_enabled && !st.authenticated) {
        document.getElementById("auth-overlay")?.classList.remove("hidden");
        return;
      }
    } catch {
      // Proceed to dashboard check
    }
    await refreshDashboard(true);
    connectLiveWebSocket();
  }

  bootApp();
  setInterval(updateCountdowns, 1000);
  setInterval(() => {
    if (document.getElementById("auth-overlay")?.classList.contains("hidden")) {
      refreshDashboard(false);
    }
  }, 15000);
});
