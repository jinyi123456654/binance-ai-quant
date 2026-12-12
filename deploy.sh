#!/usr/bin/env bash
set -euo pipefail

echo "=================================================="
echo "  Binance AI Quant — 云端 24/7 一键自动部署脚本"
echo "=================================================="

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  SUDO="sudo"
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "[1/4] 检测到尚未安装 Docker，正在自动安装（约 1~2 分钟）..."
  curl -fsSL https://get.docker.com | $SUDO sh
  $SUDO systemctl enable --now docker || true
else
  echo "[1/4] Docker 已安装，跳过。"
  $SUDO systemctl start docker || true
fi

if [ ! -f ".env" ]; then
  echo "[2/4] 初始化 .env 配置文件..."
  cp .env.example .env
else
  echo "[2/4] 检测到已有 .env 配置，保留现有配置。"
fi

PW_ENV=$(grep -E '^DASHBOARD_PASSWORD=' .env 2>/dev/null | cut -d '=' -f2- | tr -d '"\r' || true)
HAS_HASH=0
if [ -f "data/settings.json" ] && grep -Eq '"dashboard_password_hash"\s*:\s*"scrypt\$' data/settings.json 2>/dev/null; then
  HAS_HASH=1
fi
if [ "${#PW_ENV}" -lt 10 ] && [ "$HAS_HASH" -ne 1 ]; then
  echo "❌ 安全拦截：禁止无密码公网部署！"
  echo "   请在 .env 中设置至少 10 位的 DASHBOARD_PASSWORD（例如 DASHBOARD_PASSWORD=YourStrongPass2026）后重新运行 bash deploy.sh。"
  exit 1
fi

export BIND_HOST="${BIND_HOST:-0.0.0.0}"
mkdir -p data/charts

echo "[3/4] 正在构建并后台启动 24/7 量化交易容器（首次构建约 2~3 分钟）..."
if $SUDO docker compose version >/dev/null 2>&1; then
  $SUDO env BIND_HOST="$BIND_HOST" docker compose up -d --build
else
  $SUDO env BIND_HOST="$BIND_HOST" docker-compose up -d --build
fi

echo "[4/4] 等待服务启动自检..."
sleep 6
if curl -fsS http://127.0.0.1:8080/api/health >/dev/null 2>&1; then
  echo "✅ 量化后端健康检查通过！"
else
  echo "⏳ 服务仍在初始化中，可稍等 10 秒后刷新网页。"
fi

SERVER_IP=$(curl -s --max-time 4 https://ifconfig.me || echo "<你的服务器公网IP>")
PORT_VAL=$(grep -E '^PORT=' .env | cut -d '=' -f2 || echo "8080")
PORT_VAL=${PORT_VAL:-8080}

echo ""
echo "=================================================="
echo "  部署完成！即使关闭电脑，系统也会在云端 24 小时自动运行。"
echo "  网页监控后台地址: http://${SERVER_IP}:${PORT_VAL}"
echo "  查看实时日志命令: sudo docker logs -f binance-ai-quant"
echo "=================================================="
