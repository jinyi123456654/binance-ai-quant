#!/usr/bin/env bash
# Run from an extracted release or a separate, pinned Git clone. Never source .env.
set -Eeuo pipefail
umask 077
fail() { printf '停止更新：%s\n' "$*" >&2; exit 1; }
[[ $EUID -eq 0 ]] || fail "请用 sudo bash 运行更新脚本"
for cmd in docker python3 tar curl flock; do command -v "$cmd" >/dev/null || fail "缺少 $cmd"; done
docker compose version >/dev/null 2>&1 || fail "需要 Docker Compose v2"
exec 9>/var/lock/binance-ai-quant-upgrade.lock
flock -n 9 || fail "另一个更新正在执行"
src=$(cd "$(dirname "$0")/.." && pwd -P)
name=binance-ai-quant
inspect() { docker inspect -f "$1" "$name"; }
root=$(inspect '{{ index .Config.Labels "com.docker.compose.project.working_dir" }}')
project=$(inspect '{{ index .Config.Labels "com.docker.compose.project" }}')
config=$(inspect '{{ index .Config.Labels "com.docker.compose.project.config_files" }}')
mounted=$(inspect '{{range .Mounts}}{{if eq .Destination "/app/data"}}{{.Source}}{{end}}{{end}}')
[[ "$root" == /* && "$root" != / && -d "$root" && -n "$project" ]] || fail "未识别到原 Compose 目录"
cd "$root"
[[ "$(pwd -P)" == "$root" && "$src" != "$root" ]] || fail "请在独立目录运行新版本脚本"
[[ "$config" == "$root/docker-compose.yml" && "$mounted" == "$root/data" && ! -L data ]] || fail "自定义 Compose 或数据卷，请按说明手动更新"
[[ -f .env && -f data/settings.json && -f backend/trading/engine.py ]] || fail "原配置或项目不完整"
[[ $(inspect '{{.State.Running}}') == true ]] || fail "原容器未运行，请先确认部署状态"
BIND_HOST=$(inspect '{{(index (index .NetworkSettings.Ports "8080/tcp") 0).HostIp}}')
PORT=$(inspect '{{(index (index .NetworkSettings.Ports "8080/tcp") 0).HostPort}}')
[[ -n "$BIND_HOST" && "$BIND_HOST" != *:* && "$PORT" =~ ^[0-9]+$ ]] || fail "需要标准 IPv4 端口映射"
export PORT BIND_HOST
baseurl="http://$BIND_HOST:$PORT"
if [[ "$BIND_HOST" == 0.0.0.0 ]]; then baseurl="http://127.0.0.1:$PORT"; fi
compose() { docker compose -p "$project" -f "$root/docker-compose.yml" "$@"; }
old_image=$(inspect '{{.Image}}')
image_tag=$(inspect '{{.Config.Image}}')
[[ -n "$image_tag" && "$image_tag" != sha256:* && "$image_tag" != *@* ]] || fail "原镜像不是可恢复的标签"
check_idle() {
  python3 - <<'PY'
from pathlib import Path
import json, sqlite3
cfg=json.loads(Path("data/settings.json").read_text(encoding="utf-8"))
t=cfg["trading"]
if t.get("paused") is not True:
    raise SystemExit("请先在网页暂停自动开单，等待正在执行的任务结束。")
if t.get("mode") != "paper":
    with sqlite3.connect("file:data/trading.db?mode=ro",uri=True,timeout=5) as db:
        for table,state in [("positions","OPEN"),("pending_orders","PENDING")]:
            if db.execute("SELECT 1 FROM "+table+" WHERE mode=? AND status=? LIMIT 1",(t["mode"],state)).fetchone():
                raise SystemExit("当前交易账户仍有持仓或挂单，已停止更新。请先在交易所核实。")
        if db.execute("SELECT 1 FROM order_intents WHERE mode=? AND status IN ('PENDING_SUBMIT','UNKNOWN_SUBMIT','CANCEL_UNKNOWN','FILLED_ATTACHING_SL','SL_FAILED_EMERGENCY_CLOSE_FAILED') LIMIT 1",(t["mode"],)).fetchone():
            raise SystemExit("仍有待核实的交易指令，停止更新。")
print("已核对本地暂停状态，当前模式",t["mode"])
PY
}
check_idle
compose config -q
echo "原部署路径 $root，外部端口 $PORT。将保留 .env、data 和现有绑定地址。"
[[ "${1:-}" == --check ]] && exit 0
[[ "${1:-}" == --apply ]] || fail "请使用 --check 或 --apply"
[[ -f "$src/backend/trading/engine.py" && -f "$src/.dockerignore" ]] || fail "缺少发布文件"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
backup="$(dirname "$root")/baq-backup-$stamp"
mkdir -m 700 "$backup"
echo "备份路径 $backup"
# Keep the original service online until the entire replacement image builds.
new_image="baq-upgrade:$stamp"
rollback_image="baq-previous:$stamp"
docker image tag "$old_image" "$rollback_image"
docker build -t "$new_image" "$src"
docker run --rm --network none -e BAQ_DATA_DIR=/tmp/check "$new_image" python -c 'from backend.app import app; import ccxt.pro; print(app.title)'
check_idle
targets=(backend frontend scripts requirements.txt Dockerfile .dockerignore)
old=()
for part in "${targets[@]}"; do
  [[ ! -L "$part" && -e "$src/$part" ]] || fail "不支持符号链接或缺失文件 $part"
  if [[ -e "$part" ]]; then old+=("$part"); fi
done
tar -czf "$backup/code.tar.gz" "${old[@]}" docker-compose.yml
cp -p .env "$backup/.env"
{
  echo '#!/usr/bin/env bash'
  echo 'set -euo pipefail'
  printf 'cd %q\nexport PORT=%q BIND_HOST=%q\n' "$root" "$PORT" "$BIND_HOST"
  printf 'docker image tag %q %q\n' "$rollback_image" "$image_tag"
  printf 'tar -xzf %q\n' "$backup/code.tar.gz"
  printf 'docker compose -p %q -f docker-compose.yml up -d --no-build --force-recreate binance-ai-quant\n' "$project"
} > "$backup/rollback.sh"
chmod 700 "$backup/rollback.sh"
echo "回退命令：sudo bash '$backup/rollback.sh'"
rollback() {
  trap - ERR INT TERM
  echo "更新失败，正在切回原镜像。不会自动覆盖数据库。" >&2
  bash "$backup/rollback.sh" || echo "回退失败，请检查 $backup" >&2
  exit 1
}
trap rollback ERR INT TERM
compose stop -t 45 "$name"
check_idle
tar -czf "$backup/data.tar.gz" data
tar -tzf "$backup/data.tar.gz" >/dev/null
# Only copy the known source directories. No production configuration in the release.
tar -C "$src" -cf - "${targets[@]}" | tar --no-same-owner -xf -
docker image tag "$new_image" "$image_tag"
compose up -d --no-build --force-recreate "$name"
[[ $(inspect '{{.Image}}') == "$(docker image inspect -f '{{.Id}}' "$new_image")" ]] || rollback
for attempt in {1..60}; do
  if curl -fsS --max-time 3 "$baseurl/api/health" 2>/dev/null | python3 -c 'import sys,json; x=json.load(sys.stdin);sys.exit(0 if x.get("status")=="ok" and x.get("paused") is True and "stream" in x else 1)' 2>/dev/null; then
    trap - ERR INT TERM
    echo "更新成功，仍处于暂停状态。请在控制台和交易所核对后再手动恢复。"
    echo "备份保存在 $backup，请勿分享备份内容。"
    exit 0
  fi
  sleep 2
done
rollback
