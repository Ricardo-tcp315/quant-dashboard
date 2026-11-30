#!/bin/bash
# 一键安装 4 条云端定时任务（WorkBuddy 调度 → 触发 GitHub 流水线）
#
# 为什么要这个脚本：定时任务跑在「全新隔离沙箱」里，看不到本机的 /root/.gh_token，
# 也不能引用仓库里的脚本。所以每条任务必须自带完整命令 —— token 只能内联。
# 正因如此，这里用「专用小钥匙」（fine-grained，只勾单仓库 Actions 读写），
# 而不是日常使用的那把能改所有仓库代码的 token。
#
# 用法：
#   GH_DISPATCH_TOKEN=github_pat_xxx bash tools/install_automation_tasks.sh
#   GH_DISPATCH_TOKEN=github_pat_xxx bash tools/install_automation_tasks.sh --dry
#
# 卸载：
#   bash tools/install_automation_tasks.sh --uninstall
#
set -u

API="/root/.codebuddy/skills/automation-task-manager/scripts/scheduler-api.sh"
REPO="Ricardo-tcp315/quant-dashboard"
WF="daily.yml"
TOK="${GH_DISPATCH_TOKEN:-}"
DRY=0
UNINSTALL=0
for a in "$@"; do
  case "$a" in
    --dry) DRY=1 ;;
    --uninstall) UNINSTALL=1 ;;
  esac
done

if [ "$UNINSTALL" = "1" ]; then
  ids=$(bash "$API" list --page-size 100 2>/dev/null |
        python3 -c "import json,sys;d=json.load(sys.stdin);print(' '.join(str(t['id']) for t in d['data']['tasks'] if t['name'].startswith('量化 ·')))")
  for id in $ids; do
    bash "$API" delete --id "$id" >/dev/null 2>&1 && echo "已删除 #$id"
  done
  [ -z "$ids" ] && echo "没有找到「量化 ·」开头的任务"
  exit 0
fi

if [ -z "$TOK" ]; then
  echo "缺少 GH_DISPATCH_TOKEN。先建 fine-grained token（只给 Actions 读写），再："
  echo "  GH_DISPATCH_TOKEN=github_pat_xxx bash $0"
  exit 2
fi

# 预检：只读 token 装完任务也是白装 —— 到点 dispatch 一律 403，而任务本身
# 又跑在隔离沙箱里、不会把错误回传到会话，等于静默失效。所以先验权限再动手。
# 探测手法不求人：对一个「不存在的 workflow」发 dispatch。
#   有 Actions:write → 404（进了接口，只是找不到目标）
#   无 Actions:write → 403（连接口都不让进）
# 这样不触发任何真实运行，也不消耗额度。
preflight() {
  local code body
  body=$(curl -s -o /tmp/_pf.txt -w "%{http_code}" -X POST \
    -H "Authorization: token ${TOK}" -H "Accept: application/vnd.github+json" \
    -H "Content-Type: application/json" -H "User-Agent: quant-cron" \
    "https://api.github.com/repos/${REPO}/actions/workflows/__preflight__.yml/dispatches" \
    -d '{"ref":"main"}')
  code="$body"
  case "$code" in
    404) echo "预检通过：令牌有 Actions 写权限" ;;
    403) echo "预检失败：令牌没有 Actions 写权限（HTTP 403）"
         echo "  去 https://github.com/settings/tokens?type=beta 找到这把令牌 →"
         echo "  Repository permissions → Actions 改成 Read and write → Save"
         exit 3 ;;
    401) echo "预检失败：令牌无效或已过期（HTTP 401）"; exit 3 ;;
    *)   echo "预检异常：HTTP $code"; head -c 200 /tmp/_pf.txt; echo; exit 3 ;;
  esac
}

# prompt 模板：只做一件事、只贴输出。不让它自由发挥 —— 到点执行的任务，
# 多余的解释既没用，还会掩盖失败。
#
# 命令必须写成**单行**。多行 + 反斜杠续行在人眼里是等价的，但沙箱里的
# agent 可能把它拆成几次独立执行，续行符一断就变成半截命令（curl 缺 URL、
# 或 -H 当成新命令）。单行是实测通过的形态，别再改回去。
make_prompt() {
  local slot="$1" cn="$2"
  cat <<EOF
触发量化流水线的「${cn}」时段（slot=${slot}）。原样执行下面这一整行命令（是一行，不要拆开），把 HTTP 码贴出来：

curl -s -o /tmp/r.txt -w "%{http_code}" -X POST -H "Authorization: token ${TOK}" -H "Accept: application/vnd.github+json" -H "Content-Type: application/json" -H "User-Agent: quant-cron" https://api.github.com/repos/${REPO}/actions/workflows/${WF}/dispatches -d '{"ref":"main","inputs":{"slot":"${slot}"}}'; echo; cat /tmp/r.txt

期望返回 204（已受理）。若是 401/403/404/422，把 /tmp/r.txt 内容一并贴出。
只需一行结论：成功或失败；失败时说明是哪一步。不要展开分析。
EOF
}

install_one() {
  local name="$1" cron="$2" slot="$3" cn="$4" desc="$5"
  echo "── $name ｜ $cron ｜ slot=$slot"
  if [ "$DRY" = "1" ]; then
    make_prompt "$slot" "$cn" | head -4
    echo "   [dry] 未提交"
    return 0
  fi
  bash "$API" create \
    --name "$name" \
    --cron "$cron" \
    --frequency-type "daily" \
    --timeout 180 \
    --description "$desc" \
    --prompt "$(make_prompt "$slot" "$cn")" 2>&1 |
  python3 -c "
import json,sys
raw=sys.stdin.read()
try:
    d=json.loads(raw)
except Exception:
    print('   失败：', raw[:200]); sys.exit(1)
if d.get('success'):
    x=d['data']; print('   已创建 #%s，下次 %s' % (x['id'], x['nextRunAt']))
else:
    print('   失败：', raw[:200]); sys.exit(1)
"
}

preflight

install_one "量化 · 开盘前执行单（08:55）" "0 55 8 * * 1-5" preopen "开盘前" \
  "读昨日收盘快照，推第 1 条微信（内容只含今天要做的动作）"
install_one "量化 · 盘中抓价（10:20）"   "0 20 10 * * 1-5" intraday "开盘后一小时" \
  "抓盘口现价、刷新页面，不推微信"
install_one "量化 · 盘中抓价（11:40）"   "0 40 11 * * 1-5" intraday "午间休市" \
  "抓上午收盘定格价、刷新页面，不推微信"
install_one "量化 · 收盘复盘（15:35）"   "0 35 15 * * 1-5" close "收盘后" \
  "抓当天日K、重算账本、推第 2 条微信、发布页面"

echo
echo "全部完成。查看：bash $API list"