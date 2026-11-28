"""把控制台渲染成一份**自包含的静态 HTML**，供 GitHub Pages 托管。

为什么需要它：GitHub Pages 只能放静态文件，跑不了 FastAPI。但界面是同一份
（web/index.html），所以这里把「数据」内联成 window.__QUANT__ 塞进页面头部，
前端检测到它就不再发请求 —— 一个界面，两种数据来源，不维护两份前端。

用法：
    python build_static.py            # 生成 site/index.html
    python build_static.py --out dir  # 自定义输出目录

注意：本脚本只读账本、只写 site/，不修改 data/paper 下任何记录。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import app as A  # noqa: E402


def _inline_json(obj) -> str:
    """序列化并转义 </，否则字符串里出现 </script> 会把页面截断。"""
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s.replace("</", "<\\/")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site", help="输出目录")
    args = ap.parse_args()

    print("[1/3] 加载行情与财报 ...", flush=True)
    A.ensure_loaded()
    if A.S.get("error"):
        print(f"[错误] 数据加载失败：{A.S['error']}", flush=True)
        return 2

    print(f"      数据日 {A.S['snap']['asof']}", flush=True)

    # 账本缺失时先做一次全量回放，否则页面上没有净值曲线
    if not A.paper_state():
        print("[2/3] 账本为空，执行首次全量回放（约 20 秒）...", flush=True)
        A.run_replay()
    else:
        print("[2/3] 账本已存在，直接读取", flush=True)

    print("      渲染两个视角 ...", flush=True)
    views = {}
    for mode in ("paper", "empty"):
        views[mode] = A._clean(A.build_view(mode))

    audit = {}
    audit_path = os.path.join(ROOT, "data", "paper", "audit_sim.json")
    if os.path.exists(audit_path):
        with open(audit_path, encoding="utf-8") as f:
            audit = json.load(f)

    payload = {
        "built_at": views["paper"].get("loaded_at") or views["paper"].get("asof"),
        "asof": views["paper"].get("asof"),
        "config": A._clean(A.load_cfg()),
        "audit": A._clean(audit),
        "views": views,
    }

    tpl_path = os.path.join(ROOT, "web", "index.html")
    with open(tpl_path, encoding="utf-8") as f:
        html = f.read()

    inject = ('<script>window.__QUANT__=' + _inline_json(payload) + ';</script>\n</head>')
    if "</head>" not in html:
        print("[错误] web/index.html 缺少 </head>，无法注入", flush=True)
        return 3
    html = html.replace("</head>", inject, 1)

    out_dir = os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    size_kb = os.path.getsize(out_path) / 1024
    print(f"[3/3] 已生成 {os.path.relpath(out_path, ROOT)}  {size_kb:.0f} KB", flush=True)
    print(f"      数据日 {payload['asof']} · 候选 {len(views['paper']['picks'])} 只 · "
          f"持仓 {len(views['paper']['paper_positions'])} 只", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
