"""持仓台账：记录真实成交，供每日操盘清单跟踪。

设计原则：
- 单一 JSON 文件，人类可读，可直接手改（改错了也能一眼看出）。
- 所有成本/盈亏均由"实际成交价"推导，不依赖任何预测。
- 采用 A 股规则：买入按 100 股整手，卖出可卖零股（但通常也是整手）。
- 手续费：佣金双向（万2.5，最低5元）+ 卖出印花税（万5）+ 过户费（万0.1，沪深均收）。
"""
from __future__ import annotations

import copy
import json
import os
from datetime import datetime

DEFAULT = {
    "cash": 100000.0,
    "initial_cash": 100000.0,
    "positions": [],
    "closed": [],
    "created": "",
}


class Portfolio:
    def __init__(self, path: str, cash: float = 100000.0, cfg: dict | None = None,
                 autosave: bool = True):
        """autosave=False 用于模拟盘回放：逐笔落盘会让 1000 天的回放慢十倍。"""
        self.autosave = autosave
        self.path = path
        if cfg is not None:
            self._cfg_cache = cfg
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)
        else:
            # 必须深拷贝：dict(DEFAULT) 只复制顶层，positions/closed 两个 list
            # 仍是模块级对象的引用，同进程内第二次 new 出来的账户会带着上一份持仓。
            # 这个 bug 单跑一次看不出来，是模拟盘审计（跑两遍比对）抓到的。
            self.data = copy.deepcopy(DEFAULT)
            self.data["cash"] = float(cash)
            self.data["initial_cash"] = float(cash)
            self.data["created"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            self.save()

    # ---------- 持久化 ----------
    def save(self):
        if not self.autosave or not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    # ---------- 查询 ----------
    @property
    def cash(self) -> float:
        return float(self.data["cash"])

    @property
    def positions(self) -> list:
        return self.data["positions"]

    def codes(self) -> set:
        return {p["code"] for p in self.positions}

    def get(self, code: str):
        for p in self.positions:
            if p["code"] == str(code).zfill(6):
                return p
        return None

    # ---------- 费用 ----------
    @staticmethod
    def fee_buy(amount: float, cfg: dict) -> float:
        c = cfg["account"]["fee"]
        comm = max(amount * c["commission_rate"], c["commission_min"])
        transfer = amount * c.get("transfer_rate", 0.0)
        return round(comm + transfer, 2)

    @staticmethod
    def fee_sell(amount: float, cfg: dict) -> float:
        c = cfg["account"]["fee"]
        comm = max(amount * c["commission_rate"], c["commission_min"])
        stamp = amount * c["stamp_tax_rate"]
        transfer = amount * c.get("transfer_rate", 0.0)
        return round(comm + stamp + transfer, 2)

    # ---------- 交易 ----------
    def buy(self, code: str, name: str, price: float, shares: int, date: str = "", note: str = "",
            stop_loss: float | None = None, target_days: int | None = None) -> dict:
        code = str(code).zfill(6)
        if shares <= 0:
            raise ValueError("股数必须大于 0")
        if shares % 100 != 0:
            raise ValueError(f"买入股数必须是 100 的整数倍，收到 {shares}")
        amount = price * shares
        fee = self.fee_buy(amount, self._cfg_cache)
        total = amount + fee
        if total > self.cash + 0.01:
            raise ValueError(f"资金不足：需要 {total:.2f} 元，可用 {self.cash:.2f} 元")

        self.data["cash"] = round(self.cash - total, 2)
        existing = self.get(code)
        if existing:
            # 加仓：成本按加权平均，止损价沿用原值（由计划层重新计算后可覆盖）
            old_amt = existing["cost"] * existing["shares"]
            new_shares = existing["shares"] + shares
            existing["cost"] = round((old_amt + amount) / new_shares, 4)
            existing["shares"] = new_shares
            existing["last_add"] = date or datetime.now().strftime("%Y-%m-%d")
            if stop_loss is not None:
                existing["stop_loss"] = round(float(stop_loss), 2)
        else:
            self.positions.append(
                {
                    "code": code,
                    "name": name,
                    "cost": round(price, 4),
                    "shares": shares,
                    "buy_date": date or datetime.now().strftime("%Y-%m-%d"),
                    "target_days": target_days,
                    "stop_loss": round(float(stop_loss), 2) if stop_loss is not None else None,
                    "note": note,
                }
            )
        self.save()
        return {"amount": amount, "fee": fee, "total": total, "cash": self.cash}

    def sell(self, code: str, price: float, shares: int | None = None, date: str = "", reason: str = "") -> dict:
        code = str(code).zfill(6)
        p = self.get(code)
        if not p:
            raise ValueError(f"未持有 {code}")
        shares = int(p["shares"] if shares is None else shares)
        if shares <= 0 or shares > p["shares"]:
            raise ValueError(f"卖出股数不合法：{shares}（持有 {p['shares']}）")

        amount = price * shares
        fee = self.fee_sell(amount, self._cfg_cache)
        net = amount - fee
        pnl = (price - p["cost"]) * shares - fee

        self.data["cash"] = round(self.cash + net, 2)
        p["shares"] -= shares
        if p["shares"] == 0:
            self.positions.remove(p)
            self.data["closed"].append(
                {
                    "code": code,
                    "name": p["name"],
                    "cost": p["cost"],
                    "sell_price": round(price, 4),
                    "shares": shares,
                    "buy_date": p.get("buy_date", ""),
                    "sell_date": date or datetime.now().strftime("%Y-%m-%d"),
                    "pnl": round(pnl, 2),
                    "ret": round(price / p["cost"] - 1, 6),
                    "reason": reason,
                }
            )
        self.save()
        return {"amount": amount, "fee": fee, "net": net, "pnl": round(pnl, 2), "cash": self.cash}

    def mark(self, prices: dict):
        """用最新价刷新持仓市值，prices = {code: price}"""
        for p in self.positions:
            px = prices.get(p["code"])
            if px and px > 0:
                p["last_price"] = float(px)
                p["market_value"] = round(px * p["shares"], 2)
                p["unrealized"] = round((px - p["cost"]) * p["shares"], 2)
                p["unrealized_ret"] = round(px / p["cost"] - 1, 6)

    def summary(self) -> dict:
        mv = sum(p.get("market_value", p["cost"] * p["shares"]) for p in self.positions)
        total = self.cash + mv
        init = float(self.data.get("initial_cash", total))
        closed = self.data["closed"]
        realized = sum(c["pnl"] for c in closed)
        wins = [c for c in closed if c["pnl"] > 0]
        return {
            "cash": round(self.cash, 2),
            "market_value": round(mv, 2),
            "total": round(total, 2),
            "initial": init,
            "total_ret": round(total / init - 1, 6) if init else 0.0,
            "realized_pnl": round(realized, 2),
            "closed_n": len(closed),
            "win_rate": round(len(wins) / len(closed), 4) if closed else None,
            "position_n": len(self.positions),
            "exposure": round(mv / total, 4) if total else 0.0,
        }

    # 便于内部调用费用函数
    _cfg_cache = {"account": {"fee": {"commission_rate": 0.00025, "commission_min": 5.0,
                                      "stamp_tax_rate": 0.0005, "transfer_rate": 0.00001}}}
