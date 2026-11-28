"""执行层（可插拔）：策略只负责"买什么"，执行层负责"怎么下单"。

- SimExecutor：内置模拟盘，纯内存记账，规则与回测一致（滑点/佣金/印花税）。
- ThsExecutor：同花顺客户端桥接（需在 Windows 上跑，依赖 easytrader + 已登录客户端）。
- QmtExecutor：券商 QMT/Ptrade 官方接口（需券商开通，通常有资金门槛）。

切换只需改 config.yaml 的 execution.mode，策略代码完全不用动。
"""
from __future__ import annotations


class BaseExecutor:
    def buy(self, symbol: str, shares: int, price: float) -> dict:
        raise NotImplementedError

    def sell(self, symbol: str, shares: int, price: float) -> dict:
        raise NotImplementedError

    def snapshot(self) -> dict:
        raise NotImplementedError


class SimExecutor(BaseExecutor):
    """内置模拟盘：不碰任何真实账户，适合先验证策略。"""

    def __init__(self, cash: float, cfg: dict):
        self.cash = float(cash)
        self.cfg = cfg
        self.pos: dict[str, int] = {}
        self.log: list[dict] = []

    def _fee(self, amount: float, side: str) -> float:
        bt = self.cfg["backtest"]
        fee = max(amount * bt["commission"], bt["min_commission"])
        if side == "sell":
            fee += amount * bt["stamp_duty"]
        return fee

    def buy(self, symbol: str, shares: int, price: float) -> dict:
        px = price * (1 + self.cfg["backtest"]["slippage"])
        amt = shares * px
        fee = self._fee(amt, "buy")
        if amt + fee > self.cash:
            return {"ok": False, "reason": "现金不足"}
        self.cash -= amt + fee
        self.pos[symbol] = self.pos.get(symbol, 0) + shares
        rec = {"ok": True, "side": "BUY", "symbol": symbol, "shares": shares, "price": px, "fee": fee}
        self.log.append(rec)
        return rec

    def sell(self, symbol: str, shares: int, price: float) -> dict:
        have = self.pos.get(symbol, 0)
        if shares > have:
            return {"ok": False, "reason": "持仓不足"}
        px = price * (1 - self.cfg["backtest"]["slippage"])
        amt = shares * px
        fee = self._fee(amt, "sell")
        self.cash += amt - fee
        self.pos[symbol] = have - shares
        if self.pos[symbol] == 0:
            self.pos.pop(symbol)
        rec = {"ok": True, "side": "SELL", "symbol": symbol, "shares": shares, "price": px, "fee": fee}
        self.log.append(rec)
        return rec

    def snapshot(self) -> dict:
        return {"mode": "sim", "cash": round(self.cash, 2), "positions": dict(self.pos)}


class ThsExecutor(BaseExecutor):
    """同花顺模拟盘桥接。

    现实约束（务必知晓）：
    1. 同花顺没有公开交易 API，只能通过 easytrader 在 Windows 上模拟操作客户端；
    2. 必须先打开同花顺客户端并处于已登录、已进入模拟交易的状态；
    3. 客户端改版即可能失效；自动化操作可能违反用户协议，存在账号风险。
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        try:
            import easytrader  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "未安装 easytrader。请在 Windows 电脑上执行 pip install easytrader，"
                "并参照 README 的『连同花顺』章节配置客户端路径。"
            ) from e
        raise NotImplementedError(
            "同花顺桥接需要在有图形界面的 Windows 环境启用（本沙箱为 Linux，无法运行同花顺客户端）。"
        )

    def buy(self, symbol, shares, price):
        raise NotImplementedError

    def sell(self, symbol, shares, price):
        raise NotImplementedError

    def snapshot(self):
        raise NotImplementedError


def make_executor(cfg: dict) -> BaseExecutor:
    mode = cfg.get("execution", {}).get("mode", "sim")
    if mode == "sim":
        return SimExecutor(cfg["backtest"]["start_cash"], cfg)
    if mode == "ths":
        return ThsExecutor(cfg)
    raise ValueError(f"未知执行模式: {mode}")
