from operator import ge, gt, le, lt

from core.indicators import average, decline, rsi
from strategies.base import Targets
from strategies.builtin import buy, sale, series

COMPARATORS = {">=": ge, ">": gt, "<=": le, "<": lt}
MEASURES = ("drawdown", "rsi", "ma_gap", "return", "cash", "position_gain")


class Custom:
    def __init__(self, rules, conflict="first"):
        self.rules = sorted(rules, key=lambda rule: rule.get("priority", 0))
        self.conflict = conflict
        self.stopped = False

    def matches(self, context, condition):
        name, symbol = condition["measure"], condition.get("symbol")
        window = int(condition.get("window", 20))
        if window < 1 or window > 2000:
            raise ValueError("조건 기간은 1~2000 거래일이어야 합니다.")
        if name == "cash":
            value = context.portfolio.cash/context.value if context.value else 0
        elif name == "position_gain":
            avg = context.portfolio.positions[symbol].average
            value = context.prices[symbol]/avg-1 if avg else float("nan")
        else:
            prices = series(context, symbol)
            if prices.empty:
                return False
            if name == "drawdown":
                value = -decline(prices).iloc[-1]
            elif name == "rsi":
                value = rsi(prices, window).iloc[-1]
            elif name == "ma_gap":
                value = (prices/average(prices, window)-1).iloc[-1]
            elif name == "return":
                value = prices.pct_change(window).iloc[-1]
            else:
                raise ValueError("지원하지 않는 전략 지표입니다.")
        return COMPARATORS[condition["op"]](value, float(condition["value"]))

    def signal(self, context):
        if self.stopped:
            return []
        orders = []
        seen = set()
        for rule in self.rules:
            test = all if rule.get("logic", "AND") == "AND" else any
            if not test(self.matches(context, item) for item in rule["conditions"]):
                continue
            action = rule["action"]
            symbol, value = action.get("symbol"), float(action.get("value", 0))
            kind = action["kind"]
            if kind == "stop":
                self.stopped = True
                return []
            if kind in {"targets", "switch", "cash"}:
                if orders:
                    break
                weights = action["weights"] if kind == "targets" else {symbol: value} if kind == "switch" else {}
                return Targets(weights, "사용자 규칙")
            if symbol in seen:
                continue
            if kind == "sell":
                orders.append(sale(context, symbol, value, "사용자 규칙"))
            elif kind in {"buy_cash", "buy_shares"}:
                orders.append(buy(symbol, value, "cash" if kind == "buy_cash" else "shares", "사용자 규칙"))
            else:
                raise ValueError("지원하지 않는 사용자 주문입니다.")
            seen.add(symbol)
            if self.conflict == "first":
                break
        return orders
