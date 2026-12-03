import math

from core.indicators import average, decline, rsi
from strategies.base import Order, Targets


def buy(symbol, amount, unit="cash", reason="", limit=None):
    return Order(symbol, "buy", amount, unit, limit, reason)


def sale(ctx, symbol, fraction=1, reason=""):
    return Order(symbol, "sell", ctx.portfolio.positions[symbol].shares * fraction,
                 "shares", reason=reason)


def series(ctx, symbol):
    return ctx.history[symbol]["Signal"]


class Accumulate:
    def __init__(self, symbol, mode, quantity=1, cadence="daily"):
        self.symbol, self.mode, self.quantity, self.cadence = symbol, mode, quantity, cadence
        self.period = None

    def signal(self, ctx):
        if self.mode == "shares":
            period = ctx.date.to_period({"daily": "D", "weekly": "W", "monthly": "M"}[self.cadence])
            due = period != self.period
            self.period = period
            return [buy(self.symbol, self.quantity, "shares", "정량 적립")] if due else []
        if ctx.first or (self.mode == "dca" and ctx.contribution > 0):
            return [buy(self.symbol, ctx.portfolio.cash, reason="거치식" if ctx.first else "정액 적립")]
        return []


class DrawdownBuy:
    def __init__(self, symbol, reference, levels, window=0, recovery=0, repeats=False,
                 remaining=False, cascade=True):
        self.symbol, self.reference = symbol, reference
        self.levels = sorted((float(pair[0]), float(pair[1]), bool(pair[2]) if len(pair) == 3 else repeats)
                             for pair in levels)
        self.window, self.recovery = window, recovery
        self.remaining, self.cascade = remaining, cascade
        self.used = set()
        self.reserve = None

    def signal(self, ctx):
        if self.reserve is None:
            self.reserve = ctx.portfolio.cash
        values = series(ctx, self.reference)
        if values.empty:
            return []
        dd = decline(values, self.window).iloc[-1]
        if dd <= self.recovery:
            self.used.clear()
        reached = [(level, weight) for level, weight, repeat in self.levels if dd >= level
                   and (repeat or level not in self.used)]
        if not self.cascade:
            reached = reached[-1:]
        if not reached:
            return []
        self.used.update(level for level, _ in reached)
        base = ctx.portfolio.cash if self.remaining else self.reserve
        return [buy(self.symbol, base * sum(w for _, w in reached), reason=f"고점 대비 {dd:.1%} 하락")]


class Switch:
    def __init__(self, symbol, reference, target, levels, cash=0, maximum=1, exit_mode="peak",
                 threshold=.15, days=60, window=200):
        self.symbol, self.reference, self.target = symbol, reference, target
        self.levels = sorted(tuple(pair) for pair in levels)
        self.cash, self.maximum, self.exit_mode = cash, maximum, exit_mode
        self.threshold, self.days, self.window = threshold, days, window
        self.weight = None
        self.entered = self.entry_high = None
        self.previous_dd = 0

    def signal(self, ctx):
        ref = series(ctx, self.reference)
        if ref.empty:
            return []
        current = ref.iloc[-1]
        high = ref.max()
        dd = 1 - current / high
        crossed = [weight for level, weight in self.levels if self.previous_dd < level <= dd]
        self.previous_dd = dd
        weight = self.weight or 0
        position = ctx.portfolio.positions[self.target]
        gain = ctx.prices[self.target] / position.average - 1 if position.average else 0
        ma = average(ref, self.window)
        cross = len(ref) > 1 and ref.iloc[-2] <= ma.iloc[-2] and current > ma.iloc[-1]
        if weight:
            exits = {"peak": current >= self.entry_high, "gain": gain >= self.threshold,
                     "ma": cross, "time": (ctx.date - self.entered).days >= self.days}
            if exits[self.exit_mode]:
                weight = 0
                self.entered = None
        if crossed:
            proposed = min(max(crossed), self.maximum, 1-self.cash)
            if proposed > weight:
                if not weight:
                    self.entered, self.entry_high = ctx.date, high
                weight = proposed
        if self.weight == weight and ctx.contribution <= 0:
            return []
        self.weight = weight
        return Targets({self.symbol: 1-self.cash-weight, self.target: weight}, f"전환 목표 {weight:.0%}")


class MovingAverage:
    def __init__(self, symbol, reference, fallback=None, window=200, fast=20, kind="SMA",
                 condition="price", consecutive=1, gap=0):
        self.symbol, self.reference, self.fallback = symbol, reference, fallback
        self.window, self.fast, self.kind = window, fast, kind
        self.condition, self.consecutive, self.gap = condition, consecutive, gap
        self.state = None

    def signal(self, ctx):
        values = series(ctx, self.reference).tail(max(self.window * 5, self.fast * 5)+self.consecutive)
        slow = average(values, self.window, self.kind)
        if slow.empty or not math.isfinite(slow.iloc[-1]):
            return []
        if self.condition == "cross":
            score = average(values, self.fast, self.kind) / slow - 1
        elif self.condition == "slope":
            score = slow.pct_change()
        else:
            score = values / slow - 1
        tail = score.tail(self.consecutive)
        if len(tail) < self.consecutive or tail.isna().any():
            return []
        state = True if tail.gt(self.gap).all() else False if tail.le(-self.gap).all() else self.state
        if state is None or (state == self.state and ctx.contribution <= 0):
            return []
        self.state = state
        target = self.symbol if state else self.fallback
        return Targets({target: 1.} if target else {}, "이동평균선 조건")


class RsiStrategy:
    def __init__(self, symbol, reference, window=14, low=30, high=70, fraction=.25,
                 ma_filter=0, drawdown_filter=0):
        self.symbol, self.reference, self.window = symbol, reference, window
        self.low, self.high, self.fraction = low, high, fraction
        self.ma_filter, self.drawdown_filter = ma_filter, drawdown_filter

    def signal(self, ctx):
        values = series(ctx, self.reference)
        if len(values) <= self.window:
            return []
        score = rsi(values, self.window).iloc[-1]
        if score >= self.high:
            return [sale(ctx, self.symbol, self.fraction, "RSI 매도")]
        ma_ok = not self.ma_filter or values.iloc[-1] >= average(values, self.ma_filter).iloc[-1]
        dd_ok = decline(values).iloc[-1] >= self.drawdown_filter
        if score <= self.low and ma_ok and dd_ok:
            return [buy(self.symbol, ctx.portfolio.cash*self.fraction, reason="RSI 매수")]
        return []


class Rebalance:
    def __init__(self, weights, frequency="M", deviation=0, reference=None, drawdown=0, deposits=True):
        self.weights, self.frequency, self.deviation = weights, frequency, deviation
        self.reference, self.drawdown, self.deposits = reference, drawdown, deposits
        self.period = None
        self.in_decline = False

    def signal(self, ctx):
        if self.frequency == "2Q":
            date = ctx.date.year, (ctx.date.month-1)//6
        else:
            date = ctx.date.to_period(self.frequency) if self.frequency else None
        due = ctx.first or date != self.period or (self.deposits and ctx.contribution > 0)
        self.period = date
        if ctx.value and self.deviation:
            due |= any(abs(ctx.portfolio.positions[s].shares*ctx.prices[s]/ctx.value-w) >= self.deviation
                       for s, w in self.weights.items())
        if self.reference and self.drawdown:
            values = series(ctx, self.reference)
            if len(values):
                below = decline(values).iloc[-1] >= self.drawdown
                due |= below and not self.in_decline
                self.in_decline = below
        return Targets(self.weights, "포트폴리오 리밸런싱") if due else []


class Infinite:
    def __init__(self, symbol, slices=40, gain=.1, part=1, buy_below=0, restart=True,
                 reinvest=True, max_buys=None, amount=0, limit=False, exhaustion="hold"):
        self.symbol, self.slices, self.gain, self.part = symbol, slices, gain, part
        self.buy_below, self.restart, self.reinvest = buy_below, restart, reinvest
        self.max_buys, self.amount, self.limit = max_buys or slices, amount, limit
        self.exhaustion = exhaustion
        self.baseline = self.budget = None
        self.attempts = 0
        self.seen_position = False

    def signal(self, ctx):
        p = ctx.portfolio.positions[self.symbol]
        price = ctx.prices[self.symbol]
        if self.baseline is None:
            self.baseline = self.budget = ctx.portfolio.cash
        if self.seen_position and not p.shares:
            if not self.restart:
                return []
            self.attempts = 0
            self.seen_position = False
            self.budget = min(ctx.portfolio.cash, self.baseline) if not self.reinvest else ctx.portfolio.cash
        if p.shares:
            self.seen_position = True
            if price >= p.average * (1+self.gain):
                return [sale(ctx, self.symbol, self.part, "사이클 목표 수익률")]
        if self.attempts >= self.max_buys or ctx.portfolio.cash <= 0:
            return [sale(ctx, self.symbol, 1, "매수 한도 소진")] if self.exhaustion == "sell" and p.shares else []
        threshold = p.average * (1+self.buy_below) if p.shares else price
        if self.limit or price <= threshold:
            self.attempts += 1
            amount = min(ctx.portfolio.cash, self.amount or self.budget/self.slices)
            return [buy(self.symbol, amount, reason="사용자 정의 분할매수",
                        limit=threshold if self.limit else None)]
        return []
