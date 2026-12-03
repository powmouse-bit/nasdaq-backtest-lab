from dataclasses import dataclass
import math


@dataclass
class Position:
    shares: float = 0.0
    cost: float = 0.0
    cost_krw: float = 0.0

    @property
    def average(self):
        return self.cost / self.shares if self.shares else 0.0


class Portfolio:
    def __init__(self, symbols):
        self.cash = 0.0
        self.positions = {symbol: Position() for symbol in symbols}

    def value(self, prices):
        return self.cash + sum(p.shares * prices[s] for s, p in self.positions.items() if p.shares)

    def fill(self, symbol, side, quantity, price, fx, fee, fraction, slippage):
        position = self.positions[symbol]
        fill_price = price * (1 + slippage if side == "buy" else 1 - slippage)
        limit = self.cash / (fill_price * (1 + fee)) if side == "buy" else position.shares
        filled = min(quantity, limit)
        if not fraction and not (side == "sell" and filled == position.shares):
            filled = math.floor(filled + 1e-10)
        if filled <= 1e-10:
            return None
        gross = filled * fill_price
        commission = gross * fee
        gain = gain_krw = 0.0
        if side == "buy":
            debit = gross + commission
            self.cash = max(0, self.cash - debit)
            position.cost += debit
            position.cost_krw += debit * fx
            position.shares += filled
        else:
            ratio = filled / position.shares
            proceeds = gross - commission
            gain = proceeds - position.cost * ratio
            gain_krw = proceeds * fx - position.cost_krw * ratio
            self.cash += proceeds
            position.cost *= 1 - ratio
            position.cost_krw *= 1 - ratio
            position.shares -= filled
        return dict(symbol=symbol, side=side, quantity=filled, requested=quantity, price=fill_price,
                    fee=commission, gross=gross, slippage=abs(fill_price - price) * filled,
                    gain=gain, gain_krw=gain_krw)
