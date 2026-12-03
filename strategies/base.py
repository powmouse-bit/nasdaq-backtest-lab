from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Order:
    symbol: str
    side: str
    amount: float
    unit: str = "cash"
    limit: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class Targets:
    weights: dict[str, float]
    reason: str = ""


@dataclass
class Context:
    date: object
    history: dict
    portfolio: object
    contributed: float
    contribution: float
    first: bool

    @property
    def prices(self):
        return {name: frame.Close.iloc[-1] for name, frame in self.history.items() if len(frame)}

    @property
    def value(self):
        return self.portfolio.value(self.prices)


class Strategy(Protocol):
    def signal(self, context: Context) -> list[Order] | Targets: ...
