from strategies.base import Order


def submit(plan, portfolio, prices):
    value = portfolio.value(prices)
    sales, buys = [], []
    for symbol, position in portfolio.positions.items():
        price = prices.get(symbol)
        if price is None:
            continue
        difference = value * plan.weights.get(symbol, 0) - price * position.shares
        if difference < -1e-8:
            sales.append(Order(symbol, "sell", -difference / price, "shares", reason=plan.reason))
        elif difference > 1e-8:
            buys.append(Order(symbol, "buy", difference, reason=plan.reason))
    return sales + buys
