import numpy as np
import pandas as pd

from data.provider import available_rate


def extend(actual, underlying, leverage, expense, spread, rates=None, tracking=0.0, seed=7):
    """Build an estimated prefix and anchor its last close to the first real close."""
    if leverage <= 0 or min(expense, spread, tracking) < 0:
        raise ValueError("가상 ETF 비용과 배수를 확인하세요.")
    prefix = underlying.loc[underlying.index < actual.index[0]]
    returns = prefix["Adj Close"].pct_change().dropna()
    if returns.empty:
        return actual.copy()
    elapsed = prefix.index.to_series().diff().dt.days.reindex(returns.index) / 365
    rate = 0 if rates is None else available_rate(rates, returns.index, strict=True).fillna(0)
    noise = np.random.default_rng(seed).normal(0, tracking / np.sqrt(252), len(returns))
    factors = 1 + leverage * returns - (expense + (leverage - 1) * (rate + spread)) * elapsed + noise
    if (factors <= 0).any():
        # A wiped-out product cannot be spliced onto a positive live quote.
        raise ValueError("가상 상품 가치가 소진되어 양수 실거래 가격에 연결할 수 없습니다.")
    close = pd.concat([pd.Series([1.],index=prefix.index[:1]), factors.cumprod()])
    close = close / close.iloc[-1] * actual.Close.iloc[0]
    opening = close.shift(1).fillna(close.iloc[0])
    synthetic = pd.DataFrame({"Open": opening, "Close": close, "Adj Close": close,
                              "High": np.maximum(opening, close), "Low": np.minimum(opening, close),
                              "Volume": 0, "Dividends": 0.0, "Stock Splits": 0.0, "synthetic": True})
    # No synthetic order uses the artificial intraday high or low.
    synthetic["Adj Close"] *= actual["Adj Close"].iloc[0] / actual.Close.iloc[0]
    return pd.concat([synthetic, actual])
