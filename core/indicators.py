import pandas as pd


def average(series, window, kind="SMA"):
    if kind == "EMA":
        return series.ewm(span=window, adjust=False, min_periods=window).mean()
    return series.rolling(window).mean()


def rsi(series, window=14):
    change = series.diff()
    up = change.clip(lower=0)
    down = -change.clip(upper=0)
    def smoothed(values):
        seeded = values.copy()
        seeded.iloc[:window] = float("nan")
        if len(values) > window:
            seeded.iloc[window] = values.iloc[1:window+1].mean()
        return seeded.ewm(alpha=1/window, adjust=False).mean()
    gain, loss = smoothed(up), smoothed(down)
    result = 100 - 100 / (1 + gain / loss)
    return result.mask(gain.eq(0) & loss.eq(0), 50)


def decline(series, window=0):
    high = series.rolling(window, min_periods=1).max() if window else series.cummax()
    return 1 - series / high
