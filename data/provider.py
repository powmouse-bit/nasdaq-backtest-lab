"""Daily session data providers and point-in-time market inputs."""
from pathlib import Path
from typing import Protocol
from uuid import uuid4
import re

import numpy as np
import pandas as pd

SYMBOLS = ("QQQ", "QLD", "TQQQ", "QQQM", "SPY", "^NDX", "SGOV", "KRW=X", "^IRX")
FIELDS = ("Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits")


def normalize(frame):
    frame = frame.copy()
    dates = pd.DatetimeIndex(pd.to_datetime(frame.index))
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    frame.index = dates.normalize()
    if frame.index.has_duplicates or frame.index.hasnans:
        raise ValueError("거래일이 중복되거나 비어 있습니다.")
    for name in ("Open", "High", "Low", "Close"):
        if name not in frame:
            raise ValueError(f"필수 가격 열 누락: {name}")
    for name in FIELDS:
        if name not in frame:
            frame[name] = frame.Close if name == "Adj Close" else 0.0
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    prices = frame[list(FIELDS[:5])]
    if (not np.isfinite(frame[list(FIELDS)]).all().all()
            or (prices <= 0).any().any() or (frame[list(FIELDS[5:])] < 0).any().any()
            or (frame.High < frame[["Open", "Low", "Close"]].max(axis=1)).any()
            or (frame.Low > frame[["Open", "Close"]].min(axis=1)).any()):
        raise ValueError("가격, 배당 또는 분할 데이터가 유효하지 않습니다.")
    if "synthetic" not in frame:
        frame["synthetic"] = False
    return frame.sort_index()


class Provider(Protocol):
    name: str

    def fetch(self, symbol, start=None) -> pd.DataFrame: ...


class Yahoo:
    name = "Yahoo Finance / yfinance"

    def fetch(self, symbol, start=None):
        import yfinance as yf

        args = {"start": start} if start else {"period": "max"}
        frame = yf.Ticker(symbol).history(**args, auto_adjust=False, actions=True,
                                          timeout=12, raise_errors=True)
        if frame.empty:
            return frame
        if symbol in {"KRW=X", "^IRX"}:
            observed = frame.loc[np.isfinite(frame.Close) & ((frame.Close > 0) if symbol == "KRW=X" else True)].copy()
            observed.index = observed.index.tz_localize(None).normalize()
            return observed.sort_index()
        normalized = normalize(frame)
        now = pd.Timestamp.now(tz="America/New_York")
        if now.hour < 16 and symbol not in {"KRW=X", "^IRX"}:
            normalized = normalized.loc[normalized.index < now.tz_localize(None).normalize()]
        return normalized


def ticker(symbol):
    if not re.fullmatch(r"[A-Z0-9^=.-]{1,20}", symbol):
        raise ValueError("티커 형식이 올바르지 않습니다.")
    return symbol


class MarketCache:
    def __init__(self, directory, provider=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.provider = provider or Yahoo()

    def load(self, symbol, refresh=False):
        path = self.directory / f"{ticker(symbol)}.parquet"
        cached = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        today = pd.Timestamp.now(tz="America/New_York").date()
        checked = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").tz_convert(
            "America/New_York").date() if path.exists() else None
        note = None
        if refresh or checked != today or cached.empty:
            try:
                start = None if cached.empty else (cached.index[-1] - pd.Timedelta(days=7)).date().isoformat()
                update = self.provider.fetch(symbol, start)
                if update.empty and cached.empty:
                    raise ValueError("수신한 거래일이 없습니다.")
                if not update.empty:
                    overlap = cached.index.intersection(update.index)
                    if len(overlap) and symbol not in {"KRW=X", "^IRX"}:
                        anchor = overlap[0]
                        old = cached.index < anchor
                        price_ratio = update.at[anchor, "Close"] / cached.at[anchor, "Close"]
                        adj_ratio = update.at[anchor, "Adj Close"] / cached.at[anchor, "Adj Close"]
                        cached.loc[old, ["Open", "High", "Low", "Close", "Dividends"]] *= price_ratio
                        cached.loc[old, "Adj Close"] *= adj_ratio
                    merged = pd.concat([cached, update])
                    cached = merged[~merged.index.duplicated(keep="last")].sort_index()
                temp = path.with_suffix(f".{uuid4().hex}.tmp")
                try:
                    cached.to_parquet(temp)
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
            except Exception as exc:
                if cached.empty:
                    raise ValueError(f"{symbol} 데이터를 가져올 수 없습니다 ({type(exc).__name__}).") from exc
                note = "갱신 실패 · 기존 캐시 사용"
        return cached, {"출처": self.provider.name, "시작": str(cached.index[0].date()),
                        "종료": str(cached.index[-1].date()), "상태": note or "사용 가능",
                        "캐시 확인일": str(pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")
                                           .tz_convert("America/New_York").date()) if path.exists() else ""}


def from_csv(file):
    return normalize(pd.read_csv(file, index_col="Date"))


def trade_prices(frame):
    """Undo Yahoo's split normalization. CSV uses the same input convention."""
    result = frame.copy()
    splits = frame["Stock Splits"].replace(0, 1)
    factor = splits.iloc[::-1].cumprod().iloc[::-1] / splits
    for name in ("Open", "High", "Low", "Close", "Dividends"):
        result[name] = frame[name] * factor
    # Scale changes cancel from all historical ratios and rolling comparisons.
    result["Signal"] = frame["Adj Close"]
    return result


def available_rate(series, index, *, strict=False):
    series = series.dropna().sort_index()
    lookup = index.shift(-1, freq="D") if strict else index
    return pd.Series(series.reindex(lookup, method="ffill").to_numpy(), index=index)
