import numpy as np
import pandas as pd
from scipy.optimize import brentq


def xirr(flows):
    values = flows.groupby(level=0).sum().sort_index()
    values = values[values != 0]
    if len(values) < 2 or not (values.min() < 0 < values.max()):
        return np.nan, "해 없음"
    # One sign change guarantees uniqueness. Flag ambiguous cash flow patterns.
    if np.count_nonzero(np.diff(np.sign(values))) != 1:
        return np.nan, "유일성 미확인 · 현금흐름 부호가 여러 번 변경됨"
    times = (values.index - values.index[0]).days.to_numpy() / 365
    amounts = values.to_numpy() / abs(values).max()
    def npv(log_rate):
        exponent = -times * log_rate
        return np.dot(amounts, np.exp(exponent - exponent.max()))
    bound = min(700, 700 / max(times[-1], 1))
    try:
        root = brentq(npv, -bound, bound)
        return float(np.expm1(root)), "정상"
    except ValueError:
        return np.nan, "수치 탐색 범위 내 해 없음"


def drawdowns(index):
    return index / index.cummax().clip(lower=1) - 1


def metrics(result, risk_free=0.0):
    data = result.daily
    rets = data.ret.dropna()
    drawdown = drawdowns(data.twr_index).dropna()
    bottom = drawdown.idxmin() if len(drawdown) else data.index[0]
    peak_value = max(1., data.loc[:bottom, "twr_index"].max())
    peaks = data.loc[:bottom, "twr_index"]
    peak = peaks[peaks >= peak_value].index.max() if (peaks >= peak_value).any() else data.index[0]
    recoveries = data.loc[bottom:, "twr_index"]
    recovered = recoveries[recoveries >= peak_value].index.min()
    years = (data.index[-1] - data.index[0]).days / 365
    twr = data.twr_index.iloc[-1] - 1
    cagr = (1 + twr) ** (1 / years) - 1 if years and len(rets) else np.nan
    adjusted = rets - ((1 + risk_free) ** (1 / 252) - 1)
    vol = rets.std() * np.sqrt(252)
    down = np.sqrt(np.minimum(adjusted, 0).pow(2).mean()) * np.sqrt(252)
    flows = -data.flow.astype(float)
    flows.iloc[-1] += data.value.iloc[-1]
    irr, status = xirr(flows)
    mdd = drawdown.min()
    underwater = drawdown.lt(0)
    duration = underwater.groupby((~underwater).cumsum()).sum().max()
    losing = rets.lt(0)
    loss_streak = losing.groupby((~losing).cumsum()).sum().max()
    paid = data.flow.clip(lower=0).sum()
    final = data.value.iloc[-1]
    principal = data.principal.iloc[-1]
    return {
        "initial": data.flow.iloc[0], "paid": paid, "final": final, "profit": final-principal,
        "simple_return": (final-principal)/paid if paid else np.nan, "twr": twr, "cagr": cagr,
        "xirr": irr, "xirr_status": status, "mdd": mdd, "volatility": vol,
        "sharpe": adjusted.mean()*252/vol if vol > 0 else np.nan,
        "sortino": adjusted.mean()*252/down if down > 0 else np.nan,
        "calmar": cagr/abs(mdd) if mdd < 0 else np.nan,
        "max_money_loss": (data.principal-data.value).clip(lower=0).max(),
        "mdd_date": str(bottom.date()), "recovery": "미회복" if pd.isna(recovered) else (recovered-peak).days,
        "underwater_days": duration, "loss_streak": loss_streak, "trades": len(result.trades),
        "turnover": data.turnover.sum()/data.usd.mean() if data.usd.mean() > 0 else np.nan,
        "cash_weight": (data.cash/data.usd.replace(0, np.nan)).mean(),
        "additional": paid-data.flow.iloc[0], "max_shortfall": data.shortfall.max(),
        "fees_usd": data.fee.sum(), "slippage_usd": data.slippage.sum(),
        "tax_krw": data.tax_krw.iloc[-1], "after_tax": data.after_tax.iloc[-1],
        "before_tax": data.get("before_tax", data.value).iloc[-1],
        "liquidation_after_tax": data.liquidation_after_tax.iloc[-1],
    }


def period_returns(daily, frequency):
    return (1 + daily.ret).resample(frequency).prod(min_count=1) - 1
