from dataclasses import replace
from itertools import islice, product
from math import prod
from random import Random
from time import monotonic

import numpy as np
import pandas as pd

from core.metrics import metrics

CRISES = {"닷컴버블": ("2000-03-10", "2002-10-09"), "글로벌 금융위기": ("2007-10-09", "2009-03-09"),
          "2018년 4분기": ("2018-10-01", "2018-12-24"), "코로나 폭락": ("2020-02-19", "2020-03-23"),
          "2022년 금리 인상기": ("2022-01-03", "2022-12-30")}


def search(evaluate, settings, space, objective, validation_start, *, maximum=50, method="grid",
           drawdown_limit=1., seconds=45, progress=lambda done, total: None, stopped=lambda: False):
    axes = list(space.values())
    size = prod(map(len, axes))
    if not size or maximum < 1:
        raise ValueError("탐색 후보가 없습니다.")
    if size > 100_000_000:
        raise ValueError("탐색 공간을 1억 조합 이하로 줄이세요.")
    cut = pd.Timestamp(validation_start)
    if cut <= pd.Timestamp(settings.start) or (settings.end and cut > pd.Timestamp(settings.end)):
        raise ValueError("검증 시작일을 전체 기간 내부에서 선택하세요.")
    train = replace(settings, end=str((cut-pd.offsets.Day(1)).date()))
    test = replace(settings, start=str(cut.date()))
    total = min(size, maximum)
    if method == "random":
        selected = Random(42).sample(range(size), total)
        combos = (tuple(axis[i] for axis, i in zip(axes, np.unravel_index(n, tuple(map(len, axes)))))
                  for n in selected)
    else:
        combos = islice(product(*axes), total)
    rows = []
    deadline = monotonic() + seconds
    for candidate in combos:
        if monotonic() >= deadline or stopped():
            break
        params = dict(zip(space, candidate))
        trading = evaluate(train, params)
        stat = metrics(trading)
        rows.append(params | {key: stat[key] for key in ("final","cagr","xirr","mdd","sharpe","calmar","twr")}
                    | {"가상 구간": bool(trading.daily.synthetic.any())})
        progress(len(rows), total)
    table = pd.DataFrame(rows)
    if not len(table):
        return table, None, {}
    eligible = table.loc[table.mdd.ge(-drawdown_limit)].dropna(subset=[objective])
    ranked = eligible.sort_values(objective, ascending=False)
    table["pareto"] = False
    best_return = -np.inf
    for point in table.sort_values(["mdd", "twr"], ascending=False).itertuples():
        if point.twr > best_return:
            table.at[point.Index, "pareto"] = True
            best_return = point.twr
    if ranked.empty or monotonic() >= deadline or stopped():
        return table.sort_values(objective, ascending=False), None, {}
    best = {key: ranked.iloc[0][key] for key in space}
    validation = metrics(evaluate(test, best))
    sensitivity = {}
    for scale in (0., 2.):
        if monotonic() >= deadline or stopped():
            break
        modified = replace(test, buy_fee=test.buy_fee*scale, sell_fee=test.sell_fee*scale,
                           slippage=test.slippage*scale)
        sensitivity[scale] = metrics(evaluate(modified, best))[objective]
    return table.sort_values(objective, ascending=False), validation, sensitivity


def walk_forward(evaluate, settings, space, objective, end, *, years=2, folds=3, maximum=12,
                 seconds=45, stopped=lambda: False):
    rows = []
    deadline = monotonic() + seconds
    for i in range(folds, 0, -1):
        test_end = pd.Timestamp(end) - pd.DateOffset(years=i-1)
        test_start = test_end - pd.DateOffset(years=1) + pd.offsets.Day(1)
        train_start = test_start - pd.DateOffset(years=years)
        if stopped() or monotonic() >= deadline or train_start < pd.Timestamp(settings.start):
            continue
        _, validation, _ = search(
            evaluate, replace(settings, start=str(train_start.date()), end=str(test_end.date())),
            space, objective, test_start, maximum=maximum, seconds=max(1, deadline-monotonic()), stopped=stopped)
        if validation:
            rows.append({"학습 시작": train_start.date(), "검증 시작": test_start.date(),
                         "검증 종료": test_end.date(), **validation})
    return pd.DataFrame(rows)


def rolling(evaluate, settings, calendar, years, *, step=1, target=.10, limit=500, progress=lambda n, t: None):
    begin = pd.Timestamp(settings.start)
    end = min(calendar[-1], pd.Timestamp(settings.end)) if settings.end else calendar[-1]
    starts = [(date, date+pd.DateOffset(years=years)) for date in calendar[calendar >= begin][::step]
              if date+pd.DateOffset(years=years) <= end]
    if len(starts) > limit:
        raise ValueError(f"{len(starts):,}개 시작일이 한도 {limit}개를 초과했습니다. 시작일 간격을 늘리세요.")
    rows = []
    for i, (date, finish) in enumerate(starts):
        result = evaluate(replace(settings, start=str(date.date()), end=str(finish.date())), {})
        stat = metrics(result)
        rows.append({"시작일": date, "TWR": stat["twr"], "XIRR": stat["xirr"], "MDD": stat["mdd"],
                     "순손익": stat["profit"], "목표 달성": stat["twr"] >= target,
                     "가상 구간": bool(result.daily.synthetic.any())})
        progress(i+1, len(starts))
    return pd.DataFrame(rows)


def stress(evaluate, settings, crisis, pre, post):
    begin, bottom = map(pd.Timestamp, CRISES[crisis])
    start, end = begin-pd.DateOffset(months=pre), bottom+pd.DateOffset(years=post)
    result = evaluate(replace(settings, start=str(start.date()), end=str(end.date())), {})
    frame = result.daily
    during = frame.loc[begin:bottom]
    if during.empty:
        raise ValueError("선택한 위기 기간의 거래일을 확보하지 못했습니다.")
    trough = during.value.idxmin()
    after = frame.loc[trough:]
    principal_recovery = after.index[after.value >= after.principal]
    high_water = frame.loc[:begin, "twr_index"].max()
    peak_recovery = after.index[after.twr_index >= high_water]
    stat = metrics(result)
    stats = {"위기 구간 MDD": (during.twr_index / frame.twr_index.cummax().reindex(during.index)).min()-1,
             "최저 평가금액": during.value.min(),
             "최대 원금 손실": (during.principal-during.value).clip(lower=0).max(),
             "현금 소진": bool((during.cash < .01).any()), "추가 납입액": stat["additional"],
             "일일 최대 매수 자금 부족": during.shortfall.max(),
             "원금 회복": (principal_recovery[0]-trough).days if len(principal_recovery) else "미회복",
             "고점 회복": (peak_recovery[0]-trough).days if len(peak_recovery) else "미회복",
             "가상 데이터 사용": bool(frame.synthetic.any())}
    baseline = frame.loc[:bottom, "twr_index"].iloc[-1]
    for year in (1,3,5):
        horizon = bottom+pd.DateOffset(years=year)
        if frame.index[-1] >= horizon - pd.offsets.Day(4) and baseline > 0:
            stats[f"위기 후 {year}년 TWR"] = frame.loc[:horizon, "twr_index"].iloc[-1]/baseline-1
    return result, stats
