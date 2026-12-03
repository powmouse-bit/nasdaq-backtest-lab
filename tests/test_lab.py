import pandas as pd
import pytest

from core.engine import Settings, run, schedule
from core.metrics import metrics, xirr
from core.synthetic_etf import extend
from core.tax import Tax
from data.provider import available_rate, normalize
from database.storage import Storage
from strategies.base import Order
from strategies.catalog import build
from strategies.custom import Custom


def feed(prices, dividends=None, splits=None, opening=None):
    n = len(prices)
    opening = prices if opening is None else opening
    dates = pd.bdate_range("2020-01-02", periods=n)
    return normalize(pd.DataFrame(dict(Open=opening, Close=prices, High=[max(a,b) for a,b in zip(prices,opening)],
                                       Low=[min(a,b) for a,b in zip(prices,opening)],
                                       Dividends=dividends or [0]*n, **{"Stock Splits": splits or [0]*n}), index=dates))


def config(**kwargs):
    return Settings(**({"initial": 100, "currency": "USD", "fx_mode": "none", "buy_fee": 0,
                        "sell_fee": 0, "slippage": 0, "tax": Tax(False)} | kwargs))


def execute(frame, kind="hold", settings=None, **params):
    return run({"QQQ": frame}, ["QQQ"], build(kind, {"symbol":"QQQ", **params}), settings or config())


def test_hold_and_no_lookahead():
    result = execute(feed([1, 10, 20], opening=[1, 5, 21]))
    assert result.trades.iloc[0].price == 5
    assert result.trades.iloc[0].date == pd.Timestamp("2020-01-03")
    assert result.daily.value.iloc[-1] == 400
    assert metrics(result)["twr"] == pytest.approx(3)


def test_dca_cash_flow_adjustments_and_same_contributions():
    f = feed([10,10,5,5])
    settings = config(regular=100, frequency="daily")
    hold = execute(f, settings=settings)
    dca = execute(f, "dca", settings)
    assert hold.daily.principal.equals(dca.daily.principal)
    assert dca.daily.principal.iloc[-1] == 500
    assert metrics(dca)["mdd"] == pytest.approx(-.25)
    assert dca.daily.value.iloc[-1] == 400


def test_fixed_shares_split_and_dividend():
    f = feed([10,10,10,10], dividends=[0,0,1,0], splits=[0,0,2,0])
    result = execute(f, "shares", config(dividend_tax=0, reinvest=False), quantity=1)
    assert result.daily.QQQ_shares.tolist() == [0,1,3,4]
    assert result.daily.QQQ_average.iloc[1] == 20
    assert result.daily.dividends.sum() == 2
    assert result.daily.value.iloc[-1] == 102


def test_dividend_reinvestment_not_double_counted():
    f = feed([10,10,9,9], dividends=[0,0,1,0])
    f["Adj Close"] = 10
    result = execute(f, settings=config(dividend_tax=0))
    assert result.daily.value.iloc[-1] == pytest.approx(100)
    assert result.trades.quantity.iloc[-1] == pytest.approx(10/9)
    assert result.trades.date.iloc[-1] == f.index[-1]


def test_fees_cash_and_rounding():
    f = feed([10,10,10])
    result = execute(f, "shares", config(initial=25, buy_fee=.1, fractional=False), quantity=10)
    assert result.trades.quantity.sum() == 2
    assert result.daily.cash.iloc[-1] == 3
    assert result.daily.fee.sum() == 2
    assert result.warnings


def test_fx_and_annual_tax():
    f = feed([10,10,20])
    fx = pd.Series([1000,1100], index=[f.index[0]-pd.offsets.Day(1),f.index[1]])
    cfg = config(currency="KRW", fx_mode="market", initial=100_000, liquidate=True,
                 tax=Tax(deduction=10_000, rate=.22))
    result = run({"QQQ": f}, ["QQQ"], build("hold", {"symbol":"QQQ"}), cfg, fx)
    assert available_rate(fx, f.index, strict=True).loc[f.index[1]] == 1000
    assert result.daily.value.iloc[-1] == pytest.approx(220_000)
    assert result.tax_years[2020] == pytest.approx(24_200)
    assert Tax(deduction=100, rate=.2, other={2021: 30}).estimate({2020: 50, 2021: 90}) == {2020: 0, 2021: 4}


def test_xirr():
    dates = pd.to_datetime(["2021-01-01","2022-01-01"])
    rate, status = xirr(pd.Series([-100,110], index=dates))
    assert status == "정상"
    assert rate == pytest.approx(.10)
    assert xirr(pd.Series([100,110], index=dates))[1] == "해 없음"


def test_holiday_schedule():
    idx = pd.to_datetime(["2022-12-30","2023-01-03","2023-01-31","2023-02-01"])
    assert pd.Timestamp("2023-01-03") in schedule(idx, "monthly", 1, "next")
    assert pd.Timestamp("2022-12-30") in schedule(idx, "monthly", 1, "previous")


def test_synthetic_daily_compounding_and_seam():
    f = feed([100,110,99,108,120,130])
    actual = f.iloc[4:]
    result = extend(actual, f, 2, 0, 0)
    est = result.loc[result.synthetic]
    assert est.Close.iloc[1]/est.Close.iloc[0] == pytest.approx(1.2)
    assert est.Close.iloc[2]/est.Close.iloc[1] == pytest.approx(.8)
    assert est.Close.iloc[3]/est.Close.iloc[2] == pytest.approx(1+2*(108/99-1))
    assert est.Close.iloc[-1] == actual.Close.iloc[0]
    assert execute(actual).daily.index[0] == actual.index[0]


def test_priority_conflict_and_reproducibility():
    f = feed([10,10,10])
    cond = {"measure":"cash","op":">=","value":0}
    rule = {"conditions":[cond], "action":{"kind":"buy_cash","symbol":"QQQ","value":25}, "priority":1}
    losing = {"conditions":[cond], "action":{"kind":"sell","symbol":"QQQ","value":1}, "priority":2}
    params = {"rules":[losing,rule], "conflict":"per_symbol"}
    store = Storage()
    store.save("전략", params)
    a = run({"QQQ":f}, ["QQQ"], Custom(**params), config())
    b = run({"QQQ":f}, ["QQQ"], Custom(**store.load("전략")), config())
    assert set(a.trades.side) == {"buy"}
    pd.testing.assert_frame_equal(a.daily, b.daily)


def test_funded_shares_and_no_future_price_for_signal():
    f = feed([10,10,12], opening=[10,15,20])
    result = execute(f, "shares", config(initial=0, fund_shares=True), quantity=1)
    assert result.daily.flow.tolist() == [0,15,20]
    assert result.trades.price.tolist() == [15,20]
    assert result.daily.cash.min() == 0


def test_adjusted_prices_and_raw_exchange_execution_are_distinct():
    a = feed([100,80,75,90,100])
    b = feed([100]*5)
    names = ["QLD","TQQQ"]
    params = {"symbol":"QLD","reference":"QQQ","target":"TQQQ","levels":[[.15,.25],[.25,.50]]}
    result = run({"QQQ":a,"QLD":b,"TQQQ":b}, names, build("switch",params), config())
    assert result.daily.TQQQ_shares.tolist() == [0,0,.25,.50,.50]
    assert result.trades.query("symbol=='TQQQ'").quantity.sum() == pytest.approx(.5)


def test_synthetic_wipeout_is_reported():
    f = feed([100,50,45,55])
    with pytest.raises(ValueError, match="소진"):
        extend(f.iloc[2:],f,3,0,0)


def test_tax_payment_does_not_double_deduct():
    f = feed([10,10,20,20,20,20])
    f.index = pd.to_datetime(["2020-01-02","2020-01-03","2020-01-06","2020-01-07","2021-05-03","2021-05-04"])
    class TradeOnce:
        def signal(self, context):
            if context.first:
                return [Order("QQQ","buy",100)]
            if context.date == f.index[2]:
                return [Order("QQQ","sell",10,"shares")]
            return []
    settings = config(fx_mode="fixed",fixed_fx=1000,tax=Tax(deduction=0,rate=.2),tax_payment="following_may")
    result = run({"QQQ":f},["QQQ"],TradeOnce(),settings)
    assert result.daily.paid_tax_krw.sum() == pytest.approx(20_000)
    assert result.daily.after_tax.iloc[-1] == pytest.approx(180)


def test_training_and_validation_do_not_overlap():
    from core.research import search

    frame = feed([10,10,11,11,12,12,13,13,14,14])
    ranges = []

    def evaluate(settings, overrides):
        ranges.append((settings.start,settings.end))
        return execute(frame, "shares", settings, quantity=overrides["quantity"])

    cut = str(frame.index[5].date())
    cfg = config(start=str(frame.index[0].date()),end=str(frame.index[-1].date()))
    table, validation, _ = search(evaluate,cfg,{"quantity":[1,2]},"twr",cut,maximum=2)
    assert len(table) == 2 and validation is not None
    assert all(end < cut for _,end in ranges[:2])
    assert all(start == cut for start,_ in ranges[2:])


def test_target_orders_sized_using_signal_close():
    from strategies.base import Targets

    class AllocateOnce:
        def signal(self, context):
            return Targets({"QQQ":.5}) if context.first else []

    f = feed([10,20,20],opening=[10,20,20])
    result = run({"QQQ":f},["QQQ"],AllocateOnce(),config())
    assert result.trades.iloc[0].quantity == pytest.approx(2.5)
    assert result.daily.cash.iloc[-1] == pytest.approx(50)
