"""Opt-in live-data check. Exit nonzero when the provider or assertions fail."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.engine import Settings, run
from core.metrics import metrics
from core.tax import Tax
from data.provider import MarketCache
from strategies.catalog import build


def main():
    names = ["QQQ","QLD","TQQQ","KRW=X"]
    cache = MarketCache(Path(__file__).resolve().parents[1] / ".lab-cache")
    with ThreadPoolExecutor(max_workers=4) as pool:
        data = dict(zip(names, (frame for frame,_ in pool.map(cache.load,names))))
    for symbol in names[:3]:
        for kind in ("hold","dca"):
            cfg = Settings(start="2015-01-02",end="2024-12-31",
                           regular=0 if kind=="hold" else 1_000_000,
                           tax=Tax(False),buy_fee=0,sell_fee=0,slippage=0,reinvest=False,dividend_tax=0)
            result = run({symbol:data[symbol]}, [symbol],build(kind,{"symbol":symbol}),cfg,data["KRW=X"].Close)
            stat = metrics(result)
            assert not result.daily.synthetic.any() and result.daily.cash.min() >= 0
            assert stat["final"] > 0 and stat["paid"] >= cfg.initial and -1 <= stat["mdd"] <= 0
            assert stat["xirr_status"] == "정상"
            assert stat["trades"] > (0 if kind=="hold" else 100)
            if kind=="hold":
                buy = result.trades.iloc[0]
                shares = buy.quantity
                distributions = 0.0
                history = data[symbol]
                for _,row in history.loc[buy.date:result.daily.index[-1]].iloc[1:].iterrows():
                    if row["Stock Splits"]:
                        shares *= row["Stock Splits"]
                final_price = result.daily[f"{symbol}_price"].iloc[-1]
                distributions = result.daily.dividends.sum()
                assert abs(result.daily.usd.iloc[-1] - (shares*final_price+distributions)) < .01
            print(f"{symbol} {kind:4} | KRW {stat['final']:,.0f} | XIRR {stat['xirr']:.2%} | MDD {stat['mdd']:.2%}",flush=True)


if __name__ == "__main__":
    main()
