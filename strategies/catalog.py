from copy import deepcopy

from strategies.builtin import Accumulate, DrawdownBuy, Infinite, MovingAverage, Rebalance, RsiStrategy, Switch
from strategies.custom import Custom
from strategies.tripod import Tripod

LABELS = {"hold": "거치식", "dca": "정액 적립식", "shares": "정량 적립식",
          "drawdown": "하락률 분할매수", "switch": "레버리지 전환", "ma": "이동평균선",
          "rsi": "RSI", "infinite": "무한매수 · 사용자 정의", "tripod": "트라이팟 · 사용자 정의",
          "rebalance": "포트폴리오 리밸런싱", "custom": "사용자 정의"}
LEVELS = [[.15, .25], [.25, .50], [.35, 1.]]
DEFAULTS = {
    "hold": {"symbol": "QLD"}, "dca": {"symbol": "QLD"}, "shares": {"symbol": "QLD", "quantity": 1, "cadence": "daily"},
    "drawdown": {"symbol": "QLD", "reference": "QQQ", "levels": [[.10,.10],[.20,.20],[.30,.30],[.40,.40]]},
    "switch": {"symbol": "QLD", "reference": "QQQ", "target": "TQQQ", "levels": LEVELS},
    "ma": {"symbol": "QLD", "reference": "QQQ", "window": 200}, "rsi": {"symbol": "QLD", "reference": "QQQ"},
    "infinite": {"symbol": "TQQQ", "slices": 40, "gain": .1}, "rebalance": {"weights": {"QLD": .7, "TQQQ": .3}},
    "custom": {"rules": []}, "tripod": {"rules": []},
}
PRESETS = {
    "A · QQQ 장기 거치식": ("hold", {"symbol":"QQQ"}),
    "B · QLD 장기 거치식": ("hold", {"symbol":"QLD"}),
    "C · TQQQ 장기 거치식": ("hold", {"symbol":"TQQQ"}),
    "D · QLD 매월 100만원 적립식": ("dca", DEFAULTS["dca"]),
    "E · QLD 매일 1주 매수": ("shares", DEFAULTS["shares"]),
    "F · TQQQ 매일 1주 매수": ("shares", DEFAULTS["shares"] | {"symbol":"TQQQ"}),
    "G · QLD + TQQQ 하락장 전환": ("switch", DEFAULTS["switch"]),
    "H · QQQ 200일 이동평균선 기반 QLD": ("ma", DEFAULTS["ma"]),
    "I · QLD 70% + TQQQ 30%": ("rebalance", DEFAULTS["rebalance"]),
    "J · TQQQ 분할매수 및 목표 매도": ("infinite", DEFAULTS["infinite"]),
}


def build(kind, params):
    params = deepcopy(params)
    if kind in {"hold", "dca", "shares"}:
        return Accumulate(mode=kind, **params)
    classes = {"drawdown": DrawdownBuy, "switch": Switch, "ma": MovingAverage,
               "rsi": RsiStrategy, "infinite": Infinite, "rebalance": Rebalance,
               "custom": Custom, "tripod": Tripod}
    return classes[kind](**params)


def universe(params):
    traded = set(params.get("weights", {}))
    observed = set()
    for name in ("symbol", "target", "fallback"):
        if params.get(name):
            traded.add(params[name])
    if params.get("reference"):
        observed.add(params["reference"])
    for rule in params.get("rules", []):
        action = rule["action"]
        if action.get("symbol") and action["kind"] not in {"stop", "cash"}:
            traded.add(action["symbol"])
        traded.update(action.get("weights", {}))
        for cond in rule["conditions"]:
            if cond.get("symbol") and cond["measure"] != "cash":
                if cond["measure"] == "position_gain":
                    traded.add(cond["symbol"])
                else:
                    observed.add(cond["symbol"])
    if not traded:
        traded.add("QQQ")
    return sorted(traded), sorted(traded | observed)
