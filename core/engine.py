from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from core.execution import submit
from core.portfolio import Portfolio
from core.tax import Tax
from data.provider import available_rate, trade_prices
from strategies.base import Context, Order, Targets

VERSION = "1.0.0"


@dataclass
class Settings:
    start: str = "2010-03-01"
    end: str | None = None
    initial: float = 100_000_000
    regular: float = 0
    frequency: str = "monthly"
    day: int = 1
    holiday: str = "next"
    increase: float = 0
    currency: str = "KRW"
    fx_mode: str = "market"
    fixed_fx: float = 1300
    fx_fee: float = 0
    buy_fee: float = .0005
    sell_fee: float = .0005
    slippage: float = .0005
    fractional: bool = True
    reinvest: bool = True
    dividend_tax: float = .15
    cash_rate: float = 0
    execution: str = "open"
    liquidate: bool = False
    tax: Tax = field(default_factory=Tax)
    flows: dict = field(default_factory=dict)
    tax_payment: str = "estimate"
    fund_shares: bool = False

    def validate(self):
        amounts = [self.initial, self.regular, self.fixed_fx, self.increase, self.cash_rate,
                   self.tax.deduction, *self.tax.other.values(), *self.flows.values()]
        costs = [self.fx_fee, self.buy_fee, self.sell_fee, self.slippage, self.dividend_tax, self.tax.rate]
        if not all(np.isfinite(amounts + costs)) or min(self.initial, self.regular, self.tax.deduction) < 0:
            raise ValueError("투자금 및 비용 설정을 확인하세요.")
        if (not all(0 <= v < 1 for v in costs) or self.fixed_fx <= 0
                or self.increase <= -1 or self.cash_rate <= -1 or not 1 <= self.day <= 31
                or self.currency not in {"USD", "KRW"} or self.fx_mode not in {"market", "fixed", "none"}
                or self.tax_payment not in {"estimate", "following_may"}
                or self.execution not in {"open", "close"} or self.holiday not in {"next", "previous"}
                or self.frequency not in {"daily", "weekly", "monthly"}):
            raise ValueError("환율, 주문 또는 일정 설정을 확인하세요.")


@dataclass
class Result:
    daily: pd.DataFrame
    trades: pd.DataFrame
    signals: pd.DataFrame
    warnings: list
    tax_years: dict


def schedule(index, frequency, day, holiday):
    if frequency == "daily":
        return set(index)
    if frequency == "weekly":
        if day > 5:
            raise ValueError("주간 일정은 월요일 1부터 금요일 5까지입니다.")
        starts = pd.period_range(index[0], index[-1], freq="W-SUN").start_time
        anchors = starts + pd.Timedelta(days=day - 1)
    else:
        starts = pd.period_range(index[0], index[-1], freq="M").start_time
        anchors = [date.replace(day=min(day, date.days_in_month)) for date in starts]
    dates = set()
    for date in anchors:
        if date < index[0] or date > index[-1]:
            continue
        if holiday == "next":
            i = index.searchsorted(date)
        else:
            i = index.searchsorted(date, side="right") - 1
        if 0 <= i < len(index):
            dates.add(index[i])
    return dates


def run(data, symbols, strategy, settings, fx=None, rates=None):
    settings.validate()
    symbols = list(dict.fromkeys(symbols))
    if not symbols or any(s not in data or data[s].empty for s in symbols):
        raise ValueError("거래 종목의 가격 데이터가 필요합니다.")
    frames = {s: trade_prices(frame) for s, frame in data.items()}
    index = frames[symbols[0]].index
    for symbol in symbols[1:]:
        index = index.intersection(frames[symbol].index)
    calendar = index
    index = index[(index >= pd.Timestamp(settings.start)) &
                  (index <= (pd.Timestamp(settings.end) if settings.end else index[-1]))]
    if len(index) < 2:
        raise ValueError("모든 거래 종목에 공통인 거래일이 2일 이상 필요합니다.")
    if settings.fx_mode == "market":
        if fx is None:
            raise ValueError("시장 환율 데이터가 필요합니다.")
        open_fx = available_rate(fx, index, strict=True)
        close_fx = available_rate(fx, index)
    else:
        open_fx = close_fx = pd.Series(settings.fixed_fx if settings.fx_mode == "fixed" else 1., index=index)
    if open_fx.isna().any() or (open_fx <= 0).any() or not np.isfinite(close_fx).all():
        raise ValueError("시작일 이전에 확인 가능한 환율이 필요합니다.")
    if settings.tax.enabled and settings.fx_mode == "none":
        raise ValueError("원화 세금 추정에는 시장 또는 고정 환율이 필요합니다.")
    interest = available_rate(rates, index, strict=True).fillna(settings.cash_rate) if rates is not None else pd.Series(settings.cash_rate, index=index)
    deposits = schedule(calendar, settings.frequency, settings.day, settings.holiday) if settings.regular else set()
    flow_map = {pd.Timestamp(date): float(value) for date, value in settings.flows.items()}
    if set(flow_map) - set(index):
        raise ValueError("수동 입출금일은 백테스트 기간 내 공통 거래일이어야 합니다.")
    bars = {s: frames[s].reindex(index) for s in symbols}
    widths = {s: frame.index.searchsorted(index, side="right") for s, frame in frames.items()}
    book = Portfolio(symbols)
    daily, trades, signals, warnings = [], [], [], []
    pending = []
    reinvest_orders = []
    realized_year, paid_year = {}, {}
    contributed = realized = usd_principal = krw_principal = taxes_paid = 0.0
    unit = 1.0
    payment_warning = set()
    prev_usd = prev_base = prev_krw = None
    prev_date = index[0]
    for i, date in enumerate(index):
        session = {s: bars[s].iloc[i] for s in symbols}
        opening = {s: row.Open for s, row in session.items()}
        closing = {s: row.Close for s, row in session.items()}
        fx_open, fx_close = open_fx.iat[i], close_fx.iat[i]
        base_open, base_close = (fx_open, fx_close) if settings.currency == "KRW" else (1., 1.)
        book.cash *= (1 + interest.iat[i]) ** ((date - prev_date).days / 365)
        dividends = 0.0
        next_reinvest = []
        for s, row in session.items():
            position = book.positions[s]
            if row["Stock Splits"]:
                position.shares *= row["Stock Splits"]
            income = position.shares * row.Dividends * (1 - settings.dividend_tax)
            dividends += income
            if income and settings.reinvest:
                next_reinvest.append(Order(s, "buy", income, reason="배당 재투자"))
        flow = (settings.initial if i == 0 else 0) + flow_map.get(date, 0)
        if date in deposits:
            flow += settings.regular * (1 + settings.increase) ** (date.year - index[0].year)
        if flow >= 0:
            usd_flow = flow / base_open * (1 - settings.fx_fee if settings.currency == "KRW" else 1)
        else:
            conversion = 1 - settings.fx_fee if settings.currency == "KRW" else 1
            withdrawal = min(-flow / (base_open * conversion), book.cash)
            if withdrawal + 1e-9 < -flow / (base_open * conversion):
                warnings.append(f"{date.date()} 출금 한도 초과")
            usd_flow = -withdrawal
            flow = -withdrawal * base_open * conversion
        book.cash += usd_flow
        paid_today = 0.0
        if settings.tax_payment == "following_may":
            for year, due in settings.tax.estimate(realized_year).items():
                if date.year < year+1 or (date.year == year+1 and date.month < 5):
                    continue
                outstanding = max(0., due-paid_year.get(year, 0))
                paid = min(outstanding, book.cash*fx_open)
                book.cash -= paid/fx_open
                paid_today += paid
                paid_year[year] = paid_year.get(year, 0) + paid
                if outstanding-paid > .01 and year not in payment_warning:
                    warnings.append(f"{year}년 귀속 세금 납부 현금 부족 · 남은 세액은 다음 거래일 재시도")
                    payment_warning.add(year)
            taxes_paid += paid_today
        contributed += flow
        usd_principal += flow / base_open
        krw_principal += flow / base_open * fx_open
        prices = opening if settings.execution == "open" else closing
        trade_fx = fx_open if settings.execution == "open" else fx_close
        orders = [replace(order,amount=order.amount*session[order.symbol]["Stock Splits"])
                  if order.side=="sell" and order.unit=="shares" and session[order.symbol]["Stock Splits"]
                  else order for order in pending] + reinvest_orders
        if i == len(index) - 1 and settings.liquidate:
            # The final-session liquidation is scheduled before the run.
            orders = [Order(s, "sell", p.shares, "shares", reason="종료일 청산")
                      for s, p in book.positions.items() if p.shares]
            prices, trade_fx = closing, fx_close
        fees = turnover = slippage_paid = shortfall = 0.0
        for order in sorted(orders, key=lambda order: order.side != "sell"):
            if order.symbol not in prices or order.amount <= 0:
                continue
            price = prices[order.symbol]
            quoted_fill = price * (1+settings.slippage if order.side=="buy" else 1-settings.slippage)
            if order.limit is not None and ((order.side == "buy" and quoted_fill > order.limit)
                                            or (order.side == "sell" and quoted_fill < order.limit)):
                continue
            quantity = order.amount / price if order.unit == "cash" else order.amount
            fee = settings.buy_fee if order.side == "buy" else settings.sell_fee
            if order.side == "buy" and order.unit == "cash":
                quantity /= (1 + fee) * (1 + settings.slippage)
            if (settings.fund_shares and order.side == "buy" and order.unit == "shares"
                    and order.reason == "정량 적립"):
                size = quantity if settings.fractional else np.floor(quantity)
                deficit = max(0., size * price * (1+fee) * (1+settings.slippage) - book.cash)
                conversion = 1-settings.fx_fee if settings.currency == "KRW" else 1
                flow += deficit * base_open / conversion
                contributed += deficit * base_open / conversion
                usd_principal += deficit / conversion
                krw_principal += deficit / conversion * fx_open
                book.cash += deficit
            trade = book.fill(order.symbol, order.side, quantity, price, trade_fx, fee,
                              settings.fractional, settings.slippage)
            cost = quantity * price * (1 + fee) * (1 + settings.slippage)
            capacity = book.cash + (0 if not trade else trade["gross"] + trade["fee"])
            if order.side == "buy" and cost > capacity + 1e-7:
                shortfall += (cost-capacity)*base_open
                warnings.append(f"{date.date()} {order.symbol} 매수 가능 현금 부족")
            if trade:
                trade.update(date=date, reason=order.reason, fx=trade_fx,
                             synthetic=bool(session[order.symbol].synthetic))
                trades.append(trade)
                fees += trade["fee"]
                slippage_paid += trade["slippage"]
                turnover += trade["gross"]
                realized += trade["gain"]
                if order.side == "sell":
                    realized_year[date.year] = realized_year.get(date.year, 0) + trade["gain_krw"]
        reinvest_orders = next_reinvest
        book.cash += dividends
        equity = book.value(closing)
        base_equity = equity * base_close
        denominator = (prev_base or 0) + flow
        usd_denominator = (prev_usd or 0) + flow / base_open
        ret = base_equity / denominator - 1 if denominator > 0 else np.nan
        usd_ret = equity / usd_denominator - 1 if usd_denominator > 0 else np.nan
        krw_denominator = (prev_krw or 0) + flow/base_open*fx_open
        krw_ret = equity*fx_close/krw_denominator-1 if krw_denominator > 0 else np.nan
        if np.isfinite(ret):
            unit *= 1 + ret
        unrealized = sum(p.shares * closing[s] - p.cost for s, p in book.positions.items())
        tax_model = Tax(settings.tax.enabled, settings.tax.deduction, settings.tax.rate,
                        {year:gain for year,gain in settings.tax.other.items() if year <= date.year})
        tax = sum(tax_model.estimate(realized_year).values())
        hypothetical = realized_year.copy()
        liquidation_gain = sum(p.shares * closing[s] * (1-settings.slippage) * (1-settings.sell_fee)
                               * fx_close - p.cost_krw for s, p in book.positions.items())
        hypothetical[date.year] = hypothetical.get(date.year, 0) + liquidation_gain
        liquidation_tax = sum(tax_model.estimate(hypothetical).values())
        liquidation_cost = sum(p.shares * closing[s] for s, p in book.positions.items()) * (
            1 - (1-settings.slippage) * (1-settings.sell_fee))
        row = dict(date=date, value=base_equity, usd=equity, cash=book.cash, principal=contributed,
                   usd_principal=usd_principal, krw_principal=krw_principal, flow=flow, fx=fx_close, ret=ret, usd_ret=usd_ret, krw_ret=krw_ret,
                   twr_index=unit, realized=realized, unrealized=unrealized, dividends=dividends,
                   fee=fees, slippage=slippage_paid, shortfall=shortfall, turnover=turnover, tax_krw=tax, paid_tax_krw=paid_today, after_tax=base_equity-(tax-taxes_paid)/fx_close*base_close,
                   liquidation_after_tax=base_equity-liquidation_cost*base_close-(liquidation_tax-taxes_paid)/fx_close*base_close,
                   synthetic=any(row.synthetic for row in session.values()))
        for s, pos in book.positions.items():
            row[f"{s}_synthetic"] = bool(session[s].synthetic)
            row.update({f"{s}_shares": pos.shares, f"{s}_average": pos.average,
                        f"{s}_value": pos.shares * closing[s], f"{s}_price": closing[s]})
        daily.append(row)
        history = {s: frame.iloc[:widths[s][i]] for s, frame in frames.items()}
        pending = strategy.signal(Context(date, history, book, contributed, flow, i == 0))
        if isinstance(pending, Targets):
            if (set(pending.weights) - set(symbols) or
                    not all(np.isfinite(w) and 0 <= w <= 1 for w in pending.weights.values())
                    or sum(pending.weights.values()) > 1 + 1e-10):
                raise ValueError("목표 비중 또는 종목이 유효하지 않습니다.")
            signals.append(dict(date=date, action="목표 비중", detail=str(pending.weights), reason=pending.reason))
            pending = submit(pending,book,closing)
        else:
            for order in pending:
                if (order.symbol not in symbols or order.side not in {"buy", "sell"}
                        or not np.isfinite(order.amount) or order.amount < 0):
                    raise ValueError("전략 주문이 유효하지 않습니다.")
                signals.append(dict(date=date, action=order.side, detail=order.symbol, reason=order.reason))
        prev_usd, prev_base, prev_krw, prev_date = equity, base_equity, equity*fx_close, date
    return Result(pd.DataFrame(daily).set_index("date"), pd.DataFrame(trades), pd.DataFrame(signals),
                  warnings, tax_model.estimate(realized_year))
