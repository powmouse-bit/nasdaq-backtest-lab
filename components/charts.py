import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.indicators import average, rsi
from core.metrics import drawdowns, period_returns

COLORS = ("#4B92FF", "#39D6A3", "#B096FF", "#F7B965", "#FC7288")
NEG = "#F87185"


def figure(title, dark=True, *, height=340, scale="linear", fmt=None):
    fig = go.Figure()
    fig.update_layout(title=dict(text=title, font=dict(size=17), x=.025), height=height,
                      paper_bgcolor="#151E30" if dark else "#FFFFFF",
                      plot_bgcolor="#151E30" if dark else "#FFFFFF",
                      font=dict(color="#CBD7EB" if dark else "#34465D", family="Arial, sans-serif"),
                      hovermode="x unified", separators=".,", margin=dict(t=62,l=33,r=25,b=30),
                      legend=dict(orientation="h", y=1.015, x=0),
                      yaxis=dict(type=scale, tickformat=fmt, separatethousands=fmt is None, gridcolor="#28364E" if dark else "#E6EBF3"),
                      xaxis=dict(showgrid=False))
    return fig


def line(fig, x, y, label, color=COLORS[0], **options):
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=label,
                             line=dict(color=color, width=2.1, **options)))


def asset(result, currency="KRW", dark=True, scale="linear"):
    d = result.daily
    account = d.value if currency == "BASE" else d.usd*d.fx if currency == "KRW" else d.usd
    fig = figure("총자산과 순납입 원금", dark, scale=scale, height=390)
    fig.update_yaxes(hoverformat=",.2f")
    line(fig, d.index, account.where(~d.synthetic), "실제 가격 구간", COLORS[0])
    mask = d.synthetic | d.synthetic.shift(1, fill_value=False)
    if mask.any():
        line(fig, d.index, account.where(mask), "가상 가격 포함", COLORS[2], dash="dot")
    principal = d.principal if currency == "BASE" else d.krw_principal if currency == "KRW" else d.usd_principal
    line(fig, d.index, principal, "순납입 원금", "#8393AE", dash="dash")
    fig.update_xaxes(rangeselector=dict(buttons=[
        dict(count=1, label="1년", step="year", stepmode="backward"),
        dict(count=3, label="3년", step="year", stepmode="backward"), dict(step="all", label="전체")],
        bgcolor="#273750" if dark else "#E4EAF3", activecolor="#3663A1" if dark else "#BED6FA"))
    return fig


def risk(results, dark=True):
    fig = figure("현금흐름 조정 낙폭", dark, height=300, fmt=".0%")
    for i, (label, result) in enumerate(results.items()):
        d = result.daily
        line(fig, d.index, drawdowns(d.twr_index), label, COLORS[i % len(COLORS)])
    return fig


def growth(results, dark=True, scale="linear"):
    fig = figure("전략별 TWR 지수", dark, height=380, scale=scale)
    for i, (label, result) in enumerate(results.items()):
        d = result.daily
        color = COLORS[i % len(COLORS)]
        line(fig, d.index, 100*d.twr_index.where(~d.synthetic), label, color)
        mask = d.synthetic | d.synthetic.shift(1, fill_value=False)
        if mask.any():
            line(fig, d.index, 100*d.twr_index.where(mask), label+" · 가상 포함", color, dash="dot")
    return fig


def calendar_charts(daily, dark=True):
    annual = period_returns(daily, "YE")
    yearly = figure("연도별 수익률", dark, fmt=".0%")
    yearly.add_bar(x=annual.index.year, y=annual, marker_color=np.where(annual >= 0, COLORS[1], NEG))
    months = period_returns(daily, "ME")
    matrix = pd.DataFrame({"year":months.index.year, "month":months.index.month, "ret":months.values})
    matrix = matrix.pivot(index="year", columns="month", values="ret").reindex(columns=range(1,13))
    heat = figure("월별 수익률 히트맵", dark, height=max(310, min(700, 22*len(matrix)+100)))
    heat.add_heatmap(x=[f"{m}월" for m in matrix.columns], y=matrix.index, z=matrix,
                     colorscale=[[0,NEG], [.5,"#273750"], [1,COLORS[1]]], zmid=0,
                     colorbar=dict(tickformat=".0%"), hovertemplate="%{y}년 %{x}<br>%{z:.2%}<extra></extra>")
    return yearly, heat


def allocation(daily, dark=True):
    fig = figure("종목별 보유 비중과 현금", dark, fmt=".0%")
    symbols = [c[:-7] for c in daily if c.endswith("_shares")]
    total = daily.usd.replace(0, np.nan)
    for i, (label, values) in enumerate([("현금", daily.cash)]+[(s,daily[f"{s}_value"]) for s in symbols]):
        fig.add_scatter(x=daily.index, y=values/total, mode="lines", name=label, stackgroup="weights",
                        line=dict(color=COLORS[i % len(COLORS)], width=1))
    return fig


def cash_weight(daily, dark=True):
    fig = figure("현금 보유 비중",dark,height=260,fmt=".0%")
    line(fig,daily.index,daily.cash/daily.usd.replace(0,np.nan),"현금",COLORS[1])
    return fig


def trades_plot(result, symbol, dark=True):
    d = result.daily
    fig = figure(f"{symbol} 가격과 거래 체결", dark)
    estimated = d[f"{symbol}_synthetic"]
    line(fig, d.index, d[f"{symbol}_price"].where(~estimated), "실제 가격")
    if estimated.any():
        line(fig, d.index, d[f"{symbol}_price"].where(estimated), "가상 가격 포함", COLORS[2], dash="dot")
    if not result.trades.empty:
        for side, color, label in [("buy",COLORS[1],"매수"),("sell",NEG,"매도")]:
            t = result.trades.query("side == @side and symbol == @symbol")
            fig.add_scatter(x=t.date, y=t.price, text=t.reason, mode="markers", name=label,
                            marker=dict(size=8, color=color, symbol="triangle-up" if side=="buy" else "triangle-down"))
    return fig


def extra_charts(daily, currency, dark=True):
    fx = figure("USD/KRW 환율", dark)
    fx.update_yaxes(hoverformat=",.2f")
    line(fx, daily.index, daily.fx, "USD/KRW")
    contribution = figure("환율 기여도 · 누적 수익률 차이", dark, fmt=".0%")
    local = (1+daily.usd_ret.fillna(0)).cumprod()
    krw = (1+daily.krw_ret.fillna(0)).cumprod()
    line(contribution, daily.index, krw-local, "KRW TWR − USD TWR")
    pnl = figure("실현 및 미실현 손익", dark)
    pnl.update_yaxes(hoverformat=",.2f")
    line(pnl, daily.index, daily.realized, "실현 · USD", COLORS[1])
    line(pnl, daily.index, daily.unrealized, "미실현 · USD", COLORS[2])
    return fx, contribution, pnl


def indicators(frame, symbol, dark=True):
    values = frame["Adj Close"]
    fig = figure(f"{symbol} 수정주가와 이동평균선", dark)
    line(fig, values.index, values, "수정주가")
    for i, window in enumerate((5,20,60,120,200)):
        line(fig, values.index, average(values, window), f"{window}일 SMA", COLORS[(i+1)%len(COLORS)])
    lower = figure(f"{symbol} RSI (14)", dark, height=270)
    line(lower, values.index, rsi(values), "RSI")
    for level in (30,70):
        lower.add_hline(y=level, line_dash="dot", line_color="#8699B5")
    return fig, lower
