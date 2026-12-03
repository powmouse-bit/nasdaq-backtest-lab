from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from threading import Event
import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st

from components import charts
from components.forms import rule_builder, settings_form, strategy_form
from core.engine import Settings, VERSION, run
from core.metrics import metrics
from core.research import CRISES, rolling, search, stress, walk_forward
from core.synthetic_etf import extend
from core.tax import Tax
from data.provider import MarketCache, SYMBOLS, from_csv, ticker
from database.storage import Storage
from strategies.catalog import PRESETS, build, universe

st.set_page_config(page_title="NASDAQ Backtest Lab", page_icon="📈", layout="wide",
                   initial_sidebar_state="auto")

CACHE = MarketCache(Path(__file__).parent / ".lab-cache")
PAGES = ("홈 대시보드", "단일 전략 백테스트", "복수 전략 비교", "사용자 정의 전략 빌더",
         "전략 최적화", "폭락장 분석", "투자 시작일 분석", "매매 기록", "저장한 전략", "데이터 및 환경 설정")
ICONS = ("◫", "▷", "⇄", "⌘", "◎", "↘", "◷", "≡", "◇", "⚙")
METRICS = {
    "initial":"첫 거래일 순납입", "paid":"총 납입 원금", "final":"최종 평가금액", "profit":"순손익",
    "simple_return":"총 납입 대비 순손익", "twr":"TWR", "cagr":"TWR 연복리", "xirr":"XIRR",
    "xirr_status":"XIRR 상태", "mdd":"MDD", "volatility":"연환산 변동성", "sharpe":"Sharpe",
    "sortino":"Sortino", "calmar":"Calmar", "max_money_loss":"최대 원금 손실", "mdd_date":"최대 낙폭 발생일",
    "recovery":"고점부터 회복까지 (달력일)", "underwater_days":"최장 고점 미회복 (거래일)",
    "loss_streak":"최장 연속 손실 (거래일)", "trades":"거래 횟수", "turnover":"매매 회전율",
    "cash_weight":"평균 현금 비중", "additional":"첫날 이후 추가 납입", "fees_usd":"거래 수수료 (USD)",
    "max_shortfall":"일일 최대 매수 자금 부족", "slippage_usd":"슬리피지 합계 (USD)",
    "tax_krw":"실현 양도세 추정액 (KRW)", "after_tax":"실제 매매 기준 세후 자산", "before_tax":"양도세 미반영 평가금액",
    "liquidation_after_tax":"최종 전량 매도 가정 세후 자산",
}
PERCENT = {"simple_return","twr","cagr","xirr","mdd","volatility","cash_weight","turnover"}
COLS = {"date":"거래일", "side":"방향", "symbol":"티커", "quantity":"체결 수량", "requested":"주문 수량",
        "price":"체결가 (USD)", "gross":"거래금액 (USD)", "fee":"수수료 (USD)", "gain":"실현손익 (USD)",
        "gain_krw":"실현손익 (KRW)", "fx":"환율", "reason":"사유", "slippage":"슬리피지 (USD)",
        "synthetic":"가상 가격", "action":"행동", "detail":"상세"}


def style(dark):
    bg, panel, ink, muted, border = ("#0B1120","#151E30","#EDF3FF","#94A7C4","#253450") if dark else (
        "#F2F6FC","#FFFFFF","#15243B","#536982","#D5DFEF")
    st.markdown(f"""<style>
    .stApp {{background:{bg};color:{ink};}}
    .block-container {{max-width:1420px;padding:3.1rem 2.75rem 3rem;}}
    [data-testid="stSidebar"] {{background:{panel};border-right:1px solid {border};}}
    h1,h2,h3,[data-testid="stMetricValue"] {{color:{ink};letter-spacing:-.035em;}}
    [data-testid="stMetric"] {{background:{panel};border:1px solid {border};border-radius:14px;padding:17px 19px;}}
    [data-testid="stMetricLabel"],[data-testid="stCaptionContainer"] {{color:{muted};}}
    [data-testid="stPlotlyChart"] {{border:1px solid {border};border-radius:15px;overflow:hidden;}}
    .hero {{padding:34px 35px;background:radial-gradient(ellipse at top right,#164279 0%,#121F3A 49%,#111A2D 100%);
      border:1px solid #2A4670;border-radius:20px;margin:4px 0 19px;}}
    .hero h1 {{color:#F4F8FF;font-size:clamp(30px,5vw,53px);line-height:1.12;margin:10px 0 12px;padding:0;}}
    .hero p {{color:#AEBDD7;margin:0;max-width:580px;font-size:15px;}}
    .hero .tag {{color:#85B8FF;font-size:11px;font-weight:800;letter-spacing:.14em;}}
    .brand {{font-weight:800;font-size:17px;color:{ink};letter-spacing:-.025em;margin:4px 0 19px;}}
    .brand span {{background:#2457A6;color:#FFFFFF;border-radius:8px;padding:4px 8px;margin-right:8px;}}
    .stButton button {{min-height:42px;border-radius:9px;}}
    .stButton button[kind="primary"] {{font-weight:700;}}
    @media(max-width:700px) {{
        .block-container {{padding:3.2rem 1rem 2rem;}}
        .hero {{padding:23px 19px;}}
        [data-testid="stMetric"] {{padding:12px;}}
        [data-testid="stMetricValue"] {{font-size:1.38rem;}}
    }}
    </style>""", unsafe_allow_html=True)


def plot(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo":False, "responsive":True,
                                                  "toImageButtonOptions":{"format":"png","scale":2}})


def state():
    defaults = {"uploads":{}, "storage":None, "last":None, "job":None, "light":False,
                "synthetic":False, "expense2":.0095, "expense3":.0095, "spread":.01,
                "tracking":0., "market_interest":False}
    for name,value in defaults.items():
        if name not in st.session_state:
            st.session_state[name] = value
    if st.session_state.storage is None:
        st.session_state.storage = Storage()


def get_series(symbol, refresh=False):
    uploaded = st.session_state.uploads.get(symbol)
    if uploaded is not None:
        return uploaded, {"출처":"사용자 업로드 CSV", "시작":str(uploaded.index[0].date()),
                          "종료":str(uploaded.index[-1].date()), "상태":"세션 데이터"}
    return CACHE.load(symbol, refresh)


def synthetic_settings():
    return {key:st.session_state[key] for key in
            ("synthetic", "expense2", "expense3", "spread", "tracking", "market_interest")}


def prepare(params, settings, assumptions=None):
    assumptions = assumptions if assumptions is not None else synthetic_settings()
    traded, observed = universe(params)
    symbols = set(observed)
    if assumptions["synthetic"] and symbols.intersection({"QLD","TQQQ"}):
        symbols.update(("QQQ","^IRX"))
    if settings.fx_mode == "market":
        symbols.add("KRW=X")
    if assumptions["market_interest"]:
        symbols.add("^IRX")
    data, source = {}, {}
    # Downloads are isolated from session state. Uploaded frames remain session-private.
    uploads = st.session_state.uploads
    remote = sorted(symbols - uploads.keys())
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(zip(remote, pool.map(CACHE.load, remote)))
    for symbol in sorted(symbols):
        data[symbol], source[symbol] = get_series(symbol) if symbol in uploads else results[symbol]
    fx = data.pop("KRW=X").Close if "KRW=X" in data else None
    rate = data.pop("^IRX").Close/100 if "^IRX" in data else None
    if assumptions["synthetic"]:
        for symbol, multiplier in (("QLD",2),("TQQQ",3)):
            if symbol in data:
                data[symbol] = extend(data[symbol], data["QQQ"], multiplier,
                                      assumptions[f"expense{multiplier}"], assumptions["spread"],
                                      rate, assumptions["tracking"])
                source[symbol]["가상 시작"] = str(data[symbol].index[0].date())
    return traded, data, fx, rate if assumptions["market_interest"] else None, source


def payload(kind, params, settings, source=None, result=None, assumptions=None):
    base = dict(schema=1, strategy=kind, params=params, settings=asdict(settings),
                assumptions=assumptions if assumptions is not None else synthetic_settings(),
                engine=VERSION, source=source or {}, executed=datetime.now(timezone.utc).isoformat())
    if result is not None:
        base["metrics"] = metrics(result)
        base["as_of"] = str(result.daily.index[-1].date())
        base["daily_csv"] = result.daily.to_csv()
        base["trades_csv"] = result.trades.to_csv(index=False)
    return base


def persisted_settings(item):
    if item["schema"] != 1:
        raise ValueError("지원하지 않는 JSON 설정 버전입니다.")
    cfg = dict(item["settings"])
    tax = dict(cfg.pop("tax"))
    tax["other"] = {int(k):v for k,v in tax.get("other", {}).items()}
    settings = Settings(**cfg, tax=Tax(**tax))
    settings.validate()
    build(item["strategy"], item["params"])
    return settings


def research(kind, params, settings, inputs):
    symbols, data, fx, rate, _ = inputs
    def evaluate(configuration, overrides):
        model = dict(params)
        overrides = dict(overrides)
        if kind == "switch":
            levels = [list(pair) for pair in params["levels"]]
            if "entry" in overrides or "weight" in overrides:
                entry = float(overrides.pop("entry", levels[0][0]))
                weight = float(overrides.pop("weight", levels[0][1]))
                levels = [[entry, weight], *[pair for pair in levels[1:] if pair[0] > entry]]
            model["levels"] = levels
        for key, value in overrides.items():
            model[key] = int(value) if key in {"window","days","slices"} else value
        symbols_needed, _ = universe(model)
        if set(symbols_needed) - set(symbols):
            raise ValueError("탐색은 사전에 불러온 거래 종목 범위에서만 가능합니다.")
        return run(data, symbols_needed, build(kind, model), configuration, fx, rate)
    return evaluate


def headline(result, currency):
    stat = metrics(result)
    columns = st.columns(4)
    columns[0].metric("최종 평가금액", money(stat["final"],currency))
    columns[1].metric("총 납입 원금", money(stat["paid"],currency))
    columns[2].metric("누적 TWR", f'{stat["twr"]:+.2%}')
    columns[3].metric("최대 낙폭", f'{stat["mdd"]:.2%}')


def money(value, currency):
    return f"₩{value:,.0f}" if currency=="KRW" else f"${value:,.2f}"


def report_table(stat):
    rows = []
    for key, value in stat.items():
        if isinstance(value, (float,int,np.number)):
            shown = "—" if not np.isfinite(value) else f"{value:.2%}" if key in PERCENT else f"{value:,.2f}"
        else:
            shown = str(value)
        rows.append((METRICS.get(key,key), shown))
    return pd.DataFrame(rows,columns=["성과 지표","값"])


def chart_options(currency, key):
    left,right = st.columns(2)
    selected = left.selectbox("표시 통화", ["BASE", "USD"] if currency=="KRW" else ["BASE","KRW"],
                              format_func=lambda x:currency if x=="BASE" else x,key=key+"cur")
    scale = right.selectbox("자산 축", ["linear","log"],format_func={"linear":"선형","log":"로그"}.get,key=key+"scale")
    return selected,scale


def home(dark):
    st.markdown("""<section class="hero"><div class="tag">NASDAQ-100 · ETF RESEARCH</div>
    <h1>NASDAQ Backtest Lab</h1>
    <p>QQQ·QLD·TQQQ의 장기 투자 성과와 하락장 위험을 과거 데이터로 비교하세요.</p></section>""",
                unsafe_allow_html=True)
    a,b,_ = st.columns([1.15,1,3])
    a.button("백테스트 실행",type="primary",on_click=lambda:st.session_state.update(nav=PAGES[1]),width="stretch")
    b.button("전략 비교",on_click=lambda:st.session_state.update(nav=PAGES[2]),width="stretch")
    last = st.session_state.last
    if last:
        st.subheader("최근 백테스트")
        result, item, _ = last
        cfg = item["settings"]
        headline(result,cfg["currency"])
        plot(charts.asset(result,"BASE",dark))
        st.caption(f"사용한 마지막 거래일 · {item['as_of']}")
        return
    st.subheader("나스닥 ETF 성과")
    try:
        with st.spinner("실제 ETF 데이터를 불러오는 중"):
            with ThreadPoolExecutor(max_workers=3) as pool:
                loaded = list(pool.map(CACHE.load, ["QQQ","QLD","TQQQ"]))
        data = dict(zip(("QQQ","QLD","TQQQ"), [f for f,_ in loaded]))
        common_start = max(max(f.index[0] for f in data.values()), pd.Timestamp("2010-03-01"))
        common_end = min(f.index[-1] for f in data.values())
        aligned = pd.concat({s:f["Adj Close"] for s,f in data.items()},axis=1).dropna().loc[common_start:common_end]
        if len(aligned) < 2:
            raise ValueError("공통 거래 기간이 부족합니다.")
        choice = st.segmented_control("기간", ["1년","3년","5년","전체"], default="전체", label_visibility="collapsed")
        if choice != "전체" and choice:
            aligned = aligned.loc[aligned.index[-1]-pd.DateOffset(years=int(choice[0])):]
        normalized = aligned/aligned.iloc[0]
        cards = st.columns(3)
        for i,s in enumerate(aligned):
            change = normalized[s].iloc[-1]-1
            cards[i].metric(f"{s} · 일일 {i+1}배",f"{change:+,.1%}",help=f"수정주가 · {aligned.index[0].date()}부터")
        fig = charts.figure("수정주가 기준 누적 수익률", dark, height=440, fmt=".0%")
        for i,s in enumerate(normalized):
            charts.line(fig, normalized.index, normalized[s]-1, s, charts.COLORS[i])
        plot(fig)
        st.caption(f"Yahoo Finance · 실제 ETF · 공통 기간 {aligned.index[0].date()} ~ {aligned.index[-1].date()} (미국 거래일)")
        for source in (source for _,source in loaded if "실패" in source["상태"]):
            st.caption(f"{source['출처']} · {source['상태']}")
    except (ValueError, OSError) as exc:
        st.warning(f"시장 데이터를 표시할 수 없습니다. {exc}")


def show_result(result, item, data, dark):
    stat = metrics(result)
    cfg = item["settings"]
    headline(result,cfg["currency"])
    st.caption(f"거래일 {result.daily.index[0].date()} ~ {result.daily.index[-1].date()} · 미국 증시 기준")
    if result.daily.synthetic.any():
        st.warning("점선으로 표시한 가상 레버리지 구간은 비용과 단기금리를 적용한 추정치입니다.")
    if result.warnings:
        with st.expander(f"현금 및 체결 경고 {len(result.warnings)}건"):
            st.write(result.warnings[:100])
    sections = ["자산과 위험","기간 수익률","배분·매매·지표","환율과 손익","세금·내보내기"]
    selected_section = st.segmented_control("결과 보기",sections,default=sections[0],label_visibility="collapsed")
    if selected_section in {None, sections[0]}:
        currency, scale = chart_options(cfg["currency"],"result")
        plot(charts.asset(result,currency,dark,scale))
        plot(charts.risk({"전략":result},dark))
        st.dataframe(report_table(stat),hide_index=True,width="stretch")
    elif selected_section == sections[1]:
        for figure in charts.calendar_charts(result.daily,dark):
            plot(figure)
    elif selected_section == sections[2]:
        plot(charts.allocation(result.daily,dark))
        plot(charts.cash_weight(result.daily,dark))
        symbols = [name[:-7] for name in result.daily if name.endswith("_shares")]
        selected = st.selectbox("거래 차트 티커",symbols)
        plot(charts.trades_plot(result,selected,dark))
        signal_symbol = st.selectbox("지표 티커",list(data),index=list(data).index(selected))
        for figure in charts.indicators(data[signal_symbol].loc[cfg["start"]:cfg["end"]],signal_symbol,dark):
            plot(figure)
    elif selected_section == sections[3]:
        if cfg["fx_mode"] != "none":
            for figure in charts.extra_charts(result.daily,cfg["currency"],dark):
                plot(figure)
        else:
            plot(charts.extra_charts(result.daily,cfg["currency"],dark)[-1])
    elif selected_section == sections[4]:
        st.dataframe(report_table({key:stat[key] for key in ("before_tax","tax_krw","after_tax","liquidation_after_tax")}),
                     hide_index=True,width="stretch")
        if result.tax_years:
            label = "연도별 실현 양도세 추정 (원)"
            st.dataframe(pd.Series(result.tax_years, name=label),width="stretch",
                         column_config={label: st.column_config.NumberColumn(format="localized")})
        st.caption("세액은 추정치입니다. 배당 종합과세, 거주 요건, 증권사 취득원가 처리와 세법 변경에 따라 달라질 수 있습니다.")
        st.dataframe(pd.DataFrame(item["source"]).T,width="stretch")
        name = st.text_input("저장 이름", "나의 백테스트")
        if st.button("전략과 결과 저장"):
            st.session_state.storage.save(name,item)
            st.success("현재 세션에 저장했습니다.")
        export(result,item)


def json_export(item):
    settings_only = {k:v for k,v in item.items() if k not in {"daily_csv","trades_csv","metrics"}}
    st.download_button("설정 JSON",json.dumps(settings_only,ensure_ascii=False,indent=2,default=str),
                       "nasdaq-strategy.json","application/json")


def export(result,item):
    st.download_button("매매 기록 CSV",result.trades.rename(columns=COLS).to_csv(index=False).encode("utf-8-sig"),
                       "trades.csv","text/csv")
    st.download_button("성과 지표 CSV",report_table(metrics(result)).to_csv(index=False).encode("utf-8-sig"),
                       "metrics.csv","text/csv")
    workbook = BytesIO()
    with pd.ExcelWriter(workbook,engine="openpyxl") as writer:
        result.daily.to_excel(writer,sheet_name="일별 원장")
        result.trades.rename(columns=COLS).to_excel(writer,sheet_name="매매",index=False)
        report_table(metrics(result)).to_excel(writer,sheet_name="성과",index=False)
    st.download_button("엑셀 통합 문서",workbook.getvalue(),"backtest.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    json_export(item)


def execute(kind, params, settings, assumptions=None):
    settings.validate()
    inputs = prepare(params,settings,assumptions)
    if settings.end is not None and settings.start > settings.end:
        raise ValueError("시작일이 종료일보다 늦습니다.")
    signature = hashlib.sha256(json.dumps([kind,params,asdict(settings),assumptions or synthetic_settings(),
                                          inputs[4]],default=str,sort_keys=True).encode())
    for frame in inputs[1].values():
        signature.update(pd.util.hash_pandas_object(frame,index=True).values.tobytes())
    for vector in inputs[2:4]:
        if vector is not None:
            signature.update(pd.util.hash_pandas_object(vector,index=True).values.tobytes())
    key = signature.hexdigest()
    saved = st.session_state.get("result_cache")
    if saved and saved[0] == key:
        return saved[1]
    evaluate = research(kind,params,settings,inputs)
    result = evaluate(settings,{})
    if settings.tax.enabled and settings.tax_payment == "following_may":
        no_tax = replace(settings, tax=replace(settings.tax,enabled=False))
        result.daily["before_tax"] = evaluate(no_tax,{}).daily.value
    item = payload(kind,params,settings,inputs[-1],result,assumptions)
    output = (result,item,inputs[1])
    st.session_state.result_cache = (key,output)
    return output


def single(dark):
    st.title("단일 전략 백테스트")
    with st.expander("전략 설정", expanded=True):
        kind, params = strategy_form()
    settings = settings_form(1_000_000. if kind=="dca" else 0.)
    if st.button("백테스트 실행",type="primary"):
        with st.spinner("가격 확인 및 백테스트 실행 중"):
            st.session_state.last = execute(kind,params,settings)
    if st.session_state.last:
        show_result(*st.session_state.last,dark)


def compare(dark):
    st.title("복수 전략 비교")
    names = st.multiselect("비교할 전략", [*PRESETS,*[f"저장 · {name}" for name in st.session_state.storage.names()]],
                           default=list(PRESETS)[:3], max_selections=8)
    common = st.checkbox("동일한 기간과 외부 납입 적용",True)
    settings = settings_form(0.,key="compare")
    if st.button("전략 비교 실행",type="primary"):
        if len(names)<2:
            raise ValueError("전략을 2개 이상 선택하세요.")
        cases = []
        with st.spinner("전략별 백테스트 실행 중"):
            for name in names:
                if name in PRESETS:
                    kind, params = PRESETS[name]
                    cfg = replace(settings,fund_shares=False) if common else settings if kind!="dca" else replace(
                        settings, regular=1_000_000 if settings.currency=="KRW" else 1_000_000/1300)
                    assumptions = None
                else:
                    item = st.session_state.storage.load(name.removeprefix("저장 · "))
                    kind, params = item["strategy"], item["params"]
                    cfg = replace(settings,fund_shares=False) if common else persisted_settings(item)
                    assumptions = None if common else item.get("assumptions")
                cases.append((name,kind,params,cfg,assumptions,prepare(params,cfg,assumptions)))
            if common:
                calendar = None
                for _,_,_,_,_,(symbols,data,*_) in cases:
                    for symbol in symbols:
                        current = data[symbol].index
                        calendar = current if calendar is None else calendar.intersection(current)
                calendar = calendar[(calendar>=pd.Timestamp(settings.start)) &
                                    (calendar<=pd.Timestamp(settings.end or calendar[-1]))]
                if len(calendar)<2:
                    raise ValueError("공통 거래일이 부족합니다.")
                cfg = replace(settings,start=str(calendar[0].date()),end=str(calendar[-1].date()),fund_shares=False)
            results = {}
            for name,kind,params,private,assumptions,inputs in cases:
                if common:
                    symbols,data,fx,rate,metadata = inputs
                    limited = {s: frame.loc[(frame.index < calendar[0]) | frame.index.isin(calendar)]
                               if s in symbols else frame for s,frame in data.items()}
                    inputs = (symbols,limited,fx,rate,metadata)
                else:
                    cfg = private
                results[name] = (research(kind,params,cfg,inputs)(cfg,{}),cfg.currency)
        st.session_state.comparison = results
    results = st.session_state.get("comparison")
    if results:
        presentation = {name:result for name,(result,_) in results.items()}
        plot(charts.growth(presentation,dark))
        plot(charts.risk(presentation,dark))
        rows = []
        for name,(result,cur) in results.items():
            stat = metrics(result)
            rows.append({"전략":name,"납입 원금":money(stat["paid"],cur),"최종 자산":money(stat["final"],cur),
                         "TWR":stat["twr"],"XIRR":stat["xirr"],"XIRR 상태":stat["xirr_status"],"MDD":stat["mdd"],
                         "가상 구간":bool(result.daily.synthetic.any())})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch",
                     column_config={col:st.column_config.NumberColumn(format="percent") for col in ("TWR","XIRR","MDD")})


def builder():
    st.title("사용자 정의 전략 빌더")
    kind = st.radio("전략 모듈", ["custom","tripod"], horizontal=True,
                    format_func={"custom":"사용자 정의","tripod":"트라이팟 · 사용자 제공 규칙"}.get)
    st.caption("비율은 20%를 0.20으로 입력하세요. 현금 기준 매수 금액은 USD입니다.")
    if kind=="tripod":
        st.info("트라이팟 원문이 확인되지 않아 입력한 조건과 행동으로 실행합니다.")
    params = rule_builder(kind)
    if st.button("규칙 적용", type="primary"):
        st.session_state[f"rules_{kind}"] = params
        st.success("단일 전략에서 직접 설정을 선택하면 이 규칙을 실행할 수 있습니다.")
    with st.expander("규칙 JSON 보기"):
        st.json(params)


def grid_space(kind):
    configurations = {
        "switch": {"entry":("-10% ~ -50% 진입 하락폭",.10,.50,.05),
                   "weight":("전환 비중",.10,1.,.10)},
        "ma": {"window":("이동평균 기간",20.,250.,20.)},
        "rsi": {"low":("매수 RSI",20.,40.,5.), "high":("매도 RSI",60.,80.,5.)},
        "infinite": {"gain":("목표 수익률",.05,.25,.05), "slices":("분할 횟수",10.,40.,10.)},
    }
    space = {}
    for name,(label,lo,hi,step) in configurations.get(kind,{}).items():
        a,b,c = st.columns(3)
        low = a.number_input(f"{label} 시작", value=lo, key=f"low_{name}")
        high = b.number_input(f"{label} 끝", value=hi, key=f"high_{name}")
        interval = c.number_input(f"{label} 간격",min_value=.0001,value=step,key=f"interval_{name}")
        points = int(np.floor((high-low)/interval+1e-8))+1
        if not 1 <= points <= 500:
            raise ValueError("축별 탐색 범위는 1~500개 값으로 설정하세요.")
        space[name] = [round(low+i*interval,8) for i in range(points)]
    if kind=="switch":
        modes = st.multiselect("복귀 조건 후보", ["peak","gain","ma","time"], default=["peak"],
                               format_func={"peak":"이전 고점","gain":"목표 수익률","ma":"이동평균","time":"기간"}.get)
        if modes:
            space["exit_mode"] = modes
    return space


@st.fragment(run_every="1s")
def optimization_progress():
    worker, stop, progress, _ = st.session_state.job
    if worker.done():
        st.rerun()
    done,total = progress
    st.progress(done/max(1,total), text=f"학습 평가 {done}/{total} 조합 완료")
    if st.button("최적화 중단"):
        stop.set()


def optimization_result(dark):
    job = st.session_state.job
    if job is None:
        return
    worker, stop, progress, space = job
    if not worker.done():
        optimization_progress()
        return
    try:
        table, validation, sensitivity, walk = worker.result()
        if stop.is_set():
            st.info("중단 시점까지 완료한 학습 조합을 표시합니다.")
        if table.empty:
            st.warning("평가를 마친 조합이 없습니다.")
            return
        objective = st.session_state.objective
        st.subheader("학습 성과")
        st.dataframe(table.head(30),hide_index=True,width="stretch",
                     column_config={"final": st.column_config.NumberColumn(format="localized")})
        if len(space)>=2:
            x,y = list(space)[:2]
            matrix = table.pivot_table(index=y,columns=x,values=objective,aggfunc="max")
            heat = charts.figure(f"인접 파라미터 성과 · {METRICS[objective]}",dark)
            heat.add_heatmap(x=matrix.columns,y=matrix.index,z=matrix,colorscale="Viridis")
            heat.update_xaxes(title=x)
            heat.update_yaxes(title=y)
            plot(heat)
        pareto = charts.figure("수익률과 위험 · Pareto Frontier",dark,fmt=".0%")
        pareto.add_scatter(x=-table.mdd,y=table.twr,mode="markers",name="학습 조합")
        frontier = table.loc[table.pareto].sort_values("mdd",ascending=False)
        pareto.add_scatter(x=-frontier.mdd,y=frontier.twr,mode="lines+markers",name="Pareto")
        pareto.update_xaxes(title="최대 낙폭의 크기",tickformat=".0%")
        plot(pareto)
        if validation:
            st.subheader("별도 검증 기간")
            st.dataframe(report_table(validation),hide_index=True,width="stretch")
            if sensitivity:
                st.dataframe(pd.DataFrame({"거래비용 배율":list(sensitivity),"검증 목적함수":list(sensitivity.values())}),
                             hide_index=True,width="stretch")
        else:
            st.info("검증을 완료한 조합이 없습니다.")
        if not walk.empty:
            st.subheader("Walk-forward")
            st.dataframe(walk,hide_index=True,width="stretch",
                         column_config={key: st.column_config.NumberColumn(format="localized")
                                        for key in ("final", "paid", "profit")})
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        st.error(f"최적화 입력 또는 데이터 범위를 확인하세요. {exc}")


def optimize(dark):
    st.title("전략 최적화")
    st.caption("학습 기간에서 파라미터를 선택하고, 분리한 검증 기간은 성과 평가에 사용합니다.")
    with st.expander("전략 설정", expanded=True):
        kind, params = strategy_form()
    settings = settings_form(key="opt")
    if kind not in {"switch","ma","rsi","infinite"}:
        st.info("탐색 가능한 전략은 전환, 이동평균선, RSI, 사용자 정의 분할매수입니다.")
        optimization_result(dark)
        return
    space = grid_space(kind)
    a,b,c = st.columns(3)
    selected_objective = a.selectbox("최적화 기준",["final","cagr","xirr","mdd","sharpe","calmar","twr"],format_func=METRICS.get)
    method = b.selectbox("탐색 방법", ["grid","random"], format_func={"grid":"Grid Search","random":"Random Search"}.get)
    maximum = c.number_input("최대 조합 수",1,200,25)
    cut = a.date_input("검증 시작일",value=datetime(2020,1,1).date())
    limit = b.number_input("허용 MDD (%)",0.,100.,100.)/100
    seconds = c.number_input("탐색 시간 한도 (초)",5,180,45)
    walk = st.checkbox("1년 검증 구간으로 Walk-forward 추가 실행")
    st.caption(f"최대 {min(maximum, int(np.prod([len(axis) for axis in space.values()])))}개 학습 조합")
    if st.button("최적화 실행",type="primary",disabled=bool(st.session_state.job and not st.session_state.job[0].done())):
        with st.spinner("시세 확인 중"):
            inputs = prepare(params,settings)
        evaluate = research(kind,params,settings,inputs)
        job_executor = ThreadPoolExecutor(max_workers=1)
        stop = Event()
        progress = [0,maximum]
        def perform():
            table,val,sens = search(evaluate,settings,space,selected_objective,cut,maximum=maximum,
                                        method=method,drawdown_limit=limit,seconds=seconds,
                                        stopped=stop.is_set,progress=lambda done,total:progress.__setitem__(slice(None),[done,total]))
            last = min(inputs[1][s].index[-1] for s in inputs[0])
            analysis = walk_forward(evaluate,settings,space,selected_objective,settings.end or last,
                                    seconds=seconds, maximum=min(12,maximum), stopped=stop.is_set) if walk and not stop.is_set() else pd.DataFrame()
            return table,val,sens,analysis
        worker = job_executor.submit(perform)
        job_executor.shutdown(wait=False)
        st.session_state.objective = selected_objective
        st.session_state.job = (worker,stop,progress,space)
    optimization_result(dark)


def historical(dark):
    st.title("폭락장 분석")
    crisis = st.selectbox("위기 구간",list(CRISES),format_func=lambda name:f"{name} · {CRISES[name][0]} ~ {CRISES[name][1]}")
    a,b = st.columns(2)
    pre = a.number_input("위기 전 관찰 기간 (개월)",0,60,6)
    post = b.number_input("위기 이후 관찰 기간 (년)",1,10,5)
    with st.expander("전략 설정"):
        kind,params = strategy_form()
    cfg = settings_form(key="stress")
    if st.button("폭락장 분석 실행",type="primary"):
        with st.spinner("위기 구간 계산 중"):
            inputs = prepare(params,cfg)
            evaluate = research(kind,params,cfg,inputs)
            st.session_state.stress_result = (*stress(evaluate,cfg,crisis,pre,post),cfg.currency)
    stored = st.session_state.get("stress_result")
    if stored:
        result, stat, currency = stored
        headline(result,currency)
        plot(charts.asset(result,"BASE",dark))
        plot(charts.risk({"위기 구간":result},dark))
        st.dataframe(report_table(stat),hide_index=True,width="stretch")
        st.caption(f"실제 계산 범위 · {result.daily.index[0].date()} ~ {result.daily.index[-1].date()}")


def start_analysis(dark):
    st.title("투자 시작일 분석")
    a,b,c = st.columns(3)
    years = a.selectbox("보유 기간", [1,3,5,10,15,"직접 입력"],format_func=lambda x:f"{x}년" if isinstance(x,int) else x)
    if years == "직접 입력":
        years = a.number_input("보유 기간 (년)",1,50,2)
    step = b.number_input("시작일 간격 (거래일)",1,252,21)
    target = c.number_input("목표 TWR (%)",-99.,10000.,10.)/100
    st.caption("기간이 겹치는 관측치는 서로 독립적인 미래 확률로 해석할 수 없습니다.")
    with st.expander("전략 설정"):
        kind,params = strategy_form()
    cfg = settings_form(key="rolling")
    if st.button("시작일 분석 실행",type="primary"):
        with st.spinner("시장 데이터와 거래 달력 확인 중"):
            inputs = prepare(params,cfg)
        progress = st.progress(0.)
        calendar = inputs[1][inputs[0][0]].index
        for symbol in inputs[0][1:]:
            calendar = calendar.intersection(inputs[1][symbol].index)
        result = rolling(research(kind,params,cfg,inputs),cfg,calendar,years,step=step,target=target,
                         progress=lambda done,total:progress.progress(done/total,text=f"실행 {done}/{total}"))
        st.session_state.rolling_result = result
    result = st.session_state.get("rolling_result")
    if result is not None:
        if result.empty:
            st.warning("보유 기간을 충족하는 시작일이 없습니다.")
            return
        returns = result.TWR
        stats = {"평균 수익률":returns.mean(),"중앙값 수익률":returns.median(),"최고 수익률":returns.max(),
                 "최저 수익률":returns.min(),"상위 10% 경계":returns.quantile(.9),"하위 10% 경계":returns.quantile(.1),
                 "원금 손실 비율":result.순손익.lt(0).mean(),"목표 달성 비율":result["목표 달성"].mean()}
        st.dataframe(pd.DataFrame({"지표":list(stats),"값":[f"{v:.2%}" for v in stats.values()]}),
                     hide_index=True,width="stretch")
        for col in ("TWR","MDD"):
            fig = charts.figure(f"시작일별 {col} 분포",dark)
            fig.add_histogram(x=result[col],marker_color=charts.COLORS[0 if col=="TWR" else 2])
            fig.update_xaxes(tickformat=".0%")
            plot(fig)
        st.dataframe(result,hide_index=True,width="stretch",
                     column_config={"순손익": st.column_config.NumberColumn(format="localized")})


def records():
    st.title("매매 기록")
    if not st.session_state.last:
        st.info("백테스트를 실행하면 매매 및 신호 기록이 표시됩니다.")
        return
    result,item,_ = st.session_state.last
    a,b = st.tabs(["체결","신호"])
    with a:
        if result.trades.empty:
            st.info("체결 내역이 없습니다.")
        else:
            choices = st.multiselect("티커",sorted(result.trades.symbol.unique()),default=sorted(result.trades.symbol.unique()))
            filtered = result.trades.loc[result.trades.symbol.isin(choices)].copy()
            filtered["side"] = filtered.side.map({"buy":"매수","sell":"매도"})
            amounts = ("price", "gross", "fee", "gain", "gain_krw", "fx", "slippage")
            st.dataframe(filtered.rename(columns=COLS),hide_index=True,width="stretch",height=420,
                         column_config={COLS[col]: st.column_config.NumberColumn(format="localized") for col in amounts})
    with b:
        st.dataframe(result.signals.rename(columns=COLS),hide_index=True,width="stretch",height=420)
    export(result,item)


def saved():
    st.title("저장한 전략")
    st.caption("현재 브라우저 세션의 SQLite 저장소를 사용합니다. 새 세션으로 가져가려면 JSON을 내려받으세요.")
    storage = st.session_state.storage
    upload = st.file_uploader("설정 JSON 가져오기",type="json")
    import_name = st.text_input("가져올 전략의 이름","가져온 전략")
    if upload and st.button("가져오기"):
        if upload.size > 1_000_000:
            raise ValueError("설정 JSON은 최대 1 MB입니다.")
        item = json.loads(upload.getvalue())
        persisted_settings(item)
        storage.save(import_name,item)
        st.success("설정을 가져왔습니다.")
    names = storage.names()
    if not names:
        return
    name = st.selectbox("저장한 전략",names)
    item = storage.load(name)
    st.write(f"엔진 {item.get('engine','—')} · 데이터 기준일 {item.get('as_of','—')}")
    if "metrics" in item:
        st.dataframe(report_table(item["metrics"]),hide_index=True,width="stretch")
        for key,label,filename in [("daily_csv","저장 일별 원장 CSV","ledger.csv"),
                                   ("trades_csv","저장 체결 CSV","trades.csv")]:
            if key in item:
                st.download_button(label,item[key].encode("utf-8-sig"),filename,"text/csv")
    json_export(item)
    with st.expander("설정 편집 및 복제"):
        clean = {k:v for k,v in item.items() if k not in {"daily_csv","trades_csv","metrics"}}
        edited = st.text_area("전략 JSON 편집",value=json.dumps(clean,ensure_ascii=False,indent=2,default=str),
                              height=250,key=f"edit_{name}")
        new_name = st.text_input("저장할 이름",name,key=f"new_{name}")
        if st.button("저장"):
            updated = json.loads(edited)
            persisted_settings(updated)
            storage.save(new_name,updated)
            st.success("설정을 저장했습니다.")
    a,b = st.columns(2)
    if a.button("저장한 설정 실행",type="primary"):
        cfg = persisted_settings(item)
        st.session_state.last = execute(item["strategy"],item["params"],cfg,item.get("assumptions"))
        st.session_state.pending_nav = PAGES[1]
        st.rerun()
    if b.button("선택한 전략 삭제"):
        storage.delete(name)
        st.rerun()


def preference(label, name, maximum=None):
    widget = f"preference_{name}"
    if widget not in st.session_state:
        st.session_state[widget] = st.session_state[name]
    def update():
        st.session_state[name] = st.session_state[widget]
    if maximum is None:
        st.checkbox(label,key=widget,on_change=update)
    else:
        st.number_input(label,0.,maximum,key=widget,format="%.4f",on_change=update)


def preferences():
    st.title("데이터 및 환경 설정")
    preference("라이트모드", "light")
    st.divider()
    st.subheader("가격 데이터")
    st.caption("Yahoo Finance 일봉과 Parquet 캐시를 사용합니다. 요청 제한 시 마지막 캐시를 표시합니다.")
    chosen = st.multiselect("기본 티커",SYMBOLS, default=["QQQ","QLD","TQQQ"])
    extra = st.text_input("추가 티커",placeholder="예: AAPL")
    if st.button("선택 데이터 갱신",type="primary"):
        with st.spinner("최근 누락 일봉 확인 중"):
            rows = []
            for symbol in dict.fromkeys(chosen+([extra.strip().upper()] if extra.strip() else [])):
                try:
                    _, info = get_series(ticker(symbol),refresh=True)
                except ValueError as exc:
                    info = {"상태":str(exc)}
                rows.append({"티커":symbol,**info})
            st.session_state.sources = rows
    if st.session_state.get("sources"):
        st.dataframe(pd.DataFrame(st.session_state.sources),hide_index=True,width="stretch")
    st.subheader("CSV 대체 데이터")
    st.caption("Date, Open, High, Low, Close가 필요합니다. Adj Close, Volume, Dividends, Stock Splits는 선택 항목입니다. 가격·배당은 분할조정 기준으로 입력합니다.")
    upload_symbol = st.text_input("대체할 티커","QQQ").strip().upper()
    upload = st.file_uploader("파일 업로드",type="csv")
    a,b = st.columns(2)
    if a.button("CSV 적용",disabled=upload is None):
        frame = from_csv(upload)
        if len(frame)<2 or len(frame)>30_000:
            raise ValueError("CSV는 2~30,000 거래일이어야 합니다.")
        st.session_state.uploads[ticker(upload_symbol)] = frame
        st.success(f"{upload_symbol}에 CSV를 적용했습니다.")
    if b.button("입력 티커의 CSV 제거"):
        st.session_state.uploads.pop(upload_symbol,None)
    if st.session_state.uploads:
        st.write("현재 세션 CSV: "+", ".join(st.session_state.uploads))
    st.divider()
    st.subheader("상장 이전 가상 레버리지")
    preference("QLD·TQQQ에 가상 이력 추가", "synthetic")
    st.caption("QQQ 수정주가의 일별 수익률과 13주 미국 국채 수익률을 사용합니다. 결과는 추정치입니다.")
    a,b,c,d = st.columns(4)
    for column,label,key,maximum in [(a,"QLD 연 보수","expense2",.25),(b,"TQQQ 연 보수","expense3",.25),
                                      (c,"기준금리 가산","spread",.25),(d,"연 추적오차","tracking",1.)]:
        with column:
            preference(label,key,maximum)
    preference("현금에 단기 국채 수익률 적용", "market_interest")


state()
if "pending_nav" in st.session_state:
    st.session_state.nav = st.session_state.pop("pending_nav")
dark = not st.session_state.light
style(dark)
with st.sidebar:
    st.markdown('<div class="brand"><span>▥</span>NASDAQ Backtest Lab</div>',unsafe_allow_html=True)
    page = st.radio("메뉴", PAGES,key="nav",label_visibility="collapsed",
                    format_func=lambda name:f"{ICONS[PAGES.index(name)]}　{name}")
    st.divider()
    st.caption(f"투자 연구용 · 엔진 v{VERSION}")
handlers = dict(zip(PAGES,[lambda:home(dark),lambda:single(dark),lambda:compare(dark),builder,
                           lambda:optimize(dark),lambda:historical(dark),lambda:start_analysis(dark),
                           records,saved,preferences]))
try:
    handlers[page]()
except (ValueError, KeyError, IndexError, TypeError, OSError, AttributeError) as exc:
    st.error(f"입력 또는 데이터 범위를 확인하세요. {exc}")
