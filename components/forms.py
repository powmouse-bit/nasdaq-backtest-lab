import json
import math
import re
from datetime import date
from decimal import Decimal

import pandas as pd
import streamlit as st

from core.engine import Settings
from core.tax import Tax
from strategies.catalog import DEFAULTS, LABELS, PRESETS
from strategies.custom import MEASURES

MEASURE_LABELS = dict(zip(MEASURES, ("고점 대비 하락률", "RSI", "이동평균 이격도",
                                     "기간 수익률", "현금 비중", "보유 수익률")))
ACTIONS = {"buy_cash":"금액 매수", "buy_shares":"수량 매수", "sell":"비율 매도",
           "switch":"종목 전환", "cash":"전액 현금화", "targets":"목표 비중", "stop":"매매 중단"}


def amount_input(parent, label, default, *, key, minimum=0., maximum=None):
    def parse(raw):
        raw = raw.strip()
        if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?|\.[0-9]+", raw):
            raise ValueError(f"{label}에 숫자와 천 단위 쉼표를 입력하세요.")
        amount = Decimal(raw.replace(",", ""))
        number = float(amount)
        if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
            bounds = f"{minimum:,.0f} 이상" if maximum is None else f"{minimum:,.0f}~{maximum:,.0f}"
            raise ValueError(f"{label}은(는) {bounds}이어야 합니다.")
        return amount

    def normalize():
        try:
            amount = parse(st.session_state[key])
        except ValueError:
            return
        st.session_state[key] = f"{amount:,f}"

    default_text = f"{Decimal(str(default)).normalize():,f}"
    raw = parent.text_input(label, value=default_text, key=key, on_change=normalize)
    return float(parse(raw))


def levels(default, repeating=False):
    initial = pd.DataFrame(default, columns=["하락률 (%)", "비중 (%)"])*100
    if repeating:
        initial["반복 매수"] = False
    frame = st.data_editor(initial,
                           num_rows="dynamic", width="stretch",
                           column_config={label: st.column_config.NumberColumn(min_value=0., max_value=100.)
                                          for label in ("하락률 (%)", "비중 (%)")})
    if frame.iloc[:,:2].isna().any().any() or frame.empty:
        raise ValueError("하락 단계의 비어 있는 값을 채우세요.")
    if frame.iloc[:,0].duplicated().any() or (frame.iloc[:,0] <= 0).any():
        raise ValueError("하락 단계는 서로 다른 양수여야 합니다.")
    percentages = (frame.iloc[:,:2]/100).to_numpy().tolist()
    return [pair+[bool(repeat)] for pair,repeat in zip(percentages,frame["반복 매수"].fillna(False))] if repeating else percentages


def weights(default):
    frame = st.data_editor(pd.DataFrame(list(default.items()), columns=["티커", "비중"]),
                           num_rows="dynamic", width="stretch",
                           column_config={"비중":st.column_config.NumberColumn(min_value=0.,max_value=1.)})
    if frame.isna().any().any():
        raise ValueError("포트폴리오의 티커와 비중을 입력하세요.")
    normalized = frame.티커.str.strip().str.upper()
    if normalized.duplicated().any() or frame.비중.sum() > 1.00000001:
        raise ValueError("비중 합계는 100% 이하여야 하며 티커는 중복할 수 없습니다.")
    return dict(zip(normalized, frame.비중))


def strategy_form():
    presets = ["직접 설정", *PRESETS]
    preset = st.selectbox("프리셋", presets, index=2)
    direct = st.selectbox("전략 유형", list(LABELS), format_func=LABELS.get) if preset == presets[0] else None
    kind, seed = (direct, DEFAULTS[direct]) if direct else PRESETS[preset]
    st.write(f"**{LABELS[kind]}**")
    params = dict(seed)
    if kind in {"custom", "tripod"}:
        params = st.session_state.get(f"rules_{kind}", params)
        st.caption("조건 빌더에서 규칙을 추가할 수 있습니다.")
    elif kind == "rebalance":
        params["weights"] = weights(params["weights"])
        frequencies = {"W":"주간","M":"월간","Q":"분기","2Q":"반기","Y":"연간","":"조건만"}
        params["frequency"] = st.selectbox("주기", list(frequencies), index=1, format_func=frequencies.get)
        params["deviation"] = st.number_input("비중 이탈 기준 (%)", 0.,100.,0.)/100
        params["drawdown"] = st.number_input("추가 리밸런싱 하락률 (%)", 0.,100.,0.)/100
        params["reference"] = st.text_input("지표 티커", "QQQ").strip().upper()
        params["deposits"] = st.checkbox("추가 납입 시 리밸런싱", True)
    else:
        params["symbol"] = st.text_input("거래 티커", params["symbol"]).strip().upper()
    if "reference" in seed:
        params["reference"] = st.text_input("신호 판단 티커", seed["reference"]).strip().upper()
    if kind == "shares":
        params["quantity"] = st.number_input("회차당 주 수", .0001, 1e6, float(seed["quantity"]))
        params["cadence"] = st.selectbox("매수 주기", ["daily","weekly","monthly"],
                                         format_func={"daily":"매일","weekly":"매주","monthly":"매월"}.get)
    if kind in {"switch", "drawdown"}:
        params["levels"] = levels(seed["levels"],repeating=kind=="drawdown")
    if kind == "drawdown":
        params["window"] = st.number_input("고점 기간 · 0 전체, 252 약 52주", 0, 5000, 0)
        params["recovery"] = st.number_input("초기화 회복 구간 (%)", 0.,99.,0.)/100
        params["remaining"] = st.checkbox("남은 현금 기준 비중")
        params["cascade"] = st.checkbox("여러 구간을 통과하면 모두 매수", True)
    if kind == "switch":
        params["target"] = st.text_input("전환 대상", seed["target"]).strip().upper()
        params["maximum"] = st.number_input("전환 대상 최대 비중 (%)", 0.,100.,100.)/100
        params["cash"] = st.number_input("최소 현금 목표 비중 (%)", 0.,100.,0.)/100
        exits = {"peak":"이전 고점", "gain":"목표 수익률", "ma":"이동평균선 상향 돌파", "time":"기간 경과"}
        params["exit_mode"] = st.selectbox("복귀 조건", list(exits), format_func=exits.get)
        if params["exit_mode"] == "gain":
            params["threshold"] = st.number_input("목표 수익률 (%)", 0., 1000., 15.)/100
        if params["exit_mode"] == "ma":
            params["window"] = st.number_input("이동평균 기간", 2, 500, 200)
        if params["exit_mode"] == "time":
            params["days"] = st.number_input("복귀까지 달력일", 1, 1000, 60)
    if kind == "ma":
        params["window"] = st.number_input("장기 이동평균 기간", 2, 500, int(seed.get("window",200)))
        params["kind"] = st.selectbox("이동평균 유형", ["SMA","EMA"])
        types = {"price":"종가 이격도 및 돌파","cross":"골든·데드크로스","slope":"이동평균 기울기"}
        params["condition"] = st.selectbox("신호", list(types), format_func=types.get)
        if params["condition"] == "cross":
            params["fast"] = st.number_input("단기 이동평균 기간", 1, 499, 20)
        params["gap"] = st.number_input("최소 이격도·기울기 (%)", 0.,100.,0.)/100
        params["consecutive"] = st.number_input("조건 연속 거래일", 1,100,1)
        params["fallback"] = st.text_input("하락 국면 대체 티커 · 비워 두면 현금", "").strip().upper() or None
    if kind == "rsi":
        params["window"] = st.number_input("RSI 기간", 2, 500, 14)
        params["low"] = st.number_input("매수 RSI", 0., 100.,30.)
        params["high"] = st.number_input("매도 RSI", 0., 100.,70.)
        params["fraction"] = st.number_input("회차 비중 (%)",0.,100.,25.)/100
        params["ma_filter"] = st.number_input("이동평균 상단 필터 · 0 끄기",0,500,0)
        params["drawdown_filter"] = st.number_input("최소 하락률 (%)",0.,100.,0.)/100
    if kind == "infinite":
        st.caption("공식 버전의 규칙이 검증되지 않은 사용자 정의 분할매수입니다.")
        params["slices"] = st.number_input("분할 횟수",1,200,40)
        params["max_buys"] = st.number_input("최대 주문 시도",1,1000,40)
        params["amount"] = amount_input(st, "회차당 USD · 0은 분할 횟수로 계산", 0, key="infinite_amount", maximum=1e8)
        params["gain"] = st.number_input("목표 수익률 (%)",0.,1000.,10.)/100
        params["part"] = st.number_input("목표 달성 매도 비율 (%)", 1.,100.,100.)/100
        params["buy_below"] = st.number_input("평단 대비 매수 한도 (%)",-99.,100.,0.)/100
        params["restart"] = st.checkbox("청산 후 새 사이클",True)
        params["reinvest"] = st.checkbox("사이클에 수익금 재투자",True)
        params["limit"] = st.checkbox("다음 체결 시점 가격이 지정가 이하일 때만 매수")
        params["exhaustion"] = "sell" if st.checkbox("횟수 소진 시 청산") else "hold"
    return kind, params


def settings_form(default_regular=0., key="common"):
    with st.expander("기간 · 투자금 · 거래 비용", expanded=True):
        a,b = st.columns(2)
        start = a.date_input("시작일", date(2010,3,1), min_value=date(1900,1,1), key=key+"start")
        latest = b.checkbox("최근 확보 거래일까지", True, key=key+"latest")
        end = None if latest else b.date_input("종료일", date.today(), min_value=date(1900,1,1), key=key+"end")
        currency = a.selectbox("기준 통화", ["KRW","USD"], key=key+"currency")
        initial = amount_input(b, "초기 투자금", 100_000_000 if currency=="KRW" else 100_000,
                               key=key+"initial"+currency)
        regular = amount_input(a, "정기 납입액", default_regular if currency=="KRW" else default_regular/1300,
                               key=key+"regular"+currency+str(default_regular))
        freq = b.selectbox("납입 주기", ["monthly","weekly","daily"],
                           format_func={"monthly":"매월","weekly":"매주","daily":"매일"}.get,key=key+"freq")
        day = a.number_input("월 날짜 / 요일 (월=1)", 1, 5 if freq=="weekly" else 31, 1,key=key+"day"+freq)
        holiday = b.selectbox("휴장일 처리", ["next","previous"], format_func={"next":"다음 거래일","previous":"이전 거래일"}.get,key=key+"holiday")
        increase = a.number_input("연간 납입 증가율 (%)", -99., 1000., 0.,key=key+"increase")/100
        fx_mode = b.selectbox("환율", ["market","fixed","none"], format_func={"market":"시장 환율","fixed":"고정 환율","none":"미반영"}.get,key=key+"fx")
    with st.expander("세금 · 체결 가정"):
        a,b = st.columns(2)
        fixed_fx = amount_input(a, "고정 환율", 1_300, key=key+"fixed", minimum=1., maximum=10_000.)
        fx_fee = b.number_input("환전 수수료 (%)",0.,20.,0.,key=key+"fx_fee")/100
        buy_fee = a.number_input("매수 수수료 (%)",0.,20.,.05,key=key+"buy")/100
        sell_fee = b.number_input("매도 수수료 (%)",0.,20.,.05,key=key+"sell")/100
        slippage = a.number_input("슬리피지 (%)",0.,20.,.05,key=key+"slip")/100
        cash_rate = b.number_input("현금 연이율 (%)",-20.,100.,0.,key=key+"rate")/100
        withholding = a.number_input("배당 원천징수율 (%)",0.,99.,15.,key=key+"wh")/100
        reinvest = b.checkbox("배당 재투자",True,key=key+"reinvest")
        enabled = a.checkbox("양도소득세 추정",fx_mode!="none",key=key+"tax"+fx_mode)
        deduction = amount_input(b, "연도별 적용 공제액 (KRW)", 2_500_000, key=key+"deduct", maximum=1e10)
        rate = a.number_input("양도소득세율 (%)",0.,99.,22.,key=key+"taxrate")/100
        other = b.text_input("다른 계좌 연도별 실현손익 (JSON, 원)", "{}", key=key+"other")
        execution = a.selectbox("체결",["open","close"],format_func={"open":"다음 시가","close":"다음 종가"}.get,key=key+"execution")
        fractional = b.checkbox("소수점 주문",True,key=key+"fraction")
        liquidate = a.checkbox("종료일 종가 청산",False,key=key+"liquidate")
        tax_payment = a.selectbox("세금 납부", ["estimate","following_may"],
                                  format_func={"estimate":"평가에 추정액만 반영", "following_may":"다음 해 5월 첫 거래일부터 현금 납부"}.get,
                                  key=key+"taxpay")
        fund_shares = b.checkbox("정량 매수에서 부족한 금액 자동 납입", False, key=key+"fundshares")
        flows = b.text_input("추가 입출금 (JSON, 날짜별 금액)", "{}",key=key+"flows")
    return Settings(start.isoformat(), end.isoformat() if end else None, initial, regular, freq, day, holiday,
                    increase, currency, fx_mode, fixed_fx, fx_fee, buy_fee, sell_fee, slippage, fractional,
                    reinvest, withholding, cash_rate, execution, liquidate,
                    Tax(enabled, deduction, rate, {int(k):float(v) for k,v in json.loads(other).items()}),
                    json.loads(flows), tax_payment, fund_shares)


def rule_builder(kind):
    count = st.number_input("규칙 수", 1, 8, 1, key=kind+"count")
    conflict = st.selectbox("동시 조건 처리", ["first","per_symbol"],
                            format_func={"first":"최우선 규칙만","per_symbol":"종목별 최우선"}.get,key=kind+"conflict")
    rules = []
    for i in range(count):
        prefix = f"{kind}{i}"
        with st.expander(f"규칙 {i+1}", expanded=i==0):
            a,b,c = st.columns(3)
            priority = a.number_input("우선순위 · 작은 숫자부터",1,100,i+1,key=prefix+"priority")
            logic = b.selectbox("조건 조합",["AND","OR"],key=prefix+"logic")
            n = c.number_input("조건 개수",1,5,1,key=prefix+"conditions")
            conditions = []
            for j in range(n):
                key = prefix+f"condition{j}"
                a,b,c,d,e = st.columns(5)
                measure = a.selectbox("지표", MEASURES,format_func=MEASURE_LABELS.get,key=key+"measure")
                symbol = b.text_input("티커", "QQQ",key=key+"symbol").strip().upper()
                window = c.number_input("기간",1,2000,20,key=key+"window")
                op = d.selectbox("비교",["<=",">=","<",">"],key=key+"op")
                value = e.number_input("기준값",value=-.2 if measure=="drawdown" else 0.,key=key+"value"+measure)
                conditions.append(dict(measure=measure,symbol=symbol,window=window,op=op,value=value))
            a,b,c = st.columns(3)
            action = a.selectbox("행동",list(ACTIONS),format_func=ACTIONS.get,key=prefix+"action")
            symbol = b.text_input("거래 티커","QLD",key=prefix+"trade").strip().upper()
            if action == "buy_cash":
                value = amount_input(c, "금액 (USD)", 1, key=prefix+"cash_amount")
            else:
                value = c.number_input("금액 USD / 주 수 / 소수 비중",min_value=0.,value=1.,key=prefix+"amount")
            target = dict(kind=action,symbol=symbol,value=value)
            if action=="targets":
                with st.container(key=prefix+"weights"):
                    target["weights"] = weights({symbol:1.})
            if action in {"switch","sell"} and value>1:
                raise ValueError("매도 및 전환 비율은 0~1로 입력하세요.")
            rules.append(dict(conditions=conditions,logic=logic,priority=priority,action=target))
    return {"rules":rules, "conflict":conflict}
