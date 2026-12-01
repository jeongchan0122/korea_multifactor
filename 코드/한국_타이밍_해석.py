"""
팩터 타이밍 OOS 결과의 해석용 추가 계산 (전체 시장). OOS 결과를 본 뒤 해석을 위해 계산한 것이고, 결론·설정을 바꾸는 데 쓰지 않음.
문서: `문서/4_팩터타이밍.md` 18.2·18.3·19.1·19.2·20.3절.

  표6  테마별 샤프 (비용 전): IS / OOS / 코로나 전·후
  표7  지속성: 최근 12개월 누적 수익 → 다음 달 수익의 상관 (OOS)
  표8  수익 원천: PC 배분 × 테마 수익의 129개월 합 (비용 전, %p)
  표9  시장 비교: 시장(분석 대상 전체 시총가중) 초과수익 샤프·MDD, 전략의 시장 대비 알파·베타
  표10 2025-12까지 자른 결과 (비용 차감 후 샤프, Static 대비 알파 t)
  표11 2026년 월별 수익 (테마 비용 전, 시장)

테마 포트폴리오는 `한국_타이밍.py`와 같은 함수(노출목표_비중·수익_회전)로 다시 계산한다.
신호 확인을 위해 점수 2014-12부터(수익 2015-01부터) 만든다.

실행: python 코드/한국_타이밍_해석.py   →  결과/한국_타이밍/표6 ~ 표11
"""
import numpy as np
import pandas as pd

import 한국_포트폴리오 as P
from 한국_공통 import OOS시작, 결과, 시가총액, 시장모형, 연월_이동, 표_불러오기, 표본끝, 한국데이터

출력 = 결과 / "한국_타이밍"
저장 = 한국데이터 / "멀티팩터"
테마들 = ["가치", "수익성", "이익의질", "저변동성", "애널리스트"]
점수끝 = 연월_이동([표본끝], -1)[0]
코로나 = "2020-01"
절단 = "2025-12"
소수 = {"encoding": "utf-8-sig", "float_format": "%.4f"}


def 샤프(r):
    r = pd.Series(r).dropna()
    return r.mean() / r.std() * np.sqrt(12)


def MDD(r):
    부 = (1 + pd.Series(r).dropna() / 100).cumprod()
    return ((부 / 부.cummax()) - 1).min() * 100


def main():
    기 = P.기본자료(테마들, 점수끝)
    d = 기[기["연월"] >= "2014-12"].reset_index(drop=True)
    테마수익 = pd.DataFrame({k: P.수익_회전(P.노출목표_비중(d, k)[0], d)["수익_%"] for k in 테마들}).sort_index()
    테마OOS = 테마수익.loc[OOS시작:표본끝]

    IS월별 = pd.read_parquet(저장 / "월별수익_IS.parquet")
    IS월별 = IS월별[IS월별["시장"] == "전체"]
    테마IS = pd.DataFrame({k: IS월별[IS월별["포트폴리오"] == f"통제_{k}"].set_index("수익률월")["비용전_%"]
                         for k in 테마들}).sort_index()
    OOS월별 = pd.read_parquet(저장 / "월별수익_OOS.parquet")
    OOS월별 = OOS월별[OOS월별["시장"] == "전체"]
    전략수익 = lambda s: OOS월별[OOS월별["전략"] == s].set_index("수익률월")["비용후_%"].sort_index()
    배분 = pd.read_parquet(저장 / "배분_OOS.parquet")
    배분 = 배분[배분["시장"] == "전체"]

    # 표6 테마별 샤프
    표6 = pd.DataFrame({
        "IS": [샤프(테마IS[k]) for k in 테마들],
        "OOS": [샤프(테마OOS[k]) for k in 테마들],
        "코로나 전": [샤프(테마OOS[k].loc[:연월_이동([코로나], -1)[0]]) for k in 테마들],
        "코로나 후": [샤프(테마OOS[k].loc[코로나:]) for k in 테마들],
    }, index=pd.Index(테마들, name="테마"))
    표6.to_csv(출력 / "표6_테마샤프_비용전.csv", **소수)

    # 표7 지속성 (신호 시점 t-1까지의 12개월 합 → t월 수익)
    표7 = pd.Series({k: 테마수익[k].rolling(12).sum().shift(1).loc[OOS시작:].corr(테마OOS[k]) for k in 테마들},
                   name="상관").rename_axis("테마")
    표7.to_csv(출력 / "표7_지속성상관.csv", **소수)

    # 표8 수익 원천 (PC, 비용 전)
    원천 = {}
    for 전략 in ["Static", "FM", "FM위험", "위험만"]:
        a = 배분[배분["전략"] == 전략].set_index("구성월")[테마들]
        a.index = 연월_이동(a.index, 1)
        원천[전략] = (a.reindex(테마OOS.index) * 테마OOS).sum()
    표8 = pd.DataFrame(원천)
    표8.loc["합계"] = 표8.sum()
    표8.index.name = "테마"
    표8.to_csv(출력 / "표8_수익원천_PC.csv", **소수)

    # 표9 시장 비교
    시장 = (기[시가총액] * 기["다음달수익률"]).groupby(기["연월"]).sum() / 기[시가총액].groupby(기["연월"]).sum()
    시장.index = 연월_이동(시장.index, 1)
    시장 = 시장.loc[OOS시작:표본끝]
    무위험 = 표_불러오기("시장시계열", ["연월", "무위험수익률_월_%"]).set_index("연월")["무위험수익률_월_%"]
    시장초과 = 시장 - 무위험.reindex(시장.index)
    줄 = [{"전략": "시장(초과수익)", "샤프": 샤프(시장초과), "MDD_%": MDD(시장)}]
    for 결 in ["SC", "PC"]:
        for s in ["Static", "FM", "FM위험"]:
            r = 전략수익(f"{결}_{s}")
            m = 시장모형(r, 시장초과)
            줄.append({"전략": f"{결}_{s}", "샤프": 샤프(r), "MDD_%": MDD(r), "알파_월%": m["알파_월%"],
                      "알파_t": m["알파_t"], "시장베타": m["시장베타"]})
    pd.DataFrame(줄).to_csv(출력 / "표9_시장비교.csv", index=False, **소수)

    # 표10 2025-12까지
    줄 = []
    for 결 in ["SC", "PC"]:
        기준 = 전략수익(f"{결}_Static").loc[:절단]
        for s in ["Static", "FM", "FM위험"]:
            r = 전략수익(f"{결}_{s}").loc[:절단]
            t = np.nan if s == "Static" else 시장모형(r, 기준)["알파_t"]
            줄.append({"전략": f"{결}_{s}", "끝": 절단, "샤프": 샤프(r), "Static대비_알파_t": t})
    pd.DataFrame(줄).to_csv(출력 / "표10_2025절단.csv", index=False, **소수)

    # 표11 2026년 월별
    표11 = 테마OOS.loc["2026-01":].copy()
    표11["시장"] = 시장.loc["2026-01":]
    표11.index.name = "수익률월"
    표11.to_csv(출력 / "표11_2026월별.csv", **소수)

    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        for 이름, 표 in [("표6", 표6), ("표7", 표7), ("표8", 표8), ("표11", 표11)]:
            print(f"\n[{이름}]"); print(표.to_string())
        for f in ["표9_시장비교", "표10_2025절단"]:
            print(f"\n[{f}]"); print(pd.read_csv(출력 / f"{f}.csv", encoding="utf-8-sig").to_string())


if __name__ == "__main__":
    main()
