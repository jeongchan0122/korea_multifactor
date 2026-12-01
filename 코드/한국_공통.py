"""
한국 멀티팩터 분석에서 같이 쓰는 기본 도구.

근거: 이전 연구(한국 가치 팩터 B/M)의 `팩터공통.py`와 같은 규칙
  분석대상          ← universe_mask + 동전주 제외 (문서/1_데이터.md 1.1절)
  연간재무_붙이기   ← attach_annual, 같은 규칙: 사용가능연월 ≤ 그달, 회계연도말이 24개월 넘으면 버림
  윈저라이즈·z점수  ← winsorize·zscore
  연월_이동         ← shift_ym
  뉴이웨스트_t      ← newey_west_t
  성적표·시장모형   ← performance·capm + 지표 추가 (문서/3_멀티팩터.md 13.2절)
  시장안_z          ← 매달 코스피·코스닥 안에서 따로 (문서/1_데이터.md 4.1절)
  시장안_순위z      ← ROE·어닝서프라이즈용 (문서/1_데이터.md 4.3절)
결정 기록은 `문서/1_데이터.md`.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

루트 = Path(__file__).resolve().parents[1]
한국데이터 = 루트 / "가공데이터" / "한국"
결과 = 루트 / "결과"

# 기간 (결과 보기 전 확정, 문서/1_데이터.md 1.3절)
표본시작 = "2000-07"   # 첫 보유월
표본끝 = "2026-09"     # 마지막 보유월
IS끝 = "2015-12"
OOS시작 = "2016-01"
신호시작 = "2000-06"   # 첫 보유월(2000-07)의 점수를 만드는 달

시가총액 = "시가총액_백만원"
시장 = "시장구분"
금융업 = "금융"
최소종목수 = 30  # 그달 그 시장에서 값이 있는 종목이 이보다 적으면 z점수를 만들지 않음


def 표_불러오기(이름, 컬럼=None):
    return pd.read_parquet(한국데이터 / f"{이름}.parquet", columns=컬럼)


def 연월_정수(연월):
    """'2015-06' → 연*12 + (월-1). 이전 연구의 ym_to_int와 같음."""
    s = pd.Series(연월).astype(str)
    return (s.str[:4].astype(int) * 12 + s.str[5:7].astype(int) - 1).values


def 연월_이동(연월, 개월):
    """'2015-06' + 개월 → 연월 문자열. 이전 연구의 shift_ym과 같음."""
    i = pd.Series(연월_정수(연월) + 개월)
    return ((i // 12).astype(str) + "-" + (i % 12 + 1).astype(str).str.zfill(2)).values


def 뉴이웨스트_t(x, 시차=None):
    """평균이 0인지 검정하는 Newey-West t. 시차 기본 = floor(4·(T/100)^(2/9)). 이전 연구의 newey_west_t와 같음."""
    x = pd.Series(x).dropna().values
    T = len(x)
    if T < 2:
        return np.nan
    if 시차 is None:
        시차 = int(np.floor(4 * (T / 100) ** (2 / 9)))
    e = x - x.mean()
    분산 = e @ e / T
    for L in range(1, 시차 + 1):
        분산 += 2 * (1 - L / (시차 + 1)) * (e[L:] @ e[:-L]) / T
    return x.mean() / np.sqrt(분산 / T)


def 성적표(r: pd.Series) -> pd.Series:
    """
    월수익률(%) 성적표 (문서/3_멀티팩터.md 13.2절). 이전 연구의 performance + CAGR·칼마·회복 기간·최악의 달.
    롱숏이라 샤프에서 무위험수익률을 빼지 않음 (이전 연구와 같음).
    MDD 회복 기간 = MDD 저점에서 직전 고점을 다시 넘을 때까지 개월 수 (회복 못 하면 NaN).
    """
    r = pd.Series(r).dropna()
    부 = (1 + r / 100).cumprod()
    낙폭 = 부 / 부.cummax() - 1
    mdd = 낙폭.min()
    저점 = 낙폭.idxmin()
    고점값 = 부.loc[:저점].max()
    이후 = 부.loc[저점:]
    회복 = 이후[이후 >= 고점값]
    회복기간 = (list(부.index).index(회복.index[0]) - list(부.index).index(저점)) if len(회복) else np.nan
    cagr = 부.iloc[-1] ** (12 / len(r)) - 1
    return pd.Series({
        "시작": r.index.min(), "끝": r.index.max(), "개월수": len(r),
        "연수익률_%": r.mean() * 12, "CAGR_%": cagr * 100, "연변동성_%": r.std() * np.sqrt(12),
        "샤프": r.mean() / r.std() * np.sqrt(12), "NW_t": 뉴이웨스트_t(r),
        "MDD_%": mdd * 100, "칼마": cagr / abs(mdd) if mdd < 0 else np.nan,
        "MDD회복_개월": 회복기간, "최악의달_%": r.min(),
    })


def 시장모형(y: pd.Series, 시장초과: pd.Series) -> pd.Series:
    """y = 알파 + 베타 × 시장초과수익률 (월, %), OLS + Newey-West. 이전 연구의 capm과 같음."""
    d = pd.concat([pd.Series(y, name="y"), pd.Series(시장초과, name="x")], axis=1).dropna()
    X = np.column_stack([np.ones(len(d)), d["x"]])
    b, *_ = np.linalg.lstsq(X, d["y"].values, rcond=None)
    e = d["y"].values - X @ b
    T, 시차 = len(d), int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    S = (X * e[:, None]).T @ (X * e[:, None]) / T
    for L in range(1, 시차 + 1):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]) / T
        S += (1 - L / (시차 + 1)) * (G + G.T)
    역 = np.linalg.inv(X.T @ X / T)
    se = np.sqrt(np.diag(역 @ S @ 역) / T)
    return pd.Series({"알파_월%": b[0], "알파_t": b[0] / se[0], "시장베타": b[1], "시장베타_t": b[1] / se[1]})


def 분석대상(패널: pd.DataFrame) -> pd.Series:
    """
    그달 말에 점수를 매기고 포트폴리오에 넣을 수 있는 종목(참/거짓).
    이전 연구의 universe_mask: 코스피·코스닥, 거래정지 아님, 관리종목 아님, 스팩 아님, 시가총액 > 0
    + 월말 실제 종가(수정 안 된 값) 1,000원 미만 동전주 제외 (종가가 빈칸이면 판단할 수 없어 남겨둠)
    """
    m = (패널[시장].isin(["KS", "KQ"])
         & (패널["거래정지구분"] != "거래정지")
         & (패널["관리감리구분"] != "관리")
         & ~패널["종목명"].fillna("").str.contains("스팩")
         & (패널[시가총액] > 0))
    동전주 = 패널["종가_수정안됨_원"] < 1000
    return m & ~동전주


def 연간재무_붙이기(왼쪽: pd.DataFrame, 연간: pd.DataFrame, 컬럼들, 최대나이=24) -> pd.DataFrame:
    """
    왼쪽(연월, 종목코드)의 각 줄에 그 연월에 쓸 수 있는 가장 최근 연간재무를 붙인다. 이전 연구의 attach_annual과 같은 규칙.
    '쓸 수 있다' = 사용가능연월(결산 + 6개월) ≤ 연월. 회계연도말이 최대나이(개월)보다 오래되면 버린다.
    """
    l = 왼쪽[["연월", "종목코드"]].copy()
    l["_t"] = 연월_정수(l["연월"])
    r = 연간[["종목코드", "회계연도", "회계연도말", "사용가능연월", *컬럼들]].copy()
    r["_t"] = 연월_정수(r["사용가능연월"])
    r = r.sort_values("_t")
    out = pd.merge_asof(l.reset_index().sort_values("_t"), r, on="_t", by="종목코드", direction="backward")
    out = out.set_index("index").sort_index()
    너무오래됨 = (l["_t"].values - 연월_정수(out["회계연도말"].fillna("1900-01"))) > 최대나이
    out.loc[너무오래됨, 컬럼들] = np.nan
    return out[["회계연도", "회계연도말", *컬럼들]]


def 윈저라이즈(s: pd.Series, 아래=0.01, 위=0.99) -> pd.Series:
    lo, hi = s.quantile(아래), s.quantile(위)
    return s.clip(lo, hi)


def z점수(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def _그룹z(s: pd.Series, 자르기=True) -> pd.Series:
    if s.notna().sum() < 최소종목수:
        return pd.Series(np.nan, index=s.index)
    return z점수(윈저라이즈(s) if 자르기 else s)


def _그룹순위z(s: pd.Series) -> pd.Series:
    n = s.notna().sum()
    if n < 최소종목수:
        return pd.Series(np.nan, index=s.index)
    백분위 = (s.rank(method="average") - 0.5) / n
    return pd.Series(norm.ppf(백분위), index=s.index)


def 시장안_z(df: pd.DataFrame, 값: str, 자르기=True) -> pd.Series:
    """매달(연월) 시장(코스피/코스닥) 안에서 따로: (자르기면) 1%/99% 윈저라이즈 → z점수. 빈칸은 빈칸 그대로."""
    return df.groupby(["연월", 시장], group_keys=False)[값].transform(lambda s: _그룹z(s, 자르기))


def 시장안_순위z(df: pd.DataFrame, 값: str) -> pd.Series:
    """매달 시장 안에서 순위 → 백분위 → 정규분포 점수. 극단값이 커도 순위만 남김 (문서/1_데이터.md 4.3절)."""
    return df.groupby(["연월", 시장], group_keys=False)[값].transform(_그룹순위z)


def 한글_그림설정():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False  # 맑은 고딕에서 − 기호가 깨지는 문제(이전 연구 교훈)
    return plt
