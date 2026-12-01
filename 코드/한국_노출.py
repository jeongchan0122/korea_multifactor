"""
노출 구성 (문서/1_데이터.md 3~5절): 지표 14개 → 지표 z점수 → 테마 8개 z점수, 그리고 점검표.

정의와 이유는 `문서/1_데이터.md` (2026-11-27 확정, 결과 보기 전).
  1단계 지표 원값 (3절)
  2단계 지표 z점수: 방향 뒤집기 → 매달 시장 안에서 1%/99% 윈저라이즈 → z
                   (어닝서프라이즈·ROE는 순위 → 정규 점수, 거래회전율은 log를 씌운 뒤)
  3단계 테마 z점수: 값 있는 지표의 같은 무게 평균(최소 "절반 이상") → 매달 시장 안에서 다시 z
  4단계 점검표·그림 → 결과/한국_노출점검/

점수(노출)는 전 기간(~2026-09) 만들지만 수익률은 쓰지 않음. 수익률과 엮는 검정(한국_선별.py)부터 IS만 사용.

실행: python 코드/한국_노출.py
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from 한국_공통 import (결과, 금융업, 분석대상, 시가총액, 시장, 시장안_순위z, 시장안_z, 신호시작, 연간재무_붙이기, 표_불러오기,
                   표본끝, 한국데이터, 한글_그림설정)

출력 = 결과 / "한국_노출점검"
# 이전 연구(한국 가치 팩터 B/M) 결과와 대조할 때만 쓰는 경로. 없으면 표3만 건너뛴다.
이전연구 = Path(__file__).resolve().parents[2] / "팩터프로젝트"   # 저장소 바깥, 있을 때만 사용
이전연구_스크립트 = 이전연구 / "scripts"
이전연구_노출행렬 = 이전연구 / "결과" / "가치팩터(B-M)" / "노출행렬.parquet"

# 지표: (이름, 방향, 테마)  방향 −1 = 낮을수록 좋음 → 부호 뒤집기
지표목록 = [
    ("B/M", 1, "가치"), ("E/P", 1, "가치"), ("CF/P", 1, "가치"), ("배당수익률", 1, "가치"),
    ("GP/A", 1, "수익성"), ("ROE", 1, "수익성"),
    ("발생액", -1, "이익의질"),
    ("모멘텀_12_1", 1, "모멘텀"),
    ("저변동성", -1, "저변동성"),
    ("거래회전율", -1, "거래회전율"),
    ("EPS수정", 1, "애널리스트"), ("투자의견변화", 1, "애널리스트"), ("어닝서프라이즈", 1, "애널리스트"),
    ("애널리스트수", -1, "소외"),
]
# 테마: 최소 지표 수 = 절반 이상 (문서/1_데이터.md 4.2절)
테마목록 = {"가치": 2, "수익성": 1, "이익의질": 1, "모멘텀": 1, "저변동성": 1, "거래회전율": 1, "애널리스트": 2, "소외": 1}
# 분포 모양 때문에 따로 다루는 지표 (문서/1_데이터.md 4.3절, 표2 점검 후 결정 — 수익률은 보지 않음)
순위z_지표 = {"어닝서프라이즈", "ROE"}   # 분모(예상치·자본)가 0 근처일 때 값이 폭발 → 순위 → 정규 점수
로그_지표 = {"거래회전율"}               # 원래 극단적으로 치우친 지표 → log 후 윈저라이즈 → z (Barra도 log)
금융업제외_지표 = {"GP/A", "발생액"}

재무열 = ["자본총계_지배_천원", "당기순이익_지배_천원", "당기순이익_천원", "영업현금흐름_천원", "현금배당액_보통주_천원",
       "매출총이익_천원", "자산총계_천원", "전년자본_지배_천원", "전년자산_천원"]
컨센열 = ["컨센_EPS_지배_원", "컨센_EPS표준편차_지배_원", "컨센_EPS상향수", "컨센_EPS하향수", "컨센_투자의견_평균",
       "컨센_투자의견_중앙값", "컨센_투자의견_최고", "컨센_투자의견_최저", "컨센_목표주가괴리율_%",
       "컨센_투자의견상향수", "컨센_투자의견하향수", "컨센_투자의견전체수"]
컨센시작 = "2000-09"


def 로그(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}초] {msg}", flush=True)


# ───────────────────────── 1단계: 지표 원값 ─────────────────────────
def 전년값_붙이기(연간: pd.DataFrame) -> pd.DataFrame:
    """ROE·발생액의 평균 분모용: 바로 전 회계연도의 자본(지배)·자산. 전 회계연도 줄이 없으면 빈칸."""
    a = 연간.sort_values(["종목코드", "회계연도"]).drop_duplicates(["종목코드", "회계연도"], keep="last").copy()
    g = a.groupby("종목코드")
    연속 = g["회계연도"].shift(1) == a["회계연도"] - 1
    a["전년자본_지배_천원"] = g["자본총계_지배_천원"].shift(1).where(연속)
    a["전년자산_천원"] = g["자산총계_천원"].shift(1).where(연속)
    return a


def 평균분모(올해: pd.Series, 전년: pd.Series) -> pd.Series:
    """(올해 + 전년) / 2, 전년이 없으면 올해만."""
    return ((올해 + 전년) / 2).where(전년.notna(), 올해)


def 와이드(패널: pd.DataFrame, 값: str) -> pd.DataFrame:
    return 패널.pivot(index="연월", columns="종목코드", values=값).sort_index()


def 길게(w: pd.DataFrame, 이름: str) -> pd.DataFrame:
    return w.stack().rename(이름).reset_index()


def 모멘텀_12_1(패널: pd.DataFrame) -> pd.DataFrame:
    """t−11 ~ t−1월 누적수익률(%), 배당 포함·상폐 미반영, 11개월 모두 있어야 계산. 이전 연구와 같음."""
    r = 와이드(패널, "수정주가수익률_배당포함_%")
    로그수익 = np.log1p(r / 100)
    m = np.expm1(로그수익.shift(1).rolling(11, min_periods=11).sum()) * 100
    return 길게(m, "모멘텀_12_1")


def 거래회전율(패널: pd.DataFrame) -> pd.DataFrame:
    """그달 거래대금 ÷ 그달 시총(원)의 최근 12개월 평균(최소 6개월, 그달 포함). 거래대금 0인 달은 빈칸."""
    p = 패널[["연월", "종목코드", "거래대금_월합계_원", 시가총액]].copy()
    p["월회전율"] = p["거래대금_월합계_원"] / (p[시가총액].where(p[시가총액] > 0) * 1e6)
    p.loc[p["거래대금_월합계_원"] == 0, "월회전율"] = np.nan
    w = 와이드(p, "월회전율")
    return 길게(w.rolling(12, min_periods=6).mean(), "거래회전율")


def 어닝서프라이즈(기본: pd.DataFrame, 분기: pd.DataFrame) -> pd.Series:
    """
    월말까지 발표된(사용가능일 ≤ 월말) 가장 최근 분기의 영업이익 서프라이즈 %, 발표 후 3개월까지만.
    예: 5/10 발표 → 5·6·7월 말 점수로 쓰고 8월 말부터 버림.
    """
    q = 분기.loc[분기["영업이익_서프라이즈_%"].notna(), ["종목코드", "사용가능일", "영업이익_서프라이즈_%"]]
    q = q.sort_values("사용가능일")
    l = 기본[["종목코드", "연월"]].copy()
    l["월말"] = pd.to_datetime(l["연월"]) + pd.offsets.MonthEnd(0)
    l = l.reset_index().sort_values("월말")
    out = pd.merge_asof(l, q, left_on="월말", right_on="사용가능일", by="종목코드", direction="backward")
    # 7월 말이면 4월 30일 이후 발표분까지만 유효 (5·6·7월 말 세 번 사용)
    out["값"] = out["영업이익_서프라이즈_%"].where(out["사용가능일"] > out["월말"] - pd.offsets.MonthEnd(3))
    return out.set_index("index").sort_index()["값"]


def 지표_원값(패널: pd.DataFrame, 연간: pd.DataFrame, 분기: pd.DataFrame) -> pd.DataFrame:
    대상 = 분석대상(패널) & (패널["연월"] >= 신호시작) & (패널["연월"] <= 표본끝)
    기본 = 패널.loc[대상, ["연월", "종목코드", "종목명", 시장, "업종_FnGuide", 시가총액, "변동성_52주_일간_연환산",
                     "컨센_추정기관수", *컨센열]].reset_index(drop=True)
    로그(f"분석 대상 종목-월 {len(기본):,}개 ({기본['연월'].min()} ~ {기본['연월'].max()})")

    재무 = 연간재무_붙이기(기본, 전년값_붙이기(연간), 재무열)
    시총천원 = 기본[시가총액] * 1000
    양수 = lambda x: x.where(x > 0)  # 0 이하는 빈칸 (이전 연구와 같음)
    금융 = 기본["업종_FnGuide"] == 금융업

    원 = 기본[["연월", "종목코드", "종목명", 시장, "업종_FnGuide", 시가총액]].copy()
    원["B/M"] = 양수(재무["자본총계_지배_천원"]) / 시총천원
    원["E/P"] = 양수(재무["당기순이익_지배_천원"]) / 시총천원
    원["CF/P"] = 양수(재무["영업현금흐름_천원"]) / 시총천원
    원["배당수익률"] = 양수(재무["현금배당액_보통주_천원"]) / 시총천원

    자산 = 재무["자산총계_천원"].where(재무["자산총계_천원"] > 0)
    원["GP/A"] = (재무["매출총이익_천원"] / 자산).where(~금융)
    평균자본 = 평균분모(재무["자본총계_지배_천원"], 재무["전년자본_지배_천원"])
    원["ROE"] = 재무["당기순이익_지배_천원"] / 평균자본.where(평균자본 > 0)
    평균자산 = 평균분모(재무["자산총계_천원"], 재무["전년자산_천원"])
    원["발생액"] = ((재무["당기순이익_천원"] - 재무["영업현금흐름_천원"]) / 평균자산.where(평균자산 > 0)).where(~금융)
    로그("재무 지표 7개 완료")

    원 = 원.merge(모멘텀_12_1(패널), on=["연월", "종목코드"], how="left")
    원["저변동성"] = 기본["변동성_52주_일간_연환산"].values
    원 = 원.merge(거래회전율(패널), on=["연월", "종목코드"], how="left")
    로그("가격·거래 지표 3개 완료")

    n = 기본["컨센_추정기관수"]
    상, 하 = 기본["컨센_EPS상향수"], 기본["컨센_EPS하향수"]
    원["EPS수정"] = ((상 - 하) / n.where(n > 0)).clip(-1, 1).values  # 상·하가 빈칸이면 빈칸
    전체 = 기본["컨센_투자의견전체수"]
    원["투자의견변화"] = ((기본["컨센_투자의견상향수"].fillna(0) - 기본["컨센_투자의견하향수"].fillna(0))
                    / 전체.where(전체 > 0)).clip(-1, 1).values
    원["어닝서프라이즈"] = 어닝서프라이즈(기본, 분기).values
    다른컨센있음 = 기본[컨센열].notna().any(axis=1)
    수 = n.copy()
    수[n.isna() & ~다른컨센있음] = 0
    수[기본["연월"] < 컨센시작] = np.nan
    원["애널리스트수"] = np.log1p(수).values
    로그("애널리스트 지표 4개 완료")
    return 원


# ───────────────────────── 2·3단계: z점수 ─────────────────────────
def 지표_z(원: pd.DataFrame) -> pd.DataFrame:
    z = 원[["연월", "종목코드", 시장]].copy()
    for 이름, 방향, _ in 지표목록:
        값 = np.log(원[이름]) if 이름 in 로그_지표 else 원[이름]
        z["_값"] = 값 * 방향
        z[이름] = 시장안_순위z(z, "_값") if 이름 in 순위z_지표 else 시장안_z(z, "_값")
    로그("지표 z점수 14개 완료")
    return z.drop(columns="_값")


def 테마_z(z: pd.DataFrame) -> pd.DataFrame:
    t = z[["연월", "종목코드", 시장]].copy()
    for 테마, 최소 in 테마목록.items():
        열 = [이름 for 이름, _, th in 지표목록 if th == 테마]
        평균 = z[열].mean(axis=1).where(z[열].notna().sum(axis=1) >= 최소)
        t["_값"] = 평균
        t[테마] = 시장안_z(t, "_값", 자르기=False)  # 다시 z (이미 지표마다 윈저라이즈해서 다시 자르지 않음)
    로그("테마 z점수 8개 완료")
    return t.drop(columns="_값")


# ───────────────────────── 4단계: 점검 ─────────────────────────
def 표1_값있는비율(원, z, t):
    지표 = [이름 for 이름, _, _ in 지표목록]
    전체 = pd.concat([z[지표].notna(), t[list(테마목록)].notna().add_prefix("테마_")], axis=1)
    전체[시장] = z[시장].map({"KS": "코스피", "KQ": "코스닥"})
    전체["기간"] = np.where(z["연월"] <= "2015-12", "IS", "OOS")
    시장별 = 전체.groupby([시장, "기간"]).mean().T.round(3)
    시장별.index.name = "항목"
    시장별.to_csv(출력 / "표1_값있는비율_시장별.csv", encoding="utf-8-sig")
    전체["연도"] = z["연월"].str[:4]
    연도별 = 전체.drop(columns=[시장, "기간"]).groupby("연도").mean().T.round(3)
    연도별.index.name = "항목"
    연도별.to_csv(출력 / "표1b_값있는비율_연도별.csv", encoding="utf-8-sig")
    return 시장별


def 표2_z분포(z):
    행 = {}
    for 이름, _, _ in 지표목록:
        s = z[이름].dropna()
        q = s.quantile([.01, .05, .25, .5, .75, .95, .99])
        행[이름] = {"개수": len(s), "1%": q[.01], "5%": q[.05], "25%": q[.25], "중간": q[.5], "75%": q[.75],
                  "95%": q[.95], "99%": q[.99], "가운데50%폭": q[.75] - q[.25],
                  "|z|>3비율": (s.abs() > 3).mean(), "최소": s.min(), "최대": s.max()}
    표 = pd.DataFrame(행).T
    표.index.name = "항목"
    표["참고_정규분포_가운데50%폭"] = 1.349
    표.round(3).to_csv(출력 / "표2_z분포.csv", encoding="utf-8-sig")
    return 표


def 표2b_테마분포(t):
    행 = {}
    for 테마 in 테마목록:
        s = t[테마].dropna()
        q = s.quantile([.01, .25, .5, .75, .99])
        행[테마] = {"개수": len(s), "1%": q[.01], "25%": q[.25], "중간": q[.5], "75%": q[.75], "99%": q[.99],
                  "가운데50%폭": q[.75] - q[.25], "|z|>3비율": (s.abs() > 3).mean()}
    표 = pd.DataFrame(행).T
    표.index.name = "테마"
    표.round(3).to_csv(출력 / "표2b_테마z분포.csv", encoding="utf-8-sig")
    return 표


def 표3_이전연구대조(원, 패널):
    행 = []
    # B/M: 이전 연구의 노출 행렬(그달 시총 기준)과 원값 비교
    e = pd.read_parquet(이전연구_노출행렬, columns=["연월", "종목코드", "BM"])
    m = 원[["연월", "종목코드", "B/M"]].merge(e, on=["연월", "종목코드"], how="inner").dropna()
    차이 = (m["B/M"] - m["BM"]).abs() / m["BM"].abs()
    행.append({"항목": "B/M 원값", "비교한 종목-월": len(m), "상관": m["B/M"].corr(m["BM"]),
              "상대차이 1e-9 이하 비율": (차이 <= 1e-9).mean(), "최대 상대차이": 차이.max(),
              "이전 연구에만 있음": len(e.dropna()) - len(m)})
    # 12-1 모멘텀: 이전 연구의 함수를 그대로 불러와 같은 패널로 계산
    sys.path.insert(0, str(이전연구_스크립트))
    spec = importlib.util.spec_from_file_location("이전연구_순수팩터", str(이전연구_스크립트 / "가치팩터(B-M) 순수팩터.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    삼 = mod.momentum_12_1(패널[["연월", "종목코드", "수정주가수익률_배당포함_%"]])
    m = 원[["연월", "종목코드", "모멘텀_12_1"]].merge(삼, on=["연월", "종목코드"], how="inner").dropna()
    차이 = (m["모멘텀_12_1"] - m["모멘텀원값"]).abs()
    행.append({"항목": "12-1 모멘텀 원값", "비교한 종목-월": len(m), "상관": m["모멘텀_12_1"].corr(m["모멘텀원값"]),
              "상대차이 1e-9 이하 비율": (차이 <= 1e-9 * m["모멘텀원값"].abs().clip(lower=1)).mean(),
              "최대 상대차이": 차이.max(), "이전 연구에만 있음": np.nan})
    표 = pd.DataFrame(행).set_index("항목")
    표.to_csv(출력 / "표3_이전연구대조.csv", encoding="utf-8-sig")
    return 표


def 표4_자동점검(원, z, t):
    행 = []
    대상 = [(이름, z[이름], 이름) for 이름, _, _ in 지표목록] + [(f"테마_{테마}", t[테마], 테마) for 테마 in 테마목록]
    for 표시, s, 이름 in 대상:
        df = pd.DataFrame({"연월": z["연월"], 시장: z[시장], "v": s}).dropna()
        g = df.groupby(["연월", 시장])["v"]
        평균, 표준편차 = g.mean(), g.std()
        행.append({"항목": 표시, "검사": "매달·시장별 평균≈0, 표준편차≈1",
                  "결과": f"|평균| 최대 {평균.abs().max():.2e}, |표준편차−1| 최대 {(표준편차 - 1).abs().max():.3f}",
                  "통과": bool(평균.abs().max() < (0.01 if 표시 in 순위z_지표 else 1e-8)
                              and (표준편차 - 1).abs().max() < (0.05 if 표시 in 순위z_지표 else 1e-8))})
    for 이름, 방향, _ in 지표목록:
        df = pd.DataFrame({"원": 원[이름], "z": z[이름]}).dropna()
        상관 = df["원"].corr(df["z"], method="spearman")
        행.append({"항목": 이름, "검사": f"방향: 원값과 z의 순위 상관 부호 = {'+' if 방향 > 0 else '−'}",
                  "결과": f"{상관:+.3f}", "통과": bool(np.sign(상관) == 방향)})
    for 이름 in 금융업제외_지표:
        k = int(z.loc[원["업종_FnGuide"] == 금융업, 이름].notna().sum())
        행.append({"항목": 이름, "검사": "금융업 z가 모두 빈칸", "결과": f"금융업 값 {k}개", "통과": k == 0})
    for 이름 in ["E/P", "CF/P", "배당수익률", "B/M"]:
        k = int((원[이름] <= 0).sum())
        행.append({"항목": 이름, "검사": "0 이하 값 없음(적자·마이너스·무배당·자본잠식 제외)", "결과": f"{k}개", "통과": k == 0})
    for 이름, 하, 상 in [("EPS수정", -1, 1), ("투자의견변화", -1, 1)]:
        ok = bool(원[이름].dropna().between(하, 상).all())
        행.append({"항목": 이름, "검사": "−1 ~ +1 범위", "결과": "범위 안" if ok else "범위 밖 있음", "통과": ok})
    k = int((원["애널리스트수"].notna() & (원["연월"] < 컨센시작)).sum())
    행.append({"항목": "애널리스트수", "검사": "2000-09 이전 빈칸", "결과": f"{k}개", "통과": k == 0})
    표 = pd.DataFrame(행)
    표.to_csv(출력 / "표4_자동점검.csv", encoding="utf-8-sig", index=False)
    return 표


def 그림들(z, t):
    plt = 한글_그림설정()
    이름들 = [n for n, _, _ in 지표목록]
    fig, ax = plt.subplots(figsize=(13, 5))
    데이터 = [z[n].dropna().values for n in 이름들]
    ax.boxplot(데이터, whis=(1, 99), showfliers=False, tick_labels=이름들)
    ax.axhline(0, color="gray", lw=0.8)
    for y in (-1, 1):
        ax.axhline(y, color="gray", lw=0.5, ls=":")
    ax.set_ylabel("z점수 (상자: 25~75%, 수염: 1~99%)")
    ax.set_title("그림1. 지표별 z점수 분포 (전 기간, 시장 안 z) — 상자가 납작할수록 가운데 종목들이 구분이 안 됨")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(출력 / "그림1_지표별_z분포.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, (코드, 이름) in zip(axes, [("KS", "코스피"), ("KQ", "코스닥")]):
        sub = t[t[시장] == 코드]
        비율 = sub[list(테마목록)].notna().groupby(sub["연월"]).mean()
        비율.index = pd.to_datetime(비율.index)
        for 테마 in 테마목록:
            ax.plot(비율.index, 비율[테마] * 100, label=테마, lw=1.3)
        ax.axvline(pd.Timestamp("2016-01-01"), color="gray", ls="--", lw=0.8)
        ax.set_title(f"{이름}"); ax.set_ylim(0, 105); ax.grid(alpha=.3)
    axes[0].set_ylabel("테마 점수가 있는 종목 비율 (%)")
    axes[1].legend(loc="lower right", fontsize=8, ncol=2)
    fig.suptitle("그림2. 테마별 점수가 있는 종목 비율 (점선 = OOS 시작 2016-01)")
    fig.tight_layout(); fig.savefig(출력 / "그림2_테마별_값있는비율.png", dpi=150); plt.close(fig)


def main():
    출력.mkdir(parents=True, exist_ok=True)
    패널 = 표_불러오기("월별패널")
    연간 = 표_불러오기("연간재무")
    분기 = 표_불러오기("분기실적")
    로그("데이터 불러옴")

    원 = 지표_원값(패널, 연간, 분기)
    z = 지표_z(원)
    t = 테마_z(z)

    저장 = 원[["연월", "종목코드", "종목명", 시장, "업종_FnGuide", 시가총액]].copy()
    for 이름, _, _ in 지표목록:
        저장[f"{이름}_원값"] = 원[이름].values
        저장[f"{이름}_z"] = z[이름].values
    저장.to_parquet(한국데이터 / "노출_지표.parquet", index=False)
    t.to_parquet(한국데이터 / "노출_테마.parquet", index=False)
    로그("저장: 가공데이터/한국/노출_지표.parquet, 노출_테마.parquet")

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("\n[표1 값이 있는 비율]"); print(표1_값있는비율(원, z, t).to_string())
        print("\n[표2 지표 z분포]"); print(표2_z분포(z).to_string())
        print("\n[표2b 테마 z분포]"); print(표2b_테마분포(t).to_string())
        # 표3은 이전 연구(한국 가치 팩터 B/M) 파일이 있을 때만 만든다. 저장된 결과: 결과/한국_노출점검/표3_이전연구대조.csv
        if 이전연구_노출행렬.exists() and 이전연구_스크립트.exists():
            print("\n[표3 이전 연구 대조]"); print(표3_이전연구대조(원, 패널).to_string())
        else:
            print("\n[표3 이전 연구 대조] 이전 연구 파일이 없어 건너뜀")
        표4 = 표4_자동점검(원, z, t)
        print("\n[표4 자동 점검]"); print(표4.to_string())
        print(f"\n자동 점검 통과 {int(표4['통과'].sum())} / {len(표4)}")
    그림들(z, t)
    로그(f"점검 결과 저장: {출력}")


if __name__ == "__main__":
    main()
