"""
멀티팩터(문서/3_멀티팩터.md)와 팩터 타이밍(문서/4_팩터타이밍.md)에서 같이 쓰는 포트폴리오 도구.

결정은 `문서/3_멀티팩터.md` (2026-11-30, IS 결과 보기 전).
  종합점수        Σ 가중치ₖ·zₖ, 빈칸 = 0(중립), 테마 3개 이상 있어야 점수. 가중치는 상수 또는 달마다(SC 타이밍)
  이삼_비중       매달, 시장 안 사이즈 중앙값 × 점수 30/70% → (SH+BH)/2 − (SL+BL)/2, 바구니 안 시총가중
                   (이전 연구의 HML과 같은 방식. 기준선만 시장 안에서)
  노출목표_비중   min Σ w²/√ME s.t. 노출 = 1, 업종·사이즈·베타(·코스닥) = 0 → 롱 1·숏 1, 종목 상한 10%
                   (= 순수 회귀 포트폴리오. 상한 처리는 이전 미국 연구와 같은 방식)
  PC_합치기       종목별 순비중 = Σ aₖ·wₖ (aₖ 상수 1/5 또는 달마다), 상쇄 비율
  수익_회전       월 수익 Σ wᵢ rᵢ, 회전율 Σ|wₜ − w̃ₜ₋₁| (w̃ = w(1 + r)), 매도분 Σ max(0, w̃ₜ₋₁ − wₜ)
  비용            10bp × 회전율 + 그 시기 거래세 × 매도분 (첫 달은 비용 없음 = 처음 만드는 거래)
  타이밍 배분     FM 신호(12개월 ÷ 10년 σ, ±2), B 기울이기, 공매도 없는 샤프 최대(FM + 위험·위험만), A 원논문

비중 표 형식: 연월(구성 월 t), 종목코드, 비중(롱 +, 숏 −). 수익은 수익률 월(t + 1)로 표시.
"""
import itertools

import numpy as np
import pandas as pd

from 한국_공통 import 시가총액, 시장, 시장안_z, 신호시작, 연월_이동, 최소종목수, 표_불러오기

수익률 = "수정주가수익률_배당포함_상폐반영_%"
업종 = "업종_FnGuide"
최소테마수 = 3
종목상한 = 0.10
수수료_bp = 10.0


# ───────────────────────── 자료 ─────────────────────────
def 기본자료(테마들: list, 점수끝: str) -> pd.DataFrame:
    """
    종목-월(구성 월 t) 한 줄: 테마 z, 업종, 시가총액, 사이즈·베타 z(시장 안), 코스닥, 다음 달 수익률.
    범위 = 노출 점수를 만든 분석 대상 전체 (한국_노출.py). 다음 달 수익률 빈칸은 0으로 처리(IS 1건, 미리 빼면 미래 정보).
    """
    지 = 표_불러오기("노출_지표", ["연월", "종목코드", 시장, 업종, 시가총액])
    테 = 표_불러오기("노출_테마", ["연월", "종목코드", *테마들])
    df = 지.merge(테, on=["연월", "종목코드"], how="left", validate="one_to_one")
    df = df[(df["연월"] >= 신호시작) & (df["연월"] <= 점수끝)].reset_index(drop=True)

    패널 = 표_불러오기("월별패널", ["연월", "종목코드", "베타_52주_일간", 수익률])
    df = df.merge(패널[["연월", "종목코드", "베타_52주_일간"]], on=["연월", "종목코드"], how="left", validate="one_to_one")
    다음 = 패널[["연월", "종목코드", 수익률]].dropna().copy()
    다음["연월"] = 연월_이동(다음["연월"], -1)
    df = df.merge(다음.rename(columns={수익률: "다음달수익률"}), on=["연월", "종목코드"], how="left", validate="one_to_one")
    df["수익빈칸"] = df["다음달수익률"].isna()
    df["다음달수익률"] = df["다음달수익률"].fillna(0.0)

    # 통제 변수: 순수 회귀와 같은 방식 (같은 종목 범위, 매달 시장 안 1%/99% 윈저라이즈 → z)
    df["_값"] = np.log(df[시가총액])
    df["사이즈"] = 시장안_z(df, "_값")
    df["_값"] = df["베타_52주_일간"]
    df["베타"] = 시장안_z(df, "_값")
    df["코스닥"] = (df[시장] == "KQ").astype(float)
    return df.drop(columns=["_값"])


# ───────────────────────── 점수 ─────────────────────────
def 종합점수(df: pd.DataFrame, 테마들: list, 가중치=None) -> pd.Series:
    """Σ 가중치ₖ·zₖ (빈칸 = 0). 가중치: None = 같은 무게, dict = 상수, DataFrame(행 = 연월, 열 = 테마) = 달마다."""
    z = df[테마들]
    if 가중치 is None:
        w = np.full((len(df), len(테마들)), 1.0 / len(테마들))
    elif isinstance(가중치, dict):
        w = np.tile([가중치[k] for k in 테마들], (len(df), 1))
    else:
        w = 가중치[테마들].reindex(df["연월"]).values
    점수 = (z.fillna(0.0).values * w).sum(axis=1)
    return pd.Series(점수, index=df.index).where(z.notna().sum(axis=1) >= 최소테마수)


# ───────────────────────── 2×3 VW ─────────────────────────
def 이삼_비중(df: pd.DataFrame, 점수열: str) -> pd.DataFrame:
    d = df.dropna(subset=[점수열]).copy()
    조각 = []
    for (_, _), g in d.groupby(["연월", 시장]):
        if len(g) < 최소종목수:
            continue
        중앙 = g[시가총액].median()
        lo, hi = g[점수열].quantile(0.3), g[점수열].quantile(0.7)
        크기 = np.where(g[시가총액] <= 중앙, "S", "B")
        점 = np.select([g[점수열] <= lo, g[점수열] >= hi], ["L", "H"], "M")
        조각.append(pd.DataFrame({"연월": g["연월"].values, "종목코드": g["종목코드"].values,
                                "바구니": np.char.add(크기.astype(str), 점.astype(str)), "ME": g[시가총액].values}))
    b = pd.concat(조각, ignore_index=True)
    b = b[b["바구니"].isin(["SH", "BH", "SL", "BL"])]
    b["비중"] = b["ME"] / b.groupby(["연월", "바구니"])["ME"].transform("sum") * 0.5
    b.loc[b["바구니"].str.endswith("L"), "비중"] *= -1
    return b[["연월", "종목코드", "비중"]].reset_index(drop=True)


# ───────────────────────── 노출 목표 ─────────────────────────
def _풀기(X, d, b):
    """min Σ w² d  s.t.  X'w = b  →  w = D⁻¹X (X'D⁻¹X)⁻¹ b  (이전 미국 연구와 같은 식)"""
    XD = X / d[:, None]
    return XD @ (np.linalg.pinv(X.T @ XD) @ b)


def 노출목표_비중(df: pd.DataFrame, 노출열: str, 상한=종목상한, 반복=20):
    """
    매달: min Σ w²/√ME  s.t.  노출 = 1, 업종 더미·사이즈·베타(두 시장이면 코스닥) 노출 = 0.
    → 롱 합 1·숏 합 1로 맞춤(섹터 노출 0이라 순투자 0) → |w| > 상한인 종목은 상한에 고정하고 나머지로 다시 풂.
    반환: (비중 표, 달별 기록: 노출값·상한 종목 수·최대 |비중|·통제 노출 최대 오차)
    """
    d = df.dropna(subset=[노출열, 업종, "사이즈", "베타"])
    비중들, 기록 = [], []
    for 연월, g in d.groupby("연월"):
        if len(g) < 최소종목수:
            continue
        더미 = pd.get_dummies(g[업종], dtype=float).values
        통제 = ["사이즈", "베타"] + (["코스닥"] if g[시장].nunique() > 1 else [])
        X = np.column_stack([g[노출열].values, 더미, g[통제].values])
        b = np.r_[1.0, np.zeros(X.shape[1] - 1)]
        dv = 1.0 / np.sqrt(g[시가총액].values)
        w = _풀기(X, dv, b)
        척도 = w[w > 0].sum()
        w, b = w / 척도, b / 척도
        고정 = np.zeros(len(w), bool)
        for _ in range(반복):
            넘침 = (~고정) & (np.abs(w) > 상한 + 1e-12)
            if not 넘침.any():
                break
            고정 |= 넘침
            w[고정] = np.sign(w[고정]) * 상한
            자유 = ~고정
            w[자유] = _풀기(X[자유], dv[자유], b - X[고정].T @ w[고정])
        w = w / w[w > 0].sum()
        노출 = X.T @ w
        오차 = np.abs(노출[1:]).max()
        assert 오차 < 1e-6, f"{연월} {노출열}: 통제 노출이 0이 아님 ({오차:.1e})"
        비중들.append(pd.DataFrame({"연월": 연월, "종목코드": g["종목코드"].values, "비중": w}))
        기록.append({"연월": 연월, "노출값": 노출[0], "상한종목수": int(고정.sum()), "최대비중": np.abs(w).max(),
                   "종목수": len(w), "통제노출_최대오차": 오차})
    return pd.concat(비중들, ignore_index=True), pd.DataFrame(기록).set_index("연월")


# ───────────────────────── PC 합치기 ─────────────────────────
def PC_합치기(비중들: dict, 배분=None):
    """종목별 순비중 = Σ aₖ·wₖ. 배분: None = 같은 무게, DataFrame(행 = 연월, 열 = 테마) = 달마다(팩터 타이밍). 반환: (순비중, 상쇄표)"""
    조각 = []
    for k, w in 비중들.items():
        a = (1.0 / len(비중들)) if 배분 is None else w["연월"].map(배분[k]).values
        조각.append(w.assign(기여=w["비중"] * a))
    전부 = pd.concat(조각, ignore_index=True)
    개별 = 전부["기여"].abs().groupby(전부["연월"]).sum()
    순 = 전부.groupby(["연월", "종목코드"], as_index=False)["기여"].sum().rename(columns={"기여": "비중"})
    순 = 순[순["비중"] != 0]
    순총 = 순["비중"].abs().groupby(순["연월"]).sum()
    상쇄 = pd.DataFrame({"개별총비중": 개별, "상쇄후총비중": 순총})
    상쇄["상쇄비율"] = 1 - 상쇄["상쇄후총비중"] / 상쇄["개별총비중"]
    return 순.reset_index(drop=True), 상쇄


# ───────────────────────── 수익·회전·비용 ─────────────────────────
def 수익_회전(비중: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """반환(행 = 수익률 월): 수익_% (비용 전), 회전율, 매도분, 숏총액. 회전율·매도분은 그 수익을 위한 구성 거래(첫 달 NaN)."""
    m = 비중.merge(df[["연월", "종목코드", "다음달수익률"]], on=["연월", "종목코드"], how="left")
    m["다음달수익률"] = m["다음달수익률"].fillna(0.0)
    수익 = (m["비중"] * m["다음달수익률"]).groupby(m["연월"]).sum()
    W = m.pivot(index="연월", columns="종목코드", values="비중").fillna(0.0).sort_index()
    R = m.pivot(index="연월", columns="종목코드", values="다음달수익률").reindex_like(W).fillna(0.0)
    월 = 연월_이동(W.index, 0)
    assert (연월_이동(월[:-1], 1) == 월[1:]).all(), "구성 월이 연속되지 않음"
    변한 = W.values * (1 + R.values / 100)
    Δ = W.values[1:] - 변한[:-1]
    회전 = np.r_[np.nan, np.abs(Δ).sum(axis=1)]
    매도 = np.r_[np.nan, np.clip(-Δ, 0, None).sum(axis=1)]
    out = pd.DataFrame({"수익_%": 수익.reindex(W.index).values, "회전율": 회전, "매도분": 매도,
                        "숏총액": -np.clip(W.values, None, 0).sum(axis=1)}, index=연월_이동(W.index, 1))
    out.index.name = "수익률월"
    return out


def 거래세(거래월) -> np.ndarray:
    """
    매도 금액 기준 증권거래세(%, 코스피는 농특세 0.15% 포함, 코스피 = 코스닥). 문서/4_팩터타이밍.md 17.1절 (2026-11-30 확인).
    거래월 = 구성 월(그달 말 거래). 2019-06-03 인하 → 2019-05 말 거래는 0.30%.
    2021~2022 0.23%·2024 0.18%는 기억 기반(검색으로 직접 확인 못 함, 차이 0.02~0.03%p).
    """
    월 = pd.Series(거래월).astype(str).values
    구간 = [("2019-05", 0.30), ("2020-12", 0.25), ("2022-12", 0.23), ("2023-12", 0.20), ("2024-12", 0.18),
          ("2025-12", 0.15), ("2026-12", 0.20)]
    세율 = np.select([월 <= 끝 for 끝, _ in 구간], [r for _, r in 구간], np.nan)
    assert not np.isnan(세율).any(), "거래세 표 범위 밖"
    return 세율


def 비용차감(r: pd.DataFrame, 배수=1.0) -> pd.Series:
    """비용(%) = 배수 × (10bp × 회전율 + 그 거래 월의 거래세 × 매도분). 첫 달(회전율 NaN)은 비용 0.
    r의 행 = 수익률 월 → 거래는 그 전달 말(구성 월)."""
    거래월 = 연월_이동(r.index, -1)
    비용 = 배수 * (수수료_bp / 100 * r["회전율"].fillna(0) + 거래세(거래월) * r["매도분"].fillna(0))
    return r["수익_%"] - 비용


# ───────────────────────── 타이밍 배분 ─────────────────────────
# 결정: `문서/4_팩터타이밍.md` (2026-11-30, OOS 보기 전)
신호_개월, 신호σ_개월, 신호상한 = 12, 120, 2.0
공분산_개월, 공분산_축소 = 36, 0.5


def _과거(테마수익: pd.DataFrame, t: str, n: int) -> pd.DataFrame:
    """수익률 월 ≤ t (t월 말까지 실현된 수익)의 최근 n개월. 미래 정보가 들어가면 실패."""
    과거 = 테마수익.loc[테마수익.index <= t].tail(n)
    assert 과거.index.max() <= t and len(과거) == n and 과거.notna().all().all(), f"{t}: 과거 {n}개월 부족"
    return 과거


def FM신호(테마수익: pd.DataFrame, t: str) -> pd.Series:
    """sₖ = clip(최근 12개월 수익 합 ÷ 최근 120개월 연환산 변동성, ±2) (Gupta & Kelly 식 (1), j = 12)."""
    누적 = _과거(테마수익, t, 신호_개월).sum()
    σ = _과거(테마수익, t, 신호σ_개월).std() * np.sqrt(12)
    return (누적 / σ).clip(-신호상한, 신호상한)


def 공분산(테마수익: pd.DataFrame, t: str) -> pd.DataFrame:
    """직전 36개월 공분산, 대각으로 50% 축소."""
    S = _과거(테마수익, t, 공분산_개월).cov()
    return (1 - 공분산_축소) * S + 공분산_축소 * pd.DataFrame(np.diag(np.diag(S)), index=S.index, columns=S.columns)


def 배분_FM(s: pd.Series) -> pd.Series:
    """B 기울이기: aₖ ∝ (1 + sₖ/2), 합 1 (공매도 없음)."""
    a = 1 + s / 2
    return a / a.sum()


def 배분_원논문(s: pd.Series) -> pd.Series:
    """A (보고용, PC만): aₖ = sₖ/5, 음수 = 그 테마 반대로 보유."""
    return s / len(s)


def 배분_위험(μ: pd.Series, Σ: pd.DataFrame) -> pd.Series:
    """공매도 없는 샤프 최대: max μ'a/√(a'Σa), aₖ ≥ 0, Σa = 1. 부분집합마다 Σ⁻¹μ를 풀어 양수인 것 중 샤프 최대 (정확한 답)."""
    이름 = list(μ.index)
    최고, 최고a = -np.inf, None
    for r in range(1, len(이름) + 1):
        for 부분 in itertools.combinations(range(len(이름)), r):
            idx = list(부분)
            w = np.linalg.solve(Σ.values[np.ix_(idx, idx)], μ.values[idx])
            if (w <= 0).any():
                continue
            a = np.zeros(len(이름))
            a[idx] = w / w.sum()
            샤프 = (μ.values @ a) / np.sqrt(a @ Σ.values @ a)
            if 샤프 > 최고:
                최고, 최고a = 샤프, a
    assert 최고a is not None, "가능한 배분 없음"
    return pd.Series(최고a, index=이름)


def 타이밍_배분표(테마수익: pd.DataFrame, 구성월들) -> dict:
    """구성 월마다 전략별 테마 배분. 반환: {전략: DataFrame(행 = 구성 월, 열 = 테마)}, 신호표."""
    줄 = {k: {} for k in ["Static", "FM", "FM위험", "위험만", "원논문"]}
    신호 = {}
    for t in 구성월들:
        s = FM신호(테마수익, t)
        Σ = 공분산(테마수익, t)
        σ = pd.Series(np.sqrt(np.diag(Σ)), index=Σ.index)
        신호[t] = s
        줄["Static"][t] = pd.Series(1 / len(s), index=s.index)
        줄["FM"][t] = 배분_FM(s)
        줄["FM위험"][t] = 배분_위험(σ * (1 + s / 2), Σ)
        줄["위험만"][t] = 배분_위험(σ, Σ)
        줄["원논문"][t] = 배분_원논문(s)
    표 = {k: pd.DataFrame(v).T for k, v in 줄.items()}
    for k in ["Static", "FM", "FM위험", "위험만"]:
        assert (표[k].values >= -1e-12).all() and np.allclose(표[k].sum(axis=1), 1), f"{k}: 배분이 음수이거나 합 ≠ 1"
    return 표, pd.DataFrame(신호).T


# ───────────────────────── 진단 ─────────────────────────
def 노출진단(비중: pd.DataFrame, df: pd.DataFrame, 테마들: list) -> pd.DataFrame:
    """달별 포트폴리오 노출: 테마 Σwz(빈칸 = 0), 사이즈·베타·코스닥, 업종 노출 최대 |·|."""
    m = 비중.merge(df[["연월", "종목코드", 업종, "사이즈", "베타", "코스닥", *테마들]], on=["연월", "종목코드"], how="left")
    열 = [*테마들, "사이즈", "베타", "코스닥"]
    v = m[열].fillna(0.0).mul(m["비중"], axis=0)
    out = v.groupby(m["연월"]).sum()
    업 = m.groupby(["연월", m[업종].fillna("업종없음")])["비중"].sum().abs().groupby(level=0).max()
    out["업종_최대"] = 업
    return out


def 유효종목수(비중: pd.DataFrame) -> pd.DataFrame:
    """레그별 1 ÷ Σp² (p = 레그 안 비중 비율)."""
    out = {}
    for 이름, 조건 in [("롱", 비중["비중"] > 0), ("숏", 비중["비중"] < 0)]:
        w = 비중.loc[조건, "비중"].abs()
        p = w / w.groupby(비중.loc[조건, "연월"]).transform("sum")
        out[이름] = 1 / (p ** 2).groupby(비중.loc[조건, "연월"]).sum()
    return pd.DataFrame(out)
