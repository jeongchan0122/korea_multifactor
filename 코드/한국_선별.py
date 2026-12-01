"""
팩터 선택 (문서/2_팩터선택.md 6~10절): 8개 테마를 검정하고, 겹침을 확인하고, 미리 정한 규칙으로 멀티팩터 조합을 고른다.

결정은 `문서/2_팩터선택.md` (2026-11-28 확정, 결과 보기 전). 근거 코드는 이전 연구(한국 가치 팩터 B/M)의
`가치팩터(B-M) 순수팩터.py`.

  검정: 매달 횡단면 WLS(√시가총액 가중), 종속변수 = 다음 달 배당 포함·상폐 반영 수익률(%)
      단일 버전: 다음달수익률 = 절편 + b·테마
      순수 버전: 다음달수익률 = Σ업종더미(절편 대신) + b·테마 + 사이즈 + 베타 + 코스닥더미
      매달 b의 시계열 → 평균, Newey-West t / IS 앞(~2007-12)·뒤(2008-01~) 절반 / IC(보고용)
  겹침: 순수 b 상관(판정용), 켄달 타우(보고용), 함께 넣은 순수 회귀(빈칸 = 0, 점수 2001-01부터)
  선택: 자격(순수 b > 0, t ≥ 2, 두 절반 모두 b > 0) → 3개 미만이면 채우기 → 겹침 규칙 A·B

IS만 사용: 점수 2000-06 ~ 2015-11 → 수익률 2000-07 ~ 2015-12 (186개월). 2015-12 점수는 쓰지 않음(코드에서 확인).
선택은 '전체'에서 한 번만. 코스피·코스닥별 결과는 보고용(선택에는 쓰지 않음).

실행: python 코드/한국_선별.py   →  결과/한국_선별/
"""
import itertools
import time

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from 한국_공통 import (IS끝, 결과, 뉴이웨스트_t, 시가총액, 시장, 시장안_z, 신호시작, 연월_이동, 최소종목수, 표_불러오기,
                   표본시작, 한글_그림설정)
from 한국_노출 import 지표목록, 테마목록

출력 = 결과 / "한국_선별"
수익률 = "수정주가수익률_배당포함_상폐반영_%"   # 이전 연구의 RET
베타원값 = "베타_52주_일간"
업종 = "업종_FnGuide"

테마들 = list(테마목록)
지표들 = [이름 for 이름, _, _ in 지표목록]
지표열 = {이름: f"지표_{이름}" for 이름 in 지표들}   # 지표 이름이 테마 이름과 겹쳐서(저변동성·거래회전율) 앞에 붙임
재무테마 = ["가치", "수익성", "이익의질"]

점수끝 = 연월_이동([IS끝], -1)[0]   # 2015-11: 수익률 2015-12까지
앞끝, 뒤시작 = "2007-12", "2008-01"      # IS 반분 (수익률 월 기준)
KIFRS전끝, KIFRS후시작 = "2010-12", "2011-01"
함께회귀시작 = "2001-01"                  # 점수 월 기준 (애널리스트·소외 2000-09~, 서프라이즈 실질 2001~)

자격t = 2.0
경계 = (1.5, 2.5)
겹침상관 = 0.7
최소선택 = 3


def 로그(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}초] {msg}", flush=True)


# ───────────────────────── 데이터 ─────────────────────────
def 기본표() -> pd.DataFrame:
    """종목-월(점수 월) 한 줄: 테마 8개 z, 지표 14개 z, 업종, 가중치, 통제 변수 z, 다음 달 수익률."""
    지표 = 표_불러오기("노출_지표", ["연월", "종목코드", 시장, 업종, 시가총액, *[f"{n}_z" for n in 지표들]])
    지표 = 지표.rename(columns={f"{n}_z": 지표열[n] for n in 지표들})
    테마 = 표_불러오기("노출_테마", ["연월", "종목코드", *테마들])
    df = 지표.merge(테마, on=["연월", "종목코드"], how="left", validate="one_to_one")
    df = df[(df["연월"] >= 신호시작) & (df["연월"] <= 점수끝)].reset_index(drop=True)

    패널 = 표_불러오기("월별패널", ["연월", "종목코드", 베타원값, 수익률])
    df = df.merge(패널[["연월", "종목코드", 베타원값]], on=["연월", "종목코드"], how="left", validate="one_to_one")
    다음 = 패널[["연월", "종목코드", 수익률]].dropna().copy()
    다음["연월"] = 연월_이동(다음["연월"], -1)   # 다음 달 수익률을 이번 달 줄에 붙임 (이전 연구와 같음)
    df = df.merge(다음.rename(columns={수익률: "다음달수익률"}), on=["연월", "종목코드"], how="left", validate="one_to_one")

    # 통제 변수: 테마 점수와 같은 종목 범위에서 매달 시장 안 1%/99% 윈저라이즈 → z
    df["_값"] = np.log(df[시가총액])
    df["사이즈"] = 시장안_z(df, "_값")
    df["_값"] = df[베타원값]
    df["베타"] = 시장안_z(df, "_값")
    df["코스닥"] = (df[시장] == "KQ").astype(float)
    df["가중치"] = np.sqrt(df[시가총액])   # √시가총액 가중 (이전 연구와 같음)
    df = df.drop(columns=["_값"])

    df = df.dropna(subset=["다음달수익률"]).reset_index(drop=True)
    assert df["연월"].min() == 신호시작 and df["연월"].max() == 점수끝, "IS 범위가 다름"
    assert (연월_이동(df["연월"].unique(), 1) <= IS끝).all(), "OOS 수익률이 섞임"
    로그(f"기본표: {len(df):,}줄, 점수 {df['연월'].min()} ~ {df['연월'].max()}, 수익률 {표본시작} ~ {IS끝}")
    return df


# ───────────────────────── 매달 횡단면 회귀 ─────────────────────────
def 한달회귀(g: pd.DataFrame, 노출: list, 순수: bool):
    """한 달치 WLS. 반환: 노출별 b(=노출 1짜리 포트폴리오 수익률), 노출 제약 오차(이전 연구와 같은 방식)."""
    if 순수:
        더미 = pd.get_dummies(g[업종], dtype=float).values
        통제 = ["사이즈", "베타"] + (["코스닥"] if g[시장].nunique() > 1 else [])
        X = np.column_stack([더미, g[노출].values, g[통제].values])
        k = 더미.shape[1]
    else:
        X = np.column_stack([np.ones(len(g)), g[노출].values])
        k = 1
    XtW = X.T * g["가중치"].values
    H = np.linalg.solve(XtW @ X, XtW)            # 행마다 하나의 포트폴리오 비중
    b = H[k:k + len(노출)] @ g["다음달수익률"].values
    노출값 = X.T @ H[k:k + len(노출)].T            # (변수 수 × 노출 수): 자기 노출 1, 나머지 0이어야 함
    목표 = np.zeros_like(노출값)
    목표[k:k + len(노출), :] = np.eye(len(노출))
    return b, np.abs(노출값 - 목표).max()


def 월별b(df: pd.DataFrame, 노출: list, 순수: bool, 빈칸0=False) -> pd.DataFrame:
    """매달 회귀한 b. 행 = 수익률 월(점수 월 + 1). 열 = 노출들 + 종목수."""
    필요 = ["다음달수익률", "가중치"] + ([업종, "사이즈", "베타"] if 순수 else [])
    d = df.dropna(subset=필요)
    if 빈칸0:
        d = d.assign(**{c: d[c].fillna(0.0) for c in 노출})
    else:
        d = d.dropna(subset=노출)
    줄 = {}
    for 연월, g in d.groupby("연월"):
        if len(g) < 최소종목수:
            continue
        b, 오차 = 한달회귀(g, 노출, 순수)
        assert 오차 < 1e-6, f"{연월} 노출 제약이 안 맞음 ({오차:.1e})"
        줄[연월] = [*b, len(g)]
    out = pd.DataFrame.from_dict(줄, orient="index", columns=[*노출, "종목수"]).sort_index()
    out.index = 연월_이동(out.index, 1)
    out.index.name = "수익률월"
    return out


def 요약(b: pd.Series) -> dict:
    b = b.dropna()
    return {"b": b.mean(), "t": 뉴이웨스트_t(b), "개월": len(b)}


def 월별IC(df: pd.DataFrame, 열: str) -> pd.Series:
    """스피어만 IC, 동일 무게, 30종목 미만 달 제외 (이전 `지표.py` 월별IC와 같음). 행 = 수익률 월."""
    d = df[["연월", 열, "다음달수익률"]].dropna()
    ic = {}
    for 연월, g in d.groupby("연월"):
        if len(g) >= 최소종목수:
            ic[연월] = g[열].rank().corr(g["다음달수익률"].rank())
    s = pd.Series(ic).sort_index()
    s.index = 연월_이동(s.index, 1)
    return s


# ───────────────────────── 검정표 ─────────────────────────
def 검정표(df: pd.DataFrame, 열들: dict, IC포함=True):
    """열들: {보여줄 이름: df 열}. 반환: 결과표, 단일 월별 b, 순수 월별 b."""
    줄들, 단일모음, 순수모음 = [], {}, {}
    for 이름, 열 in 열들.items():
        단 = 월별b(df, [열], 순수=False)[열]
        순 = 월별b(df, [열], 순수=True)[열]
        단일모음[이름], 순수모음[이름] = 단, 순
        s1, s2 = 요약(단), 요약(순)
        앞, 뒤 = 요약(순[순.index <= 앞끝]), 요약(순[순.index >= 뒤시작])
        줄 = {"이름": 이름,
              "단일_b": s1["b"], "단일_t": s1["t"], "단일_개월": s1["개월"],
              "순수_b": s2["b"], "순수_t": s2["t"], "순수_개월": s2["개월"],
              "통제후변화_b": s2["b"] - s1["b"], "통제후변화_t": s2["t"] - s1["t"],
              "앞절반_b": 앞["b"], "앞절반_t": 앞["t"], "앞절반_개월": 앞["개월"],
              "뒤절반_b": 뒤["b"], "뒤절반_t": 뒤["t"], "뒤절반_개월": 뒤["개월"],
              "경계": "경계" if 경계[0] <= s2["t"] <= 경계[1] else ""}
        if IC포함:
            ic = 월별IC(df, 열)
            줄.update({"IC평균": ic.mean(), "ICIR": ic.mean() / ic.std(), "IC플러스비율": (ic > 0).mean(),
                      "IC부호불일치": "불일치" if np.sign(ic.mean()) != np.sign(s2["b"]) else ""})
        줄들.append(줄)
    return pd.DataFrame(줄들).set_index("이름"), pd.DataFrame(단일모음), pd.DataFrame(순수모음)


def KIFRS표(순수b: pd.DataFrame) -> pd.DataFrame:
    줄 = []
    for 테마 in 재무테마:
        b = 순수b[테마]
        전, 후 = 요약(b[b.index <= KIFRS전끝]), 요약(b[b.index >= KIFRS후시작])
        줄.append({"테마": 테마, "전_b": 전["b"], "전_t": 전["t"], "전_개월": 전["개월"],
                   "후_b": 후["b"], "후_t": 후["t"], "후_개월": 후["개월"], "용도": "보고용 — 선택에는 쓰지 않음"})
    return pd.DataFrame(줄).set_index("테마")


# ───────────────────────── 겹침 ─────────────────────────
def 켄달타우표(df: pd.DataFrame) -> pd.DataFrame:
    """매달 두 테마 값이 모두 있는 종목의 켄달 타우 → 월평균 (보고용)."""
    표 = pd.DataFrame(np.eye(len(테마들)), index=테마들, columns=테마들)
    for a, b in itertools.combinations(테마들, 2):
        값 = []
        for _, g in df[["연월", a, b]].dropna().groupby("연월"):
            if len(g) >= 최소종목수:
                값.append(kendalltau(g[a], g[b]).statistic)
        표.loc[a, b] = 표.loc[b, a] = np.mean(값)
    return 표


def 함께회귀(df: pd.DataFrame, 테마목: list) -> pd.DataFrame:
    """여러 테마를 함께 넣은 순수 회귀 (빈칸 = 0, 점수 2001-01부터). 반환: 테마별 b·t·개월."""
    d = df[df["연월"] >= 함께회귀시작]
    b = 월별b(d, 테마목, 순수=True, 빈칸0=True)
    return pd.DataFrame({테마: 요약(b[테마]) for 테마 in 테마목}).T


# ───────────────────────── 선택 ─────────────────────────
def 탈락사유(r) -> str:
    사유 = []
    if not r["순수_b"] > 0:
        사유.append("b ≤ 0")
    if not r["순수_t"] >= 자격t:
        사유.append("t < 2")
    if not r["앞절반_b"] > 0:
        사유.append("앞 절반 b ≤ 0")
    if not r["뒤절반_b"] > 0:
        사유.append("뒤 절반 b ≤ 0")
    return ", ".join(사유)


def 선택(df: pd.DataFrame, 표1: pd.DataFrame, 상관: pd.DataFrame):
    판정 = 표1[["순수_b", "순수_t", "앞절반_b", "뒤절반_b", "경계"]].copy()
    판정["사유"] = 판정.apply(탈락사유, axis=1)
    판정["판정"] = np.where(판정["사유"] == "", "자격 통과", "탈락")

    # 3단계: 3개 미만이면 채우기 (1순위: t만 미달 / 2순위: 한 절반 마이너스, 각 순위 안은 t 높은 순, b ≤ 0은 안 채움)
    통과 = list(판정.index[판정["판정"] == "자격 통과"])
    양수 = 판정["순수_b"] > 0
    두절반 = (판정["앞절반_b"] > 0) & (판정["뒤절반_b"] > 0)
    한절반 = (판정["앞절반_b"] > 0) ^ (판정["뒤절반_b"] > 0)
    순위들 = [("채움(1순위)", 양수 & 두절반 & (판정["순수_t"] < 자격t)), ("채움(2순위)", 양수 & 한절반)]
    for 이름, 조건 in 순위들:
        for 테마 in 판정[조건 & (판정["판정"] == "탈락")].sort_values("순수_t", ascending=False).index:
            if len(통과) >= 최소선택:
                break
            판정.loc[테마, "판정"] = 이름
            통과.append(테마)

    # 겹침 규칙 A: 상관 ≥ 0.7인 쌍 → 둘을 함께 넣은 회귀에서 t가 낮은 쪽 제외 (상관 높은 쌍부터)
    단계 = []
    남음 = list(통과)
    판정["겹침"] = np.where(판정.index.isin(통과), "남음", "")
    쌍들 = sorted([(a, b, 상관.loc[a, b]) for a, b in itertools.combinations(통과, 2) if 상관.loc[a, b] >= 겹침상관],
                key=lambda x: -x[2])
    for a, b, r in 쌍들:
        if a not in 남음 or b not in 남음:
            continue
        결과쌍 = 함께회귀(df, [a, b])
        뺄 = a if 결과쌍.loc[a, "t"] < 결과쌍.loc[b, "t"] else b
        for 테마 in (a, b):
            단계.append({"단계": f"규칙A: {a}–{b} (상관 {r:.2f})", "테마": 테마, "b": 결과쌍.loc[테마, "b"],
                       "t": 결과쌍.loc[테마, "t"], "개월": 결과쌍.loc[테마, "개월"], "조치": "제외" if 테마 == 뺄 else ""})
        남음.remove(뺄)
        판정.loc[뺄, "겹침"] = f"규칙A 제외 ({a}–{b} 상관 {r:.2f})"

    # 겹침 규칙 B: 모두 함께 넣은 회귀에서 b ≤ 0 → 가장 낮은 것 하나씩 빼고 다시
    회차 = 0
    while 남음:
        회차 += 1
        결과함께 = 함께회귀(df, 남음)
        뺄 = 결과함께["b"].idxmin() if 결과함께["b"].min() <= 0 else None
        for 테마 in 남음:
            단계.append({"단계": f"규칙B {회차}회차 ({len(남음)}개 함께)", "테마": 테마, "b": 결과함께.loc[테마, "b"],
                       "t": 결과함께.loc[테마, "t"], "개월": 결과함께.loc[테마, "개월"], "조치": "제외" if 테마 == 뺄 else ""})
        if 뺄 is None:
            break
        남음.remove(뺄)
        판정.loc[뺄, "겹침"] = f"규칙B 제외 ({회차}회차 b ≤ 0)"

    판정["최종"] = np.where(판정.index.isin(남음), "선택", "")
    return 판정, pd.DataFrame(단계), 남음


# ───────────────────────── 그림 ─────────────────────────
def 그림들(표1: pd.DataFrame, 순수b: pd.DataFrame, 상관: pd.DataFrame):
    plt = 한글_그림설정()

    x = np.arange(len(테마들))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.2, 표1.loc[테마들, "단일_t"], 0.4, label="단일 (통제 없음)", color="#9DB9D9")
    ax.bar(x + 0.2, 표1.loc[테마들, "순수_t"], 0.4, label="순수 (업종·사이즈·베타·코스닥 통제)", color="#004C86")
    ax.axhline(자격t, color="red", ls="--", lw=1, label="t = 2 (자격 기준)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, 테마들)
    ax.set_ylabel("Newey-West t")
    ax.set_title("테마별 t값: 단일 vs 순수 (IS 2000-07 ~ 2015-12)")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(출력 / "그림1_단일vs순수_t.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for 테마 in 테마들:
        s = 순수b[테마].dropna().cumsum()
        ax.plot(pd.to_datetime(s.index, format="%Y-%m"), s.values, label=테마)
    ax.axvline(pd.Timestamp(뒤시작), color="gray", ls=":", lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("누적 b (%, 단순 합)")
    ax.set_title("순수 테마 수익률 누적 (노출 1 표준편차짜리 포트폴리오, 점선 = 절반 경계 2008-01)")
    ax.legend(ncol=4, fontsize=9); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(출력 / "그림2_순수b_누적.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(상관.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(테마들)), 테마들, rotation=45, ha="right"); ax.set_yticks(range(len(테마들)), 테마들)
    for i in range(len(테마들)):
        for j in range(len(테마들)):
            ax.text(j, i, f"{상관.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(상관.values[i, j]) > 0.6 else "black")
    ax.set_title("순수 테마 월별 수익률 상관 (IS)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(출력 / "그림3_수익률상관.png", dpi=150); plt.close(fig)


# ───────────────────────── 실행 ─────────────────────────
def main():
    출력.mkdir(parents=True, exist_ok=True)
    df = 기본표()

    # 검정 전체: 테마 8개(판정용) + 지표 14개(보고용)
    표1, 단일b, 순수b = 검정표(df, {t: t for t in 테마들})
    로그("테마 8개 검정 완료")
    assert 순수b.index.max() == IS끝 and 순수b.index.min() == 표본시작, "수익률 월 범위가 다름"
    assert 순수b["가치"].notna().sum() == 186, "가치 테마 개월 수가 186이 아님"
    표2, _, _ = 검정표(df, 지표열)
    표2.insert(0, "테마", [th for _, _, th in 지표목록])
    로그("지표 14개 검정 완료 (보고용)")
    표3 = KIFRS표(순수b)

    # 검정 시장별 (보고용, 선택에는 쓰지 않음)
    시장표 = []
    for 이름, 코드 in [("코스피", "KS"), ("코스닥", "KQ")]:
        t, _, _ = 검정표(df[df[시장] == 코드], {th: th for th in 테마들}, IC포함=False)
        t.insert(0, "시장", 이름)
        시장표.append(t)
    표7 = pd.concat(시장표)
    표7["용도"] = "보고용 — 선택에는 쓰지 않음"
    로그("시장별 검정 완료 (보고용)")

    # 겹침
    상관 = 순수b[테마들].corr(min_periods=24)
    타우 = 켄달타우표(df)
    로그("상관·켄달 타우 완료")

    # 선택 (+ 겹침 규칙 A·B)
    표6, 표5, 최종 = 선택(df, 표1, 상관)
    로그("선택 완료")

    # 저장
    소수 = {"float_format": "%.4f", "encoding": "utf-8-sig"}
    표1.to_csv(출력 / "표1_테마검정.csv", **소수)
    표2.to_csv(출력 / "표2_지표검정.csv", **소수)
    표3.to_csv(출력 / "표3_KIFRS.csv", **소수)
    상관.to_csv(출력 / "표4_수익률상관.csv", **소수)
    타우.to_csv(출력 / "표4b_켄달타우.csv", **소수)
    표5.to_csv(출력 / "표5_함께회귀.csv", index=False, **소수)
    표6.to_csv(출력 / "표6_최종판정.csv", **소수)
    표7.to_csv(출력 / "표7_시장별검정.csv", **소수)
    월별 = pd.concat([단일b.add_prefix("단일_"), 순수b.add_prefix("순수_")], axis=1).reset_index()
    월별.to_parquet(출력 / "월별_b.parquet", index=False)
    그림들(표1, 순수b, 상관)
    로그(f"저장: {출력}")

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("\n[표1] 테마 검정 (b = 노출 1 표준편차당 다음 달 수익률 %, t = Newey-West)")
        print(표1[["단일_b", "단일_t", "순수_b", "순수_t", "순수_개월", "앞절반_b", "뒤절반_b", "IC평균", "ICIR",
                  "경계", "IC부호불일치"]].to_string())
        print("\n[표4] 순수 b 상관"); print(상관.to_string())
        print("\n[표5] 함께 넣은 회귀 단계"); print(표5.to_string(index=False) if len(표5) else "(없음)")
        print("\n[표6] 최종 판정"); print(표6.to_string())
        print(f"\n▶ 멀티팩터 조합: {최종} ({len(최종)}개)")


if __name__ == "__main__":
    main()
