"""
멀티팩터 (문서/3_멀티팩터.md 11~15절): 5개 테마로 멀티팩터 포트폴리오를 만들고 IS에서 백테스트.

  기본판 (통제 없음, 2×3 VW):      SC = 종합 점수로 2×3 / PC = 테마 2×3 5개를 1/5씩
  통제판 (노출 목표):               SC = 종합 점수 노출 1 / PC = 테마 노출 목표 5개를 1/5씩 (= 순수 회귀 포트폴리오)
  백테스트 (IS만): 비용 차감 후 성적표(주 지표 = 비용 차감 후 샤프), 비용 0·2배, 손익분기 대차 비용, 진단

결정은 `문서/3_멀티팩터.md` (2026-11-30, 결과 보기 전). 팩터 타이밍으로 가져가는 것 = 통제판 SC·PC.
기간: 구성 2000-06 ~ 2015-11 → 수익 ~2015-12. 네 포트폴리오는 같은 달로 비교 — 5개 테마 포트폴리오가 모두 있는 달부터
(애널리스트 점수 2000-09~ → 수익 2000-10~).

실행: python 코드/한국_멀티팩터.py   →  결과/한국_멀티팩터/, 가공데이터/한국/멀티팩터/
"""
import time

import numpy as np
import pandas as pd

import 한국_포트폴리오 as P
from 한국_공통 import IS끝, 결과, 성적표, 시가총액, 시장, 시장모형, 연월_이동, 표_불러오기, 한국데이터, 한글_그림설정

테마들 = ["가치", "수익성", "이익의질", "저변동성", "애널리스트"]   # 선택 결과 (결과/한국_선별/표6_최종판정.csv)
점수끝 = 연월_이동([IS끝], -1)[0]
출력 = 결과 / "한국_멀티팩터"
저장 = 한국데이터 / "멀티팩터"
시장들 = [("전체", None), ("코스피", "KS"), ("코스닥", "KQ")]
본편 = ["SC_기본", "PC_기본", "SC_통제", "PC_통제"]


def 로그(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}초] {msg}", flush=True)


def 선택결과_확인():
    표6 = pd.read_csv(결과 / "한국_선별" / "표6_최종판정.csv", index_col=0, encoding="utf-8-sig")
    선택 = list(표6.index[표6["최종"] == "선택"])
    assert 선택 == 테마들, f"선택 결과와 다름: {선택}"


def 시장수익(d: pd.DataFrame) -> pd.Series:
    """분석 대상 전체 시총가중 (이전 연구의 market_return과 같은 생각: 구성 월 시총으로 다음 달 수익 가중)."""
    s = (d[시가총액] * d["다음달수익률"]).groupby(d["연월"]).sum() / d[시가총액].groupby(d["연월"]).sum()
    s.index = 연월_이동(s.index, 1)
    return s


def 한시장(d: pd.DataFrame, 이름: str, 무위험: pd.Series):
    # 포트폴리오 비중
    비중, 상한기록 = {}, {}
    for k in 테마들:
        비중[f"기본_{k}"] = P.이삼_비중(d, k)
        비중[f"통제_{k}"], 상한기록[f"통제_{k}"] = P.노출목표_비중(d, k)
    d = d.assign(종합=P.종합점수(d, 테마들))
    비중["SC_기본"] = P.이삼_비중(d, "종합")
    비중["SC_통제"], 상한기록["SC_통제"] = P.노출목표_비중(d, "종합")
    로그(f"{이름}: 테마·SC 비중 완료")

    # 같은 달로 맞추기: 5개 테마 포트폴리오가 모두 있는 달부터
    시작 = max(w["연월"].min() for k, w in 비중.items() if k[:2] in ("기본", "통제"))
    비중 = {k: w[w["연월"] >= 시작].reset_index(drop=True) for k, w in 비중.items()}
    상한기록 = {k: v[v.index >= 시작] for k, v in 상한기록.items()}
    상쇄 = {}
    비중["PC_기본"], 상쇄["PC_기본"] = P.PC_합치기({k: 비중[f"기본_{k}"] for k in 테마들})
    비중["PC_통제"], 상쇄["PC_통제"] = P.PC_합치기({k: 비중[f"통제_{k}"] for k in 테마들})

    # 수익·회전·비용
    rt = {k: P.수익_회전(w, d) for k, w in 비중.items()}
    월들 = rt["SC_기본"].index
    for k, r in rt.items():
        assert r.index.equals(월들), f"{이름} {k}: 수익 월이 다름"
    assert 월들.max() == IS끝, "IS 끝이 아님"
    for 판 in ("기본", "통제"):   # PC 비용 전 수익 = 테마 수익의 1/5 합
        합 = sum(rt[f"{판}_{k}"]["수익_%"] for k in 테마들) / len(테마들)
        assert np.allclose(합, rt[f"PC_{판}"]["수익_%"], atol=1e-8), f"PC_{판} 수익 합이 안 맞음"

    시장초과 = 시장수익(d).reindex(월들) - 무위험.reindex(월들)
    줄들, 진단줄, 노출줄 = [], [], []
    월별 = {}
    for k, r in rt.items():
        순 = P.비용차감(r, 1.0)
        월별[k] = pd.DataFrame({"비용전_%": r["수익_%"], "비용후_%": 순, "회전율": r["회전율"], "매도분": r["매도분"]})
        성 = 성적표(순)
        줄 = {"시장": 이름, "포트폴리오": k, **성.to_dict(), **시장모형(순, 시장초과).to_dict(),
              "샤프_비용전": 성적표(r["수익_%"])["샤프"], "샤프_비용2배": 성적표(P.비용차감(r, 2.0))["샤프"],
              "월회전율_%": r["회전율"].mean() * 100, "월비용_%": (r["수익_%"] - 순).mean(),
              "숏총액": r["숏총액"].mean()}
        줄["손익분기대차_연%"] = 성["연수익률_%"] / 줄["숏총액"]
        줄들.append(줄)

        유 = P.유효종목수(비중[k]).mean()
        진 = {"시장": 이름, "포트폴리오": k, "월회전율_%": 줄["월회전율_%"], "유효종목_롱": 유["롱"], "유효종목_숏": 유["숏"],
              "종목수": 비중[k].groupby("연월").size().mean()}
        if k in 상쇄:
            진["상쇄비율_%"] = 상쇄[k]["상쇄비율"].mean() * 100
        if k in 상한기록:
            h = 상한기록[k]
            진.update({"상한걸린달_%": (h["상한종목수"] > 0).mean() * 100, "상한종목수_최대": h["상한종목수"].max(),
                      "최대비중_%": h["최대비중"].max() * 100})
        진단줄.append(진)
        노 = P.노출진단(비중[k], d, 테마들).mean()
        노출줄.append({"시장": 이름, "포트폴리오": k, **노.to_dict()})

    # PC 테마별 위험 기여도: aₖ·Cov(fₖ, PC) ÷ Var(PC) (비용 전)
    위험 = []
    for 판 in ("기본", "통제"):
        pc = rt[f"PC_{판}"]["수익_%"]
        for k in 테마들:
            f = rt[f"{판}_{k}"]["수익_%"]
            위험.append({"시장": 이름, "포트폴리오": f"PC_{판}", "테마": k,
                       "위험기여_%": (1 / len(테마들)) * f.cov(pc) / pc.var() * 100, "테마변동성_연%": f.std() * np.sqrt(12)})

    로그(f"{이름}: 성과·진단 완료 (수익 {월들.min()} ~ {월들.max()}, {len(월들)}개월)")
    return (pd.DataFrame(줄들), pd.DataFrame(진단줄), pd.DataFrame(노출줄), pd.DataFrame(위험), 월별, 비중, 상한기록, rt)


def 순수b_대조(rt, 상한기록, d):
    """PC 통제판 테마 포트폴리오 = 순수 회귀 포트폴리오: 상한이 안 걸리고 수익 빈칸 종목이 없는 달은 수익 × (1/노출값) = 순수 b."""
    삼 = pd.read_parquet(결과 / "한국_선별" / "월별_b.parquet").set_index("수익률월")
    빈칸달 = set(연월_이동(d.loc[d["수익빈칸"], "연월"].unique(), 1))
    줄 = []
    for k in 테마들:
        h = 상한기록[f"통제_{k}"].copy()
        h.index = 연월_이동(h.index, 1)
        r = rt[f"통제_{k}"]["수익_%"]
        복원 = r / h["노출값"].reindex(r.index)
        대상 = h.index[(h["상한종목수"] == 0) & ~h.index.isin(빈칸달)]
        차 = (복원.reindex(대상) - 삼[f"순수_{k}"].reindex(대상)).abs()
        줄.append({"테마": k, "비교달": len(대상), "최대차이": 차.max(), "상관(전체 달)": 복원.corr(삼[f"순수_{k}"].reindex(r.index))})
        assert 차.max() < 1e-6, f"{k}: 순수 b와 다름 (최대 {차.max():.2e})"
    return pd.DataFrame(줄).set_index("테마")


def 그림들(표1, 표3, 월별전체):
    plt = 한글_그림설정()
    색 = {"SC_기본": "#9DB9D9", "PC_기본": "#F4B183", "SC_통제": "#004C86", "PC_통제": "#C55A11"}

    fig, ax = plt.subplots(figsize=(10, 5))
    for k in 본편:
        s = 월별전체[k]["비용후_%"]
        w = (1 + s / 100).cumprod()
        ax.plot(pd.to_datetime(w.index, format="%Y-%m"), w.values, color=색[k], lw=2 if "통제" in k else 1.3, label=k)
    ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("멀티팩터 누적 수익 (전체, IS, 비용 차감 후, 1원 투자, 로그 눈금)")
    fig.tight_layout(); fig.savefig(출력 / "그림1_누적수익_전체.png", dpi=150); plt.close(fig)

    t = 표3[(표3["시장"] == "전체") & 표3["포트폴리오"].isin(본편)].set_index("포트폴리오").loc[본편]
    x = np.arange(len(테마들))
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, k in enumerate(본편):
        ax.bar(x + (i - 1.5) * 0.2, t.loc[k, 테마들], 0.2, color=색[k], label=k)
    ax.set_xticks(x, 테마들); ax.axhline(0, color="k", lw=.8); ax.grid(alpha=.3, axis="y"); ax.legend()
    ax.set_ylabel("테마 노출 Σwz (월평균)")
    ax.set_title("포트폴리오의 실제 테마 노출 (전체, IS)")
    fig.tight_layout(); fig.savefig(출력 / "그림2_테마노출.png", dpi=150); plt.close(fig)

    s = 표1[표1["포트폴리오"].isin(본편)].pivot(index="포트폴리오", columns="시장", values="샤프").loc[본편, ["전체", "코스피", "코스닥"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(3)
    for i, k in enumerate(본편):
        ax.bar(x + (i - 1.5) * 0.2, s.loc[k].values, 0.2, color=색[k], label=k)
    ax.set_xticks(x, s.columns); ax.axhline(0, color="k", lw=.8); ax.grid(alpha=.3, axis="y"); ax.legend()
    ax.set_ylabel("샤프 (비용 차감 후)")
    ax.set_title("시장별 샤프 (IS, 비용 차감 후)")
    fig.tight_layout(); fig.savefig(출력 / "그림3_시장별샤프.png", dpi=150); plt.close(fig)


def main():
    출력.mkdir(parents=True, exist_ok=True)
    저장.mkdir(parents=True, exist_ok=True)
    선택결과_확인()
    df = P.기본자료(테마들, 점수끝)
    로그(f"기본자료: {len(df):,}줄, 다음 달 수익 빈칸 {int(df['수익빈칸'].sum())}건 (0으로 처리)")
    무위험 = 표_불러오기("시장시계열", ["연월", "무위험수익률_월_%"]).set_index("연월")["무위험수익률_월_%"]

    모음 = {이름: 한시장(df if 코드 is None else df[df[시장] == 코드].reset_index(drop=True), 이름, 무위험)
           for 이름, 코드 in 시장들}
    대조 = 순수b_대조(모음["전체"][7], 모음["전체"][6], df)
    로그("순수 b 대조 통과 (PC 통제판 테마 포트폴리오 = 순수 회귀 포트폴리오)")

    표1 = pd.concat([v[0] for v in 모음.values()], ignore_index=True)
    표2 = pd.concat([v[1] for v in 모음.values()], ignore_index=True)
    표3 = pd.concat([v[2] for v in 모음.values()], ignore_index=True)
    표5 = pd.concat([v[3] for v in 모음.values()], ignore_index=True)
    소수 = {"float_format": "%.4f", "encoding": "utf-8-sig", "index": False}
    표1.to_csv(출력 / "표1_성과.csv", **소수)
    표2.to_csv(출력 / "표2_진단.csv", **소수)
    표3[["시장", "포트폴리오", *테마들]].to_csv(출력 / "표3_테마노출.csv", **소수)
    표3[["시장", "포트폴리오", "사이즈", "베타", "코스닥", "업종_최대"]].to_csv(출력 / "표4_통제노출.csv", **소수)
    표5.to_csv(출력 / "표5_위험기여.csv", **소수)
    대조.to_csv(출력 / "표6_순수b대조.csv", float_format="%.2e", encoding="utf-8-sig")

    월별 = pd.concat([w.assign(시장=s, 포트폴리오=k).reset_index() for s, v in 모음.items() for k, w in v[4].items()])
    월별.to_parquet(저장 / "월별수익_IS.parquet", index=False)
    비중 = pd.concat([w.assign(시장=s, 포트폴리오=k) for s, v in 모음.items() for k, w in v[5].items()])
    비중[["시장", "포트폴리오"]] = 비중[["시장", "포트폴리오"]].astype("category")
    비중.to_parquet(저장 / "비중_IS.parquet", index=False)
    그림들(표1, 표3, 모음["전체"][4])
    로그(f"저장: {출력}, {저장}")

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.2f}".format):
        열 = ["시장", "포트폴리오", "개월수", "연수익률_%", "연변동성_%", "샤프", "샤프_비용전", "샤프_비용2배", "NW_t", "MDD_%",
             "칼마", "시장베타", "월회전율_%", "월비용_%", "손익분기대차_연%"]
        print("\n[표1] 성과 (비용 차감 후, 주 지표 = 샤프)")
        print(표1[표1["포트폴리오"].isin(본편)][열].to_string(index=False))
        print("\n[참고] 테마 포트폴리오 (전체)")
        print(표1[(표1["시장"] == "전체") & ~표1["포트폴리오"].isin(본편)][열].to_string(index=False))
        print("\n[표2] 진단"); print(표2[표2["포트폴리오"].isin(본편)].to_string(index=False))
        print("\n[표3·4] 노출 (전체)"); print(표3[(표3["시장"] == "전체") & 표3["포트폴리오"].isin(본편)].to_string(index=False))
        print("\n[표5] PC 위험 기여도 (전체)"); print(표5[표5["시장"] == "전체"].to_string(index=False))
        print("\n[표6] 순수 b 대조"); print(대조.to_string())


if __name__ == "__main__":
    main()
