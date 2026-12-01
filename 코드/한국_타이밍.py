"""
팩터 타이밍 (문서/4_팩터타이밍.md 16~21절): Static vs Factor Momentum vs FM + Factor Risk — SC·PC × 3 (2 × 3), OOS 2016-01 ~ 2026-09.

결정은 `문서/4_팩터타이밍.md` (2026-11-30, OOS 보기 전).
  대상: 통제판 (테마 포트폴리오 5개 = 순수 회귀 포트폴리오, SC = 종합 점수 노출 1)
  Static   aₖ = 1/5 (멀티팩터 통제판 그대로)
  FM       aₖ ∝ 1 + sₖ/2, sₖ = clip(최근 12개월 수익 ÷ 10년 연 변동성, ±2)  (B 기울이기, 합 1)
  FM위험   공매도 없는 샤프 최대, μₖ ∝ σₖ(1 + sₖ/2), Σ̂ = 36개월·대각 50% 축소  (합 1)
  보고용   위험만(μₖ ∝ σₖ, SC·PC), 원논문 A(aₖ = sₖ/5, PC만)
  PC: 테마 포트폴리오에 aₖ(t) 배분 / SC: 종합 점수 가중치 = aₖ(t) → 노출 목표
  신호는 SC·PC 같은 것 = 그 시장의 테마 포트폴리오 비용 전 수익 (t월 말 배분엔 t월까지 실현된 수익만)

실행: python 코드/한국_타이밍.py   →  결과/한국_타이밍/, 가공데이터/한국/멀티팩터/
"""
import time

import numpy as np
import pandas as pd

import 한국_포트폴리오 as P
from 한국_공통 import IS끝, OOS시작, 결과, 성적표, 시장, 시장모형, 연월_이동, 표본끝, 한국데이터, 한글_그림설정

테마들 = ["가치", "수익성", "이익의질", "저변동성", "애널리스트"]
점수끝 = 연월_이동([표본끝], -1)[0]           # 2026-08 → 수익 2026-09
첫구성 = 연월_이동([OOS시작], -1)[0]          # 2015-12 → 수익 2016-01
코로나 = "2020-01"
출력 = 결과 / "한국_타이밍"
저장 = 한국데이터 / "멀티팩터"
시장들 = [("전체", None), ("코스피", "KS"), ("코스닥", "KQ")]
본편 = ["Static", "FM", "FM위험"]
전략_SC = ["Static", "FM", "FM위험", "위험만"]
전략_PC = ["Static", "FM", "FM위험", "위험만", "원논문"]
구간들 = [("OOS 전체", OOS시작, 표본끝), ("코로나 전", OOS시작, "2019-12"), ("코로나 후", 코로나, 표본끝)]


def 로그(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}초] {msg}", flush=True)


def 한시장(d: pd.DataFrame, 이름: str):
    # 1. 테마 통제 포트폴리오 (전 기간) → 테마 수익(비용 전) = 타이밍 신호의 재료
    테마비중 = {k: P.노출목표_비중(d, k)[0] for k in 테마들}
    테마rt = {k: P.수익_회전(w, d) for k, w in 테마비중.items()}
    테마수익 = pd.DataFrame({k: r["수익_%"] for k, r in 테마rt.items()}).sort_index()
    로그(f"{이름}: 테마 포트폴리오 {테마수익.index.min()} ~ {테마수익.index.max()}")

    # 2. 구성 월마다 배분
    구성월들 = [m for m in sorted(d["연월"].unique()) if m >= 첫구성]
    배분, 신호 = P.타이밍_배분표(테마수익, 구성월들)

    # 3. 전략 포트폴리오 (OOS 구성 월만)
    oos = d[d["연월"] >= 첫구성].reset_index(drop=True)
    테마oos = {k: w[w["연월"] >= 첫구성].reset_index(drop=True) for k, w in 테마비중.items()}
    비중, 상한 = {}, {}
    for s in 전략_PC:
        비중[f"PC_{s}"], _ = P.PC_합치기(테마oos, 배분[s])
    for s in 전략_SC:
        점수 = oos.assign(종합=P.종합점수(oos, 테마들, 배분[s]))
        비중[f"SC_{s}"], 상한[f"SC_{s}"] = P.노출목표_비중(점수, "종합")
    로그(f"{이름}: 전략 비중 완료")

    rt = {k: P.수익_회전(w, oos) for k, w in 비중.items()}
    월들 = rt["PC_Static"].index
    for k, r in rt.items():
        assert r.index.equals(월들) and 월들.min() == OOS시작 and 월들.max() == 표본끝, f"{k}: 수익 월이 다름"
    합 = 테마수익.loc[월들, 테마들].mean(axis=1)
    assert np.allclose(합, rt["PC_Static"]["수익_%"], atol=1e-8), "PC Static 수익 ≠ 테마 수익 1/5 합"

    순 = {k: P.비용차감(r) for k, r in rt.items()}
    줄들 = []
    for k, r in rt.items():
        기준 = 순["SC_Static" if k.startswith("SC") else "PC_Static"]
        for 구간, a, b in 구간들:
            m = (순[k].index >= a) & (순[k].index <= b)
            성 = 성적표(순[k][m])
            알 = 시장모형(순[k][m], 기준[m]) if not k.endswith("Static") else pd.Series(dtype=float)
            줄들.append({"시장": 이름, "전략": k, "구간": 구간, **성.to_dict(),
                       "샤프_비용전": 성적표(r["수익_%"][m])["샤프"], "월회전율_%": r["회전율"][m].mean() * 100,
                       "월비용_%": (r["수익_%"][m] - 순[k][m]).mean(),
                       "Static대비_알파_월%": 알.get("알파_월%", np.nan), "Static대비_알파_t": 알.get("알파_t", np.nan),
                       "Static대비_베타": 알.get("시장베타", np.nan)})

    배분줄 = []
    for s in 전략_PC:
        a = 배분[s]
        배분줄.append({"시장": 이름, "전략": s, **a.mean().add_prefix("평균_").to_dict(),
                     **a.min().add_prefix("최소_").to_dict(), **a.max().add_prefix("최대_").to_dict(),
                     "배분변화_월": a.diff().abs().sum(axis=1).mean()})
    신호줄 = {"시장": 이름, **(신호 > 0).mean().add_prefix("신호플러스비율_").to_dict()}

    노출줄 = []
    for s in 전략_SC:
        노 = P.노출진단(비중[f"SC_{s}"], oos, 테마들).mean()
        노출줄.append({"시장": 이름, "전략": f"SC_{s}", **노[테마들].to_dict(), "점수가중치_평균": str(배분[s].mean().round(3).to_dict())})
    for s in 전략_PC:
        노 = P.노출진단(비중[f"PC_{s}"], oos, 테마들).mean()
        노출줄.append({"시장": 이름, "전략": f"PC_{s}", **노[테마들].to_dict()})
    상한줄 = [{"시장": 이름, "전략": k, "상한걸린달_%": (h["상한종목수"] > 0).mean() * 100, "최대비중_%": h["최대비중"].max() * 100}
             for k, h in 상한.items()]
    로그(f"{이름}: 성과 완료")
    return dict(성과=pd.DataFrame(줄들), 배분=pd.DataFrame(배분줄), 신호=신호줄, 노출=pd.DataFrame(노출줄),
                상한=pd.DataFrame(상한줄), 순=순, rt=rt, 배분표=배분, 테마수익=테마수익)


def IS_연속성_확인(테마수익: pd.DataFrame):
    """같은 코드로 이어가는지: 테마 포트폴리오의 IS 수익이 멀티팩터 단계 결과(통제판, 전체)와 같아야 함."""
    사 = pd.read_parquet(저장 / "월별수익_IS.parquet")
    사 = 사[(사["시장"] == "전체")]
    for k in 테마들:
        a = 사[사["포트폴리오"] == f"통제_{k}"].set_index("수익률월")["비용전_%"]
        b = 테마수익[k].reindex(a.index)
        assert np.allclose(a.values, b.values, atol=1e-8), f"{k}: 멀티팩터 단계 IS 수익과 다름"


def 그림들(모음):
    plt = 한글_그림설정()
    색 = {"Static": "#7F7F7F", "FM": "#C55A11", "FM위험": "#004C86"}
    전 = 모음["전체"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, 결합 in zip(axes, ["SC", "PC"]):
        for s in 본편:
            r = 전["순"][f"{결합}_{s}"]
            w = (1 + r / 100).cumprod()
            ax.plot(pd.to_datetime(w.index, format="%Y-%m"), w.values, color=색[s], lw=2 if s != "Static" else 1.5, label=s)
        ax.axvline(pd.Timestamp(코로나), color="gray", ls=":", lw=1)
        ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend(); ax.set_title(f"{결합} (전체, 비용 차감 후)")
    fig.suptitle("OOS 누적 수익 2016-01 ~ 2026-09 (점선 = 2020-01)")
    fig.tight_layout(); fig.savefig(출력 / "그림1_OOS누적_전체.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, s in zip(axes, ["FM", "FM위험"]):
        a = 전["배분표"][s]
        ax.stackplot(pd.to_datetime(a.index, format="%Y-%m"), a.T.values, labels=a.columns)
        ax.set_ylim(0, 1); ax.set_title(f"PC {s} 테마 배분 (전체)"); ax.grid(alpha=.3)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout(); fig.savefig(출력 / "그림2_배분_전체.png", dpi=150); plt.close(fig)

    표 = pd.concat([v["성과"] for v in 모음.values()])
    표 = 표[(표["구간"] == "OOS 전체")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, 결합 in zip(axes, ["SC", "PC"]):
        x = np.arange(3)
        for i, s in enumerate(본편):
            v = 표[표["전략"] == f"{결합}_{s}"].set_index("시장").loc[["전체", "코스피", "코스닥"], "샤프"]
            ax.bar(x + (i - 1) * 0.27, v.values, 0.27, color=색[s], label=s)
        ax.set_xticks(x, ["전체", "코스피", "코스닥"]); ax.axhline(0, color="k", lw=.8); ax.grid(alpha=.3, axis="y")
        ax.set_title(f"{결합}: OOS 샤프 (비용 차감 후)"); ax.legend()
    fig.tight_layout(); fig.savefig(출력 / "그림3_시장별샤프.png", dpi=150); plt.close(fig)


def main():
    출력.mkdir(parents=True, exist_ok=True)
    df = P.기본자료(테마들, 점수끝)
    로그(f"기본자료: {len(df):,}줄, 점수 {df['연월'].min()} ~ {df['연월'].max()}, 수익 빈칸 {int(df['수익빈칸'].sum())}건")
    모음 = {}
    for 이름, 코드 in 시장들:
        모음[이름] = 한시장(df if 코드 is None else df[df[시장] == 코드].reset_index(drop=True), 이름)
        if 이름 == "전체":
            IS_연속성_확인(모음[이름]["테마수익"])
            로그("IS 연속성 확인 통과 (테마 포트폴리오 IS 수익 = 멀티팩터 단계)")

    표1 = pd.concat([v["성과"] for v in 모음.values()], ignore_index=True)
    표3 = pd.concat([v["배분"] for v in 모음.values()], ignore_index=True)
    신호표 = pd.DataFrame([v["신호"] for v in 모음.values()])
    표4 = pd.concat([v["노출"] for v in 모음.values()], ignore_index=True)
    상한표 = pd.concat([v["상한"] for v in 모음.values()], ignore_index=True)
    소수 = {"float_format": "%.4f", "encoding": "utf-8-sig", "index": False}
    표1.to_csv(출력 / "표1_성과.csv", **소수)
    표1[표1["전략"].str.split("_").str[1] != "Static"][["시장", "전략", "구간", "Static대비_알파_월%", "Static대비_알파_t",
                                                     "Static대비_베타"]].to_csv(출력 / "표2_Static대비알파.csv", **소수)
    표3.to_csv(출력 / "표3_배분.csv", **소수)
    신호표.to_csv(출력 / "표3b_신호플러스비율.csv", **소수)
    표4.to_csv(출력 / "표4_테마노출.csv", **소수)
    상한표.to_csv(출력 / "표5_상한.csv", **소수)
    월별 = pd.concat([pd.DataFrame({"비용전_%": v["rt"][k]["수익_%"], "비용후_%": v["순"][k], "회전율": v["rt"][k]["회전율"]})
                    .assign(시장=s, 전략=k).reset_index() for s, v in 모음.items() for k in v["rt"]])
    월별.to_parquet(저장 / "월별수익_OOS.parquet", index=False)
    배분저장 = pd.concat([a.assign(시장=s, 전략=k).rename_axis("구성월").reset_index()
                      for s, v in 모음.items() for k, a in v["배분표"].items()])
    배분저장.to_parquet(저장 / "배분_OOS.parquet", index=False)
    그림들(모음)
    로그(f"저장: {출력}")

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.2f}".format):
        열 = ["시장", "전략", "구간", "샤프", "샤프_비용전", "연수익률_%", "연변동성_%", "MDD_%", "칼마", "월회전율_%",
             "Static대비_알파_월%", "Static대비_알파_t"]
        print("\n[표1] OOS 성과 (비용 차감 후, 주 지표 = 샤프)")
        print(표1[열].to_string(index=False))
        print("\n[표3] 평균 배분"); print(표3.to_string(index=False))
        print("\n[신호 플러스 비율]"); print(신호표.to_string(index=False))
        print("\n[표4] 테마 노출 (OOS 평균)"); print(표4.drop(columns="점수가중치_평균").to_string(index=False))
        print("\n[표5] SC 상한"); print(상한표.to_string(index=False))


if __name__ == "__main__":
    main()
