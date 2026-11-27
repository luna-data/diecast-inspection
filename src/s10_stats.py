"""S10 통계 정리: 논문에 옮길 숫자를 한 곳에 모은다.
→ outputs/stats_summary.csv  (모델 × 지표: 추정값, 런 단위 부트스트랩 95% 구간)
→ outputs/sign_tests.csv     (분할·배치 단위 승/패와 부호 검정, P(모델 > 런 기준선))
→ outputs/results.md         (보고서 8절과 같은 순서의 결과 정리. 원고에 숫자를 옮길 때 이 파일 기준)

통계 방법 (보고서 S10):
  - 발견율·이득: 모든 분할(또는 배치)의 '찾은 불량 수 합 ÷ 불량 수 합'.
    95% 구간 = 부트스트랩 (N_BOOT회). 묶음은 지표에 따라 다르다 (common.QUANTITIES 설명 참고):
      런 안에서 생기는 이득(런 내 이득, P3, P2) → 런 6개 복원추출 (런이 6개뿐이라 구간이 넓을 수 있음)
      런 구성 자체가 만드는 지표(B 발견율, 전체 이득, 런 간 몫) → P1 분할 30개 복원추출
  - 부호 검정: P1 30개 분할마다, 또는 배치마다 'B > 무작위'인지 승/패를 세고 이항 검정 (동률 제외).
  - P(모델 > 런 기준선): P1 30개 분할에서 모델 AUC가 런 소속 기준선 AUC보다 높은 비율 (Bouthillier et al., 2021).

실행 (S7 다음):
    python src/s10_stats.py
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import common
import config as C

PRED_MODELS = ["LR", "XGB", "TabPFN_v2", "TabPFN_v3.5"]


def sign(diff, label, model, budget, unit):
    diff = np.asarray(diff, dtype=float)
    w, l = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
    t = len(diff) - w - l
    p = binomtest(w, w + l).pvalue if w + l > 0 else np.nan
    return dict(test=label, model=model, budget=budget, unit=unit, wins=w, losses=l, ties=t, n=len(diff), p_sign=p)


def sign_tests(models):
    dec = pd.read_csv(common.out_path("decomposition"))
    sbr = pd.read_csv(common.out_path("selection_by_run"))
    mm = pd.read_csv(common.out_path("model_metrics"))
    rows = []
    for m in models:
        for b in C.BUDGETS:
            d = dec[(dec["model"] == m) & np.isclose(dec["budget"], b)]
            if len(d):
                rows.append(sign(d["recall_Bw"] - d["recall_A"], "P1: 런 내 B > 무작위", m, b, "분할"))
                rows.append(sign(d["recall_B"] - d["recall_A"], "P1: B > 무작위", m, b, "분할"))
                rows.append(sign(d["recall_B"] - d["recall_Ralloc"], "P1: B > 런 순위 배분", m, b, "분할"))
            for proto, name in [("P1", "P3 연속 배치"), ("P2", "P2 새 런 배치")]:
                d = sbr[(sbr["scope"] == "batch") & (sbr["protocol"] == proto) & (sbr["model"] == m)
                        & (sbr["batch_shots"] == C.MAIN_BATCH_SHOTS) & np.isclose(sbr["budget"], b)]
                if d.empty:
                    continue
                g = d.pivot_table(index=["seed", "fold", "batch_id"], columns="strategy", values="found", aggfunc="sum")
                nd = d[d["strategy"] == "A"].groupby(["seed", "fold", "batch_id"])["n_def"].sum()
                g = g[nd.reindex(g.index) > 0]                      # 불량 0개 배치는 제외 (NA)
                rows.append(sign(g["B"] - g["A"], f"{name}: B > 무작위", m, b, "배치"))
                rows.append(sign(g["D2"] - g["B"], f"{name}: D2 > B", m, b, "배치"))
        a = mm[(mm["protocol"] == "P1")].pivot_table(index=["seed", "fold"], columns="model", values="auc")
        if m in a and "RunRate" in a:
            r = sign(a[m] - a["RunRate"], "P1 AUC: 모델 > 런 기준선", m, np.nan, "분할")
            r["P_model_better"] = (a[m] > a["RunRate"]).mean()
            rows.append(r)
    return pd.DataFrame(rows)


def fmt(summ, m, q, pct=True):
    d = summ[(summ["model"] == m) & (summ["quantity"] == q)]
    if d.empty or not np.isfinite(d["estimate"].iloc[0]):
        return "—"
    e, lo, hi = d[["estimate", "ci_low", "ci_high"]].iloc[0]
    k, unit = (100, "") if pct else (1, "")
    s = f"{e * k:.1f}" if pct else f"{e:.3f}"
    if np.isfinite(lo):
        s += f" [{lo * k:.1f}, {hi * k:.1f}]" if pct else f" [{lo:.3f}, {hi:.3f}]"
    return s


def results_md(summ, st, models):
    L = ["# 결과 정리 (자동 생성)", "",
         f"예산 {int(C.MAIN_BUDGET * 100)}%, 연속 배치 {C.MAIN_BATCH_SHOTS}샷 기준. "
         "괄호 = 부트스트랩 95% 구간 (방법은 stats_summary.csv의 ci_method 열). 발견율·이득·몫은 % 단위.", ""]
    rid = common.out_path("run_identification")
    if rid.exists():
        r = pd.read_csv(rid)
        L += ["## 1. 공정값이 런을 드러내는가", "", "| 입력 | 런 맞히기 정확도 | (가장 큰 런 비율) |", "| --- | --- | --- |"]
        L += [f"| {a} | {b * 100:.1f}% | {c * 100:.1f}% |" for a, b, c in r[["variables", "accuracy", "majority_baseline"]].itertuples(index=False)]
        L.append("")
    L += ["## 2. 모델 성능과 런 기준선 (P1)", "", "| 점수 | P1 AUC | 런 안 AUC | P2 AUC | P(모델 > 런 기준선) |", "| --- | --- | --- | --- | --- |"]
    for m in models + ["RunRate", "ProductRate"]:
        pm = st[(st["model"] == m) & (st["test"] == "P1 AUC: 모델 > 런 기준선")]
        pv = f"{pm['P_model_better'].iloc[0] * 100:.0f}% ({pm['wins'].iloc[0]}/{pm['n'].iloc[0]})" if len(pm) else "—"
        L.append(f"| {m} | {fmt(summ, m, 'P1_AUC', False)} | {fmt(summ, m, 'P1_within_run_AUC', False)} | "
                 f"{fmt(summ, m, 'P2_AUC', False)} | {pv} |")
    L += ["", "## 3. 이득 분해 (P1, 같은 평가 폴드)", "",
          "| 모델 | 무작위 | B 발견율 | 런 내 B | 런 순위 배분 | 런 간 몫 | 런 순위 배분 몫 | P3 연속 배치 이득 | P2 새 런 이득 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in models:
        L.append("| " + " | ".join([m] + [fmt(summ, m, q) for q in
                 ["P1_recall_A", "P1_recall_B", "P1_recall_Bw", "P1_recall_Ralloc", "P1_between_share",
                  "P1_ralloc_share", "P3_gain", "P2_gain"]]) + " |")
    L += ["", "## 4. 부호 검정", "", "| 검정 | 모델 | 예산 | 승/패/무 | p |", "| --- | --- | --- | --- | --- |"]
    for r in st.itertuples(index=False):
        b = "" if not np.isfinite(r.budget) else f"{int(r.budget * 100)}%"
        L.append(f"| {r.test} | {r.model} | {b} | {r.wins}/{r.losses}/{r.ties} | {r.p_sign:.3g} |")
    cov = common.out_path("coverage")
    if cov.exists():
        c = pd.read_csv(cov)
        c = c[(c["protocol"] == "P1") & np.isclose(c["budget"], C.MAIN_BUDGET) & c["model"].isin(models)]
        t = c.groupby(["model", "strategy"])[["run_conc", "regcov", "defregcov", "typecov"]].mean().round(3)
        L += ["", "## 5. 런 쏠림과 커버리지 (P1 폴드 전체, 30회 평균)", "",
              "run_conc = 불량률 높은 두 런의 선택 비율 ÷ 평가 대상 중 비율 (1 = 쏠림 없음)",
              "regcov = 공정 영역 커버리지, defregcov = 불량 영역 커버리지, typecov = 불량 유형 커버리지", "",
              "```", t.to_string(), "```"]
    L += ["", "## 6. D 전략과 B의 차이 (발견율 %p)", "", "| 모델 | P1 D2−B | P3 D2−B | P2 D5−B |", "| --- | --- | --- | --- |"]
    for m in models:
        L.append(f"| {m} | {fmt(summ, m, 'P1_D2_minus_B')} | {fmt(summ, m, 'P3_D2_minus_B')} | {fmt(summ, m, 'P2_D5_minus_B')} |")
    sens = common.out_path("sensitivity")
    if sens.exists():
        s = pd.read_csv(sens)
        L += ["", "## 7. 민감도 분석", "", f"같은 결론 유지: {int(s['same_direction'].sum())} / {len(s)}행", "",
              "```", s.round(3).to_string(index=False), "```"]
    L += naive_section(summ)
    return "\n".join(L) + "\n"


def naive_section(summ):
    """기존 방식(원본 행, 행 단위 무작위 분할)과 우리 방식 비교표. naive_compare.csv가 있을 때만."""
    path = common.out_path("naive_compare")
    if not path.exists():
        return []
    R = pd.read_csv(path)
    g = R.groupby("model")
    auc = g["auc"].mean()
    rec = g["found_B"].sum() / g["n_def"].sum()

    def get(m, q, pct=False):
        d = summ[(summ["model"] == m) & (summ["quantity"] == q)]["estimate"]
        if d.empty or not np.isfinite(d.iloc[0]):
            return "—"
        return f"{d.iloc[0] * 100:.1f}" if pct else f"{d.iloc[0]:.3f}"

    def n0(m, s, pct=False):
        return "—" if m not in s.index else (f"{s[m] * 100:.1f}" if pct else f"{s[m]:.3f}")

    L = ["", "## 8. 기존 방식과 비교 (CPU 모델)", "",
         "기존 방식 = 원본 7,535행(중복 포함)을 행 단위로 무작위 분할 (같은 데이터의 기존 연구·공개 코드 방식). "
         f"B 발견율 = 예산 {int(C.MAIN_BUDGET * 100)}%, %.", "",
         "| 평가 방식 | LR AUC | XGB AUC | 런 기준선 AUC | LR B 발견율 | XGB B 발견율 | 중복 누수율 |",
         "| --- | --- | --- | --- | --- | --- | --- |",
         f"| 기존: 원본 행 + 행 단위 무작위 | {n0('LR', auc)} | {n0('XGB', auc)} | {n0('RunRate', auc)} | "
         f"{n0('LR', rec, True)} | {n0('XGB', rec, True)} | {R['dup_leak'].mean() * 100:.1f}% |",
         f"| 우리 P1: 중복 제거 + 그룹 분할 | {get('LR', 'P1_AUC')} | {get('XGB', 'P1_AUC')} | {get('RunRate', 'P1_AUC')} | "
         f"{get('LR', 'P1_recall_B', True)} | {get('XGB', 'P1_recall_B', True)} | 0% |",
         f"| 우리 P2: 새 런 | {get('LR', 'P2_AUC')} | {get('XGB', 'P2_AUC')} | — | — | — | 0% |",
         "", "중복 누수율 = 평가 행 중 공정값이 똑같은 행이 학습에도 있는 비율 (우리 방식은 설계상 0%)."]
    return L


def main():
    argparse.ArgumentParser(description="S10 통계 정리").parse_args()
    common.need(common.out_path("selection_by_run"), "python src/s7_metrics.py")
    print("=" * 64)
    print(f"S10 통계 정리  (부트스트랩 {C.N_BOOT}회)")
    print("=" * 64)
    summ = common.summarize("", with_ci=True)
    models = [m for m in PRED_MODELS if m in set(summ["model"])]
    summ.to_csv(common.out_path("stats_summary"), index=False)
    st = sign_tests(models)
    st.to_csv(common.out_path("sign_tests"), index=False)
    md = results_md(summ, st, models)
    (C.OUT_DIR / "results.md").write_text(md, encoding="utf-8")
    print("저장: outputs/stats_summary.csv, outputs/sign_tests.csv, outputs/results.md")
    print("→ results.md를 VS Code에서 열고 Ctrl+Shift+V 를 누르면 표로 보입니다.")


if __name__ == "__main__":
    main()
