"""
- 발견 수와 전체 불량 수를 합산하여 전략별 발견율을 집계함.
- B 발견율·전체 이득·배분 비중은 P1 분할을 복원추출함.
- 구간 내 이득과 P2·P3 배치 이득은 생산구간을 복원추출함.
- 부트스트랩 추정값의 2.5·97.5 백분위수로 95% 구간을 계산함.
- 반복 분할·배치는 샷을 공유하므로 부호 검정 해석에 의존성을 고려함.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import common
import config as C

PRED_MODELS = ["LR", "XGB", "TabPFN_v2", "TabPFN_v3.5"]


def sign(diff, label, model, budget, unit):
    """
    - 발견율 차이의 양수·음수·동률 개수를 집계함.
    - 동률을 제외한 양수·음수 수로 이항 검정 p값을 계산함.
    - 반복 분할·배치의 의존성을 고려하여 해석함.
    """
    diff = np.asarray(diff, dtype=float)
    w, l = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
    t = len(diff) - w - l
    p = binomtest(w, w + l).pvalue if w + l > 0 else np.nan
    return dict(test=label, model=model, budget=budget, unit=unit, wins=w, losses=l, ties=t, n=len(diff), p_sign=p)


def sign_tests(models):
    """
    - 모델·검사율별 전략 간 차이를 분할 또는 배치 단위로 비교함.
    - 불량이 없는 배치는 발견율 비교에서 제외함.
    """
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
    """
    - 모델·지표의 추정값과 구간을 결과표 표시 형식으로 변환함.
    """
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
    """
    - 핵심 추정값·신뢰구간·보조 분석 결과를 문서로 구성함.
    - P2·P3의 배치 크기와 %·%p 단위를 구분하여 표기함.
    """
    L = ["# 결과 정리 (자동 생성)", "",
         f"예산 {int(C.MAIN_BUDGET * 100)}%, P2 배치 {C.MAIN_BATCH_SHOTS}샷, "
         f"P3 배치 {C.MAIN_BATCH_SHOTS // C.P1_FOLDS}개 평가 샷 기준. "
         "괄호 = 부트스트랩 95% 구간 (방법은 stats_summary.csv의 ci_method 열). 발견율·몫은 %, 발견율 차이인 이득은 %p 단위.", ""]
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
    L += ["", "분할·배치는 샷을 공유할 수 있으므로 부호 검정의 p값을 독립 표본 검정으로 단정하지 않는다. P1 분할 부트스트랩은 해당 데이터의 분할 변동을 나타낸다."]
    L += naive_section(summ)
    return "\n".join(L) + "\n"


def naive_section(summ):
    """
    - 원본 행 무작위 분할과 P1·P2의 CPU 성능을 비교함.
    - 원본 행 비교 결과가 있는 경우에만 해당 표를 생성함.
    """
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
         "기존 방식 = 원본 7,535행(중복 포함)을 행 단위로 무작위 분할 (비교 실험). "
         f"B 발견율 = 예산 {int(C.MAIN_BUDGET * 100)}%, %.", "",
         "| 평가 방식 | LR AUC | XGB AUC | 런 기준선 AUC | LR B 발견율 | XGB B 발견율 | 동일 공정값의 학습·평가 중복률 |",
         "| --- | --- | --- | --- | --- | --- | --- |",
         f"| 기존: 원본 행 + 행 단위 무작위 | {n0('LR', auc)} | {n0('XGB', auc)} | {n0('RunRate', auc)} | "
         f"{n0('LR', rec, True)} | {n0('XGB', rec, True)} | {R['dup_leak'].mean() * 100:.1f}% |",
         f"| 우리 P1: 중복 제거 + 그룹 분할 | {get('LR', 'P1_AUC')} | {get('XGB', 'P1_AUC')} | {get('RunRate', 'P1_AUC')} | "
         f"{get('LR', 'P1_recall_B', True)} | {get('XGB', 'P1_recall_B', True)} | 0% |",
         f"| 우리 P2: 새 런 | {get('LR', 'P2_AUC')} | {get('XGB', 'P2_AUC')} | — | — | — | 0% |",
         "", "동일 공정값의 학습·평가 중복률 = 평가 행 중 공정값이 똑같은 행이 학습에도 있는 비율 (우리 방식은 설계상 0%)."]
    L += ["", "데이터 구성과 분할 기준이 함께 변경된 비교이므로 차이 전체를 그룹화만의 효과로 해석하지 않는다."]
    return L


def main():
    """
    - 실행 옵션에 따라 해당 분석 단계를 수행하고 결과 파일을 저장함.
    """
    argparse.ArgumentParser(description="S10 통계 정리").parse_args()
    common.need(common.out_path("selection_by_run"), "python code/src/s7_metrics.py")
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
