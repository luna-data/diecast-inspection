"""S8 민감도 분석: 처리 방식을 하나씩 바꿔 S1~S7을 다시 돌리고, 핵심 결론이 유지되는지 본다.
→ outputs/sensitivity.csv

바꾸는 조건 (보고서 S8):
  1 중복 유지           (_keepdup)    2 불량값 1만 불량 (_only1)
  3 배치 크기 50·200샷  (기본 결과에서 바로 계산)
  4 짧은 런 조각 제외   (_nofrag)     5 각 런 앞 10샷 제외 (_warmup10)

  - 시간을 줄이려고 CPU 모델(LR, XGB, 기준선)만 다시 돌린다. TabPFN은 기본 설정 결과에서만 보고한다.
  - 조건마다 '전처리 → 분할 → 점수 → 선정 → 지표'를 자동으로 차례대로 실행한다 (조건당 수 분).
  - 같은 결론인지는 세 가지 방향을 각각 표시하고(c1~c3), 셋 다 맞으면 same_direction = True:
      c1 런 간 몫 > 50%  /  c2 P1 런 내 이득 > 0  /  c3 새 런(P2) 이득 < 연속 배치(P3) 이득
    (예비 실험의 결론 방향. 기준값은 바꿀 수 있으며, 표의 숫자 자체를 함께 보고한다)

실행 (기본 설정의 S5~S7이 끝난 뒤):
    python src/s8_sensitivity.py                 # 4개 조건 모두 실행 + 요약
    python src/s8_sensitivity.py --only _only1   # 한 조건만
    python src/s8_sensitivity.py --summary-only  # 이미 돌린 결과로 요약표만 다시 만들기
"""
import argparse
import os
import subprocess
import sys
import time

import pandas as pd

import common
import config as C

VARIANTS = {
    "_keepdup":  (["--keep-dup"], "중복 유지"),
    "_only1":    (["--label-rule", "only1"], "불량값 1만 불량"),
    "_nofrag":   (["--drop-fragment"], "짧은 런 조각 제외"),
    "_warmup10": (["--drop-warmup", "10"], "각 런 앞 10샷 제외"),
}
KEY = ["P1_AUC", "P1_recall_B", "P1_recall_Bw", "P1_between_share", "P1_within_gain", "P3_gain", "P2_gain"]
SENS_MODELS = ["LR", "XGB"]


def run(script, *args):
    cmd = [sys.executable, str(C.ROOT / "src" / script), *args]
    print("  $ python src/" + script + " " + " ".join(args))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}     # Windows에서 오류 메시지 한글 깨짐 방지
    r = subprocess.run(cmd, cwd=C.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        sys.exit(f"[오류] {script} 실행 실패:\n{r.stderr[-2000:]}")


def run_variant(tag, opts):
    t0 = time.time()
    run("preprocess.py", *opts)
    run("make_splits.py", "--tag", tag)
    run("s5_scores.py", "--tag", tag)
    run("s6_select.py", "--tag", tag, "--models", *C.CPU_MODELS)
    run("s7_metrics.py", "--tag", tag, "--skip-coverage")
    print(f"  완료 ({time.time() - t0:.0f}초)")


def row(label, tag, batch_shots=None):
    s = common.summarize(tag, batch_shots=batch_shots, models=SENS_MODELS)
    s = s[s["quantity"].isin(KEY)].pivot(index="model", columns="quantity", values="estimate")
    s = s.reindex(columns=KEY)
    s.insert(0, "condition", label)
    s["c1_between_over_half"] = s["P1_between_share"] > 0.5          # 이득의 절반 넘게 런 간 차이에서
    s["c2_within_positive"] = s["P1_within_gain"] > 0                 # 런 안에서도 작은 이득은 있음
    s["c3_newrun_below_batch"] = s["P2_gain"] < s["P3_gain"]          # 새 런 이득 < 연속 배치 이득
    s["same_direction"] = s[["c1_between_over_half", "c2_within_positive", "c3_newrun_below_batch"]].all(axis=1)
    return s.reset_index()


def main():
    ap = argparse.ArgumentParser(description="S8 민감도 분석")
    ap.add_argument("--only", nargs="+", choices=list(VARIANTS), help="일부 조건만 실행")
    ap.add_argument("--summary-only", action="store_true", help="실행 없이 요약만")
    args = ap.parse_args()

    common.need(common.out_path("selection_by_run"), "기본 설정의 s5_scores → s6_select → s7_metrics")
    todo = args.only or list(VARIANTS)
    print("=" * 64)
    print("S8 민감도 분석")
    print("=" * 64)
    if not args.summary_only:
        for tag in todo:
            print(f"\n[{VARIANTS[tag][1]}]  꼬리표 {tag}")
            run_variant(tag, VARIANTS[tag][0])

    rows = [row("기본", ""), row("배치 50샷", "", 50), row("배치 200샷", "", 200)]
    for tag, (_, label) in VARIANTS.items():
        if common.out_path("selection_by_run", tag).exists():
            rows.append(row(label, tag))
        else:
            print(f"  [건너뜀] {label}: 아직 실행하지 않음")
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(common.out_path("sensitivity"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n" + T.round(3).to_string(index=False))
    print(f"\n같은 결론(same_direction = True)인 행: {int(T['same_direction'].sum())} / {len(T)}")
    print("저장: outputs/sensitivity.csv")
    print("다음: python src/s9_figures.py")


if __name__ == "__main__":
    main()
