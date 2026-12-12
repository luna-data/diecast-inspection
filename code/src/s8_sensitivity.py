"""
- 중복 처리·불량 라벨·짧은 구간·예열 제외 규칙을 바꾸어 CPU 분석을 반복함.
- 배치 크기 50·100·200샷 설정을 비교함.
- 배분 비중과 구간 내 이득의 방향을 조건별로 확인함.
- P2와 P3의 이득 차이는 학습 구간과 배치 크기의 영향을 함께 포함함.
"""
import argparse
import os
from pathlib import Path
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
    """
    - 현재 Python 환경으로 지정한 분석 단계를 실행함.
    - 선행 단계 실패 시 후속 실행을 중단함.
    """
    cmd = [sys.executable, str(Path(__file__).resolve().parent / script), *args]
    print("  $ python code/src/" + script + " " + " ".join(args))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}     # Windows에서 오류 메시지 한글 깨짐 방지
    r = subprocess.run(cmd, cwd=C.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        sys.exit(f"[오류] {script} 실행 실패:\n{r.stderr[-2000:]}")


def run_variant(tag, opts):
    """
    - 전처리 설정 하나에 대해 분할·CPU 학습·선정·지표를 다시 계산함.
    - 설정별 꼬리표를 적용하여 기본 결과와 구분함.
    """
    t0 = time.time()
    run("preprocess.py", *opts)
    run("make_splits.py", "--tag", tag)
    run("s5_scores.py", "--tag", tag)
    run("s6_select.py", "--tag", tag, "--models", *C.CPU_MODELS)
    run("s7_metrics.py", "--tag", tag, "--skip-coverage")
    print(f"  완료 ({time.time() - t0:.0f}초)")


def row(label, tag, batch_shots=None):
    """
    - 조건별 핵심 지표를 집계하고 비교 조건의 충족 여부를 계산함.
    - same_direction은 배분 비중·구간 내 이득·P2와 P3 비교를 모두 포함함.
    """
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
    """
    - 실행 옵션에 따라 해당 분석 단계를 수행하고 결과 파일을 저장함.
    """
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
    print("다음: python code/src/s9_figures.py")


if __name__ == "__main__":
    main()
