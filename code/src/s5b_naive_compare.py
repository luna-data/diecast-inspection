"""
- 중복을 유지한 원본 행을 무작위로 나누어 CPU 모델을 평가함.
- ROC-AUC·AP와 검사율 20%의 B 발견율을 산출함.
- 평가 행 중 학습 자료에 동일 공정값의 행이 있는 비율을 계산함.
- P1과 데이터 구성 및 분할 기준이 함께 달라지는 비교임.
"""
import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import common
import config as C
from s5_scores import fit_lr, fit_xgb, inner_split, rate_score

MODELS = ["LR", "XGB", "RunRate", "ProductRate"]


def load_raw_units():
    """
    - 중복을 유지한 원본 단위 자료를 읽음.
    - 해당 자료가 없으면 중복 유지 전처리를 선행 실행함.
    """
    path = common.out_path("units", "_keepdup")
    if not path.exists():
        print("  units_keepdup.csv가 없어 만듭니다: python code/src/preprocess.py --keep-dup")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, str(C.ROOT / "code" / "src" / "preprocess.py"), "--keep-dup"], cwd=C.ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                           encoding="utf-8", errors="replace", env=env)
        if r.returncode != 0:
            sys.exit(f"[오류] preprocess.py --keep-dup 실패:\n{r.stderr[-2000:]}")
    return common.load_units("_keepdup")


def top_k_found(y_te, p, budget):
    """
    - 전체 후보 수와 검사율의 곱을 올림하여 검사 수를 결정함.
    - 위험점수 상위 샷에서 발견한 불량 개수를 반환함.
    """
    k = math.ceil(budget * len(p))
    order = np.lexsort((np.arange(len(p)), -p))[:k]
    return int(y_te[order].sum())


def main():
    """
    - 실행 옵션에 따라 해당 분석 단계를 수행하고 결과 파일을 저장함.
    """
    argparse.ArgumentParser(description="기존 방식(행 단위 무작위 분할)과 비교").parse_args()
    u = load_raw_units()
    X = u[C.FEATURES].to_numpy(dtype=float)
    y = u["y"].to_numpy()
    grp, run, prod = u["grp"].to_numpy(), u["run"].to_numpy(), u["Product_Type"].to_numpy()
    print("=" * 64)
    print(f"기존 방식 비교 (N0: 원본 {len(u):,}행, 행 단위 무작위 {C.P1_FOLDS}폴드 × seed {len(C.P1_SEEDS)}개)")
    print("=" * 64)

    rows, t_all = [], time.time()
    for seed in C.P1_SEEDS:
        cv = StratifiedKFold(n_splits=C.P1_FOLDS, shuffle=True, random_state=seed)
        for f, (tr, te) in enumerate(cv.split(X, y)):
            t0 = time.time()
            # 설정 고르기용 검증 데이터도 '기존 방식'대로 행 단위 무작위 (그룹 = 행마다 다른 번호)
            fit_i, val_i = inner_split(y[tr], np.arange(len(tr)), seed=1000 + 10 * seed + f)
            leak = np.isin(grp[te], np.unique(grp[tr])).mean()
            n_def = int(y[te].sum())
            for m in MODELS:
                if m == "LR":
                    p, _, _ = fit_lr(X[tr], y[tr], X[te], fit_i, val_i)
                elif m == "XGB":
                    p, _, _ = fit_xgb(X[tr], y[tr], X[te], fit_i, val_i)
                elif m == "RunRate":
                    p = rate_score(run, y, tr, te)
                else:
                    p = rate_score(prod, y, tr, te)
                rows.append(dict(protocol="N0", seed=seed, fold=f, model=m, n=len(te), n_def=n_def,
                                 auc=roc_auc_score(y[te], p), ap=average_precision_score(y[te], p),
                                 found_B=top_k_found(y[te], p, C.MAIN_BUDGET), budget=C.MAIN_BUDGET,
                                 dup_leak=leak))
            print(f"  seed {seed} fold {f}  중복 누수율 {leak:.1%}  ({time.time() - t0:.1f}초)")

    R = pd.DataFrame(rows)
    R.to_csv(common.out_path("naive_compare"), index=False)
    g = R.groupby("model")
    summ = pd.DataFrame({"AUC": g["auc"].mean(), "B_발견율": g["found_B"].sum() / g["n_def"].sum()}).round(3)
    print(f"\n완료 ({time.time() - t_all:.0f}초). 기존 방식 평균 (중복 누수율 {R['dup_leak'].mean():.1%}):")
    print("  " + summ.to_string().replace("\n", "\n  "))
    mm = common.out_path("model_metrics")
    if mm.exists():
        M = pd.read_csv(mm)
        cmp = M[M["model"].isin(MODELS)].groupby(["protocol", "model"])["auc"].mean().unstack(0).round(3)
        print("\n  우리 방식 AUC (s7 결과):")
        print("  " + cmp.to_string().replace("\n", "\n  "))
    print("\n저장: outputs/naive_compare.csv  →  s10_stats.py를 실행하면 results.md 8절에 표로 들어갑니다.")


if __name__ == "__main__":
    main()
