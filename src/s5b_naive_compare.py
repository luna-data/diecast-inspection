"""기존 방식과 비교: 같은 데이터를 '기존 연구처럼' 평가하면 성능이 얼마나 다르게 보이는가
→ outputs/naive_compare.csv  (s10_stats.py가 results.md의 '8. 기존 방식과 비교'에 자동으로 넣음)

  기존 방식(N0): 원본 7,535행 그대로(중복 포함) + 행 단위 무작위 5폴드 × seed 6개 = 30회
                 → 같은 샷의 중복 행이 학습과 평가에 동시에 들어갈 수 있다
  우리 방식    : P1(중복 제거 + 그룹 분할), P2(새 런) — s7_metrics.py 결과에서 가져와 나란히 보여줌

  모델: LR, XGB (s5_scores.py와 똑같은 설정 고르기 방식), 런 기준선, 제품 기준선  — CPU만 사용
  지표: AUC, AP, 예산 20% 위험도 우선(B) 발견율,
        중복 누수율 = 평가 행 중 '공정값이 똑같은 행'이 학습에도 있는 비율

실행 (s5_scores.py 다음, s10_stats.py 전에. CPU로 수 분):
    python src/s5b_naive_compare.py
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
    """중복을 지우지 않은 원본 단위(units_keepdup.csv). 없으면 전처리를 --keep-dup으로 자동 실행."""
    path = common.out_path("units", "_keepdup")
    if not path.exists():
        print("  units_keepdup.csv가 없어 만듭니다: python src/preprocess.py --keep-dup")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, str(C.ROOT / "src" / "preprocess.py"), "--keep-dup"], cwd=C.ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                           encoding="utf-8", errors="replace", env=env)
        if r.returncode != 0:
            sys.exit(f"[오류] preprocess.py --keep-dup 실패:\n{r.stderr[-2000:]}")
    return common.load_units("_keepdup")


def top_k_found(y_te, p, budget):
    """점수 상위 k개(동점이면 앞 행부터)가 찾은 불량 수."""
    k = math.ceil(budget * len(p))
    order = np.lexsort((np.arange(len(p)), -p))[:k]
    return int(y_te[order].sum())


def main():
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
