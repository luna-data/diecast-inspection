"""S5 불량 점수 계산 (CPU): LR, XGBoost, 런 소속 기준선, 제품 기준선
→ outputs/predictions_cpu.csv, outputs/model_log.csv

  - 분할마다(P1 30회 + P2 6회) 학습 데이터로만 모델을 만들고 평가 샷에 점수를 매긴다.
  - 설정(LR의 C, XGB의 깊이·학습률)은 학습 데이터 안을 다시 그룹 단위로 나눈 '검증 데이터'로만 고른다.
    평가 샷은 설정 고르기에 절대 쓰지 않는다.
  - 결측치 채우기·표준화 기준도 학습 데이터에서만 계산한다 (LR 파이프라인 안에서 자동).
  - RunRate(런 소속 기준선) = 그 샷이 속한 런의 학습 불량률. P2는 평가 런이 학습에 없으므로 계산하지 않음.
  - ProductRate(제품 기준선) = 그 샷 제품 종류의 학습 불량률.
  - TabPFN은 GPU 컴퓨터에서 s5_tabpfn.py로 따로 계산한다.

실행:
    python src/s5_scores.py              # 전체 (노트북 CPU로 수 분)
    python src/s5_scores.py --quick      # 분할 2개만 돌려 설치·속도 점검 (저장 안 함)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import common
import config as C


def inner_split(y_tr, g_tr, seed):
    """학습 데이터 안에서 그룹 단위로 검증 데이터(약 20%)를 떼어낸다."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_i, val_i = next(cv.split(np.zeros((len(y_tr), 1)), y_tr, groups=g_tr))
    return fit_i, val_i


def make_lr(c):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=c, max_iter=5000))


def make_xgb(depth, lr, n_trees, early_stop=None):
    return XGBClassifier(
        n_estimators=n_trees, max_depth=depth, learning_rate=lr,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        eval_metric="aucpr", early_stopping_rounds=early_stop,
        n_jobs=C.N_JOBS, random_state=0, verbosity=0,
    )


def fit_lr(X_tr, y_tr, X_te, fit_i, val_i):
    best = None
    for c in C.LR_C_GRID:
        p = make_lr(c).fit(X_tr[fit_i], y_tr[fit_i]).predict_proba(X_tr[val_i])[:, 1]
        ap = average_precision_score(y_tr[val_i], p)
        if best is None or ap > best[1]:
            best = (c, ap)
    p_te = make_lr(best[0]).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return p_te, {"C": best[0]}, best[1]


def fit_xgb(X_tr, y_tr, X_te, fit_i, val_i):
    best = None
    for depth in C.XGB_DEPTHS:
        for lr in C.XGB_LRS:
            m = make_xgb(depth, lr, C.XGB_TREES, C.XGB_EARLY_STOP)
            m.fit(X_tr[fit_i], y_tr[fit_i], eval_set=[(X_tr[val_i], y_tr[val_i])], verbose=False)
            ap = average_precision_score(y_tr[val_i], m.predict_proba(X_tr[val_i])[:, 1])
            n_trees = int(m.best_iteration) + 1
            if best is None or ap > best[1]:
                best = ((depth, lr, n_trees), ap)
    depth, lr, n_trees = best[0]
    p_te = make_xgb(depth, lr, n_trees).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return p_te, {"max_depth": depth, "learning_rate": lr, "n_trees": n_trees}, best[1]


def rate_score(key, y, tr, te):
    """학습 샷의 key(런 또는 제품)별 불량률을 평가 샷에 붙인다. 학습에 없는 값은 학습 전체 불량률."""
    rate = pd.Series(y[tr]).groupby(key[tr]).mean()
    return pd.Series(key[te]).map(rate).fillna(y[tr].mean()).to_numpy()


def main():
    ap = argparse.ArgumentParser(description="S5 점수 계산 (CPU 모델)")
    ap.add_argument("--tag", default="", help="전처리 꼬리표 (민감도 분석용, 예: _keepdup)")
    ap.add_argument("--models", nargs="+", default=C.CPU_MODELS, choices=C.CPU_MODELS)
    ap.add_argument("--quick", action="store_true", help="분할 2개만 실행하고 저장하지 않음")
    args = ap.parse_args()

    u, sp = common.load_units(args.tag), common.load_splits(args.tag)
    X = u[C.FEATURES].to_numpy(dtype=float)
    y = u["y"].to_numpy()
    grp, run, prod = u["grp"].to_numpy(), u["run"].to_numpy(), u["Product_Type"].to_numpy()
    leak = [c for c in C.FEATURES if c in C.LEAK_COLS]
    assert not leak, f"입력 변수에 누수 열이 있습니다: {leak}"

    print("=" * 64)
    print(f"S5 점수 계산 (CPU)  입력 {len(u):,}샷 × 변수 {X.shape[1]}개, 모델 {args.models}"
          + ("  [quick: 저장 안 함]" if args.quick else ""))
    print("=" * 64)

    preds, logs = [], []
    t_all = time.time()
    splits = list(common.iter_splits(u, sp, quick=args.quick))
    for i, s in enumerate(splits, 1):
        t0 = time.time()
        X_tr, y_tr, X_te = X[s.tr], y[s.tr], X[s.te]
        fit_i, val_i = inner_split(y_tr, grp[s.tr], seed=1000 + 10 * max(s.seed, 0) + s.fold)
        done = []
        for m in args.models:
            t1 = time.time()
            params, val_ap = {}, np.nan
            if m == "LR":
                p, params, val_ap = fit_lr(X_tr, y_tr, X_te, fit_i, val_i)
            elif m == "XGB":
                p, params, val_ap = fit_xgb(X_tr, y_tr, X_te, fit_i, val_i)
            elif m == "RunRate":
                if s.protocol == "P2":          # 평가 런이 학습에 없음 → 정의되지 않음
                    continue
                p = rate_score(run, y, s.tr, s.te)
            elif m == "ProductRate":
                p = rate_score(prod, y, s.tr, s.te)
            preds.append(pd.DataFrame({"protocol": s.protocol, "seed": s.seed, "fold": s.fold, "model": m,
                                       "row_id": s.te, "y": y[s.te], "p": p}))
            logs.append(dict(protocol=s.protocol, seed=s.seed, fold=s.fold, model=m,
                             params=json.dumps(params), val_ap=val_ap, seconds=round(time.time() - t1, 2)))
            done.append(m)
        print(f"  [{i:>2}/{len(splits)}] {s.protocol} seed {s.seed:>2} fold {s.fold}  "
              f"학습 {len(s.tr):,} / 평가 {len(s.te):,}  {', '.join(done)}  ({time.time() - t0:.1f}초)")

    P, L = pd.concat(preds, ignore_index=True), pd.DataFrame(logs)
    assert P["p"].notna().all(), "점수에 빈 값이 있습니다."
    print(f"\n완료: {time.time() - t_all:.0f}초, 점수 {len(P):,}개")
    if args.quick:
        print("quick 모드라 저장하지 않았습니다. 문제 없으면 --quick 없이 다시 실행하세요.")
        return
    C.OUT_DIR.mkdir(exist_ok=True)
    P.to_csv(common.out_path("predictions_cpu", args.tag), index=False)
    L.to_csv(common.out_path("model_log", args.tag), index=False)
    print(f"저장: outputs/predictions_cpu{args.tag}.csv, outputs/model_log{args.tag}.csv")
    print("다음: (GPU 컴퓨터) python src/s5_tabpfn.py   →   python src/s6_select.py")


if __name__ == "__main__":
    main()
