"""
- LR·XGBoost와 구간·제품 기준선의 평가 샷 위험점수를 계산함.
- 모델 설정은 각 학습 분할 내부의 그룹 검증 AP로 선택함.
- 선택된 설정으로 전체 학습 분할을 다시 학습하고 평가 샷을 예측함.
- LR의 결측 대체·표준화는 학습 자료에서 적합함.
- 구간 기준선은 학습에서 제외된 구간의 불량률을 알 수 없어 P2에서 생략함.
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
    """
    - 학습 샷의 정답 y_tr과 공정값 그룹 g_tr을 입력받음.
    - 그룹을 유지한 내부 5겹 분할의 첫 폴드를 검증 자료로 사용함.
    - 내부 학습·검증 위치 인덱스를 반환함.
    """
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_i, val_i = next(cv.split(np.zeros((len(y_tr), 1)), y_tr, groups=g_tr))
    return fit_i, val_i


def make_lr(c):
    """
    - 중앙값 결측 대체, 표준화, 로지스틱 회귀를 순서대로 구성함.
    - C는 규제 강도의 역수이며 설정 선택에 사용함.
    """
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=c, max_iter=5000))


def make_xgb(depth, lr, n_trees, early_stop=None):
    """
    - 깊이·학습률·트리 수를 지정한 트리 부스팅 분류기를 생성함.
    - 검증 시 조기종료를 적용하고 최종 재학습에서는 선택된 트리 수를 사용함.
    """
    return XGBClassifier(
        n_estimators=n_trees, max_depth=depth, learning_rate=lr,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        eval_metric="aucpr", early_stopping_rounds=early_stop,
        n_jobs=C.N_JOBS, random_state=0, verbosity=0,
    )


def fit_lr(X_tr, y_tr, X_te, fit_i, val_i):
    """
    - 내부 학습 자료로 C 후보별 모델을 적합함.
    - 내부 검증 AP가 가장 높은 C를 선택함.
    - 전체 학습 분할로 재학습한 평가 위험점수·선택 설정·검증 AP를 반환함.
    """
    # 후보 설정별 검증 AP를 비교하며 평가 샷은 설정 선택에서 제외함.
    best = None
    for c in C.LR_C_GRID:
        p = make_lr(c).fit(X_tr[fit_i], y_tr[fit_i]).predict_proba(X_tr[val_i])[:, 1]
        ap = average_precision_score(y_tr[val_i], p)
        if best is None or ap > best[1]:
            best = (c, ap)
    # 검증으로 고른 설정을 전체 학습 분할에 다시 적합함.
    p_te = make_lr(best[0]).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return p_te, {"C": best[0]}, best[1]


def fit_xgb(X_tr, y_tr, X_te, fit_i, val_i):
    """
    - 내부 검증 자료로 깊이·학습률 후보와 조기종료 트리 수를 평가함.
    - 내부 검증 AP가 가장 높은 설정을 선택함.
    - 선택된 트리 수로 전체 학습 분할을 재학습하고 평가 위험점수를 반환함.
    """
    best = None
    for depth in C.XGB_DEPTHS:
        for lr in C.XGB_LRS:
            m = make_xgb(depth, lr, C.XGB_TREES, C.XGB_EARLY_STOP)
            m.fit(X_tr[fit_i], y_tr[fit_i], eval_set=[(X_tr[val_i], y_tr[val_i])], verbose=False)
            ap = average_precision_score(y_tr[val_i], m.predict_proba(X_tr[val_i])[:, 1])
            n_trees = int(m.best_iteration) + 1
            if best is None or ap > best[1]:
                best = ((depth, lr, n_trees), ap)
    # 조기종료에서 고른 트리 수를 고정하여 최종 모델을 재학습함.
    depth, lr, n_trees = best[0]
    p_te = make_xgb(depth, lr, n_trees).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return p_te, {"max_depth": depth, "learning_rate": lr, "n_trees": n_trees}, best[1]


def rate_score(key, y, tr, te):
    """
    - 학습 자료의 구간 또는 제품별 불량률을 집계함.
    - 평가 샷의 소속값에 대응하는 학습 불량률을 위험점수로 사용함.
    - 학습에 없는 소속값은 학습 전체 불량률로 대체함.
    """
    rate = pd.Series(y[tr]).groupby(key[tr]).mean()
    return pd.Series(key[te]).map(rate).fillna(y[tr].mean()).to_numpy()


def main():
    """
    - 실행 옵션에 따라 해당 분석 단계를 수행하고 결과 파일을 저장함.
    """
    ap = argparse.ArgumentParser(description="S5 점수 계산 (CPU 모델)")
    ap.add_argument("--tag", default="", help="민감도 분석 전처리 꼬리표")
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
    print("다음: (GPU 컴퓨터) python code/src/s5_tabpfn.py   →   python code/src/s6_select.py")


if __name__ == "__main__":
    main()
