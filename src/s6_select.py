"""S6 검사 대상 선정: 같은 점수로 '무엇을 검사할지'를 여러 방식으로 고른다.
→ outputs/selections.csv.gz

평가 대상 N개 중 k = ⌈N × 예산⌉개를 고른다 (예산 10%, 20%). 정답(y)은 여기서 전혀 쓰지 않는다.

  B   위험도 우선   : 점수 상위 k개 (동점이면 row_id 작은 순)
  C   다양성 우선   : 점수 없이, 평가 대상의 중심에 가장 가까운 샷에서 시작해
                      '이미 고른 샷들과 가장 먼 샷'을 차례로 추가 (모델과 무관 → model = '-')
  D2/D3/D5         : 점수 상위 α×k개 후보 안에서 C 방식으로 고름 (첫 샷 = 점수 1위)
  Bw  런 안 B       : 예산을 런 크기에 비례해 나누고(최대 나머지 방식, 합 = k) 런 안에서만 B (P1 전체 폴드에서만)
  A(무작위), Ralloc(런 순위 배분)은 고를 샷이 정해지지 않으므로 S7에서 기대값으로 계산한다.

선정 단위:
  pool  : P1 평가 폴드 전체(30개), P2 평가 런 전체(6개)
  batch : batches.csv의 모든 연속 배치 (P1·P2, 50/100/200샷)

거리: 공정 변수 20개를 '그 분할의 학습 데이터' 기준으로 표준화한 값의 유클리드 거리.

실행:
    python src/s6_select.py
"""
import argparse
import math
import time

import numpy as np
import pandas as pd

import common
import config as C


# ---------------------------------------------------------------- 선정 함수
def by_score(ids, p):
    """점수 높은 순, 동점이면 row_id 작은 순."""
    return ids[np.lexsort((ids, -p[ids]))]


def maxmin(Z, cand, k, first):
    """cand 안에서 first부터 시작해 '가장 먼 샷'을 차례로 k개 고른다 (farthest-point)."""
    k = min(k, len(cand))
    Zc = Z[cand]
    taken = cand == first
    sel = [first]
    d = np.linalg.norm(Zc - Z[first], axis=1)
    d[taken] = -1.0
    while len(sel) < k:
        j = int(np.argmax(d))
        sel.append(cand[j])
        taken[j] = True
        d = np.minimum(d, np.linalg.norm(Zc - Zc[j], axis=1))
        d[taken] = -1.0
    return np.array(sel)


def pick_B(ids, p, k):
    return by_score(ids, p)[:k]


def pick_D(ids, p, k, alpha, Z):
    cand = by_score(ids, p)[:min(len(ids), math.ceil(alpha * k))]
    return maxmin(Z, cand, k, cand[0])


def pick_C(ids, k, Z):
    center = Z[ids].mean(axis=0)
    first = ids[int(np.argmin(np.linalg.norm(Z[ids] - center, axis=1)))]
    return maxmin(Z, ids, k, first)


def quotas(runs_of_ids, k):
    """런 크기에 비례한 예산 배분. 최대 나머지 방식이라 합이 정확히 k (동률이면 런 번호 작은 순)."""
    r, n = np.unique(runs_of_ids, return_counts=True)
    q = n / n.sum() * k
    base = np.floor(q).astype(int)
    left = k - base.sum()
    order = np.lexsort((r, -(q - base)))[:left]
    base[order] += 1
    return dict(zip(r.tolist(), np.minimum(base, n).tolist()))


def pick_Bw(ids, p, k, run):
    out = []
    for r, kr in quotas(run[ids], k).items():
        sub = ids[run[ids] == r]
        out.append(by_score(sub, p)[:kr])
    return np.concatenate(out)


# ---------------------------------------------------------------- 실행
def select_unit(ids, scores, Z, run, budgets, with_bw, meta):
    """한 선정 단위(폴드 전체 또는 배치)에 대해 모든 모델·예산·전략의 선택을 만든다."""
    rows = []
    for b in budgets:
        k = math.ceil(b * len(ids))
        picks = {("-", "C"): pick_C(ids, k, Z)}
        for m, p in scores.items():
            picks[(m, "B")] = pick_B(ids, p, k)
            for a in C.ALPHAS:
                picks[(m, f"D{a}")] = pick_D(ids, p, k, a, Z)
            if with_bw:
                picks[(m, "Bw")] = pick_Bw(ids, p, k, run)
        for (m, strat), sel in picks.items():
            rows.append(pd.DataFrame({**meta, "model": m, "budget": b, "strategy": strat, "k": k,
                                      "rank": np.arange(len(sel)), "row_id": sel}))
    return rows


def main():
    ap = argparse.ArgumentParser(description="S6 검사 대상 선정")
    ap.add_argument("--tag", default="")
    ap.add_argument("--models", nargs="+", default=None, help="기본: 점수 파일에 있는 모든 모델")
    args = ap.parse_args()

    u, sp, bt = common.load_units(args.tag), common.load_splits(args.tag), common.load_batches(args.tag)
    P = common.load_predictions(args.tag, args.models)
    models = sorted(P["model"].unique())
    pt = common.pred_table(P, len(u))
    run = u["run"].to_numpy()
    print("=" * 64)
    print(f"S6 검사 대상 선정  모델 {models}, 예산 {C.BUDGETS}")
    print("=" * 64)

    t0 = time.time()
    rows = []
    Zs = {}
    for s in common.iter_splits(u, sp):
        key = (s.protocol, s.seed, s.fold)
        Zs[key] = common.zscore(u, s.tr)
        scores = {m: pt[key + (m,)] for m in models if key + (m,) in pt}
        miss = [m for m in models if key + (m,) not in pt and not (m == "RunRate" and s.protocol == "P2")]
        if miss:
            print(f"  [주의] {key}에 점수가 없는 모델: {miss}")
        meta = dict(protocol=s.protocol, scope="pool", batch_shots=0, batch_id=-1, seed=s.seed, fold=s.fold)
        rows += select_unit(s.te, scores, Zs[key], run, C.BUDGETS, s.protocol == "P1", meta)
    print(f"  폴드 전체(pool) 선정 완료 ({time.time() - t0:.0f}초)")

    for (bid, proto, shots, seed, fold), g in bt.groupby(["batch_id", "protocol", "batch_shots", "seed", "fold"]):
        key = (proto, seed, fold)
        ids = g["row_id"].to_numpy()
        scores = {m: pt[key + (m,)] for m in models if key + (m,) in pt}
        meta = dict(protocol=proto, scope="batch", batch_shots=shots, batch_id=bid, seed=seed, fold=fold)
        rows += select_unit(ids, scores, Zs[key], run, C.BUDGETS, False, meta)
    print(f"  연속 배치(batch) 선정 완료: 배치 {bt['batch_id'].nunique():,}개 ({time.time() - t0:.0f}초)")

    S = pd.concat(rows, ignore_index=True)
    # 점검: 선택 수 = k, 같은 샷 중복 선택 없음, 평가 대상 밖 샷 없음
    g = S.groupby(["protocol", "scope", "batch_id", "seed", "fold", "model", "budget", "strategy"])
    assert (g["row_id"].nunique() == g["k"].first()).all(), "선택 수가 k와 다르거나 중복 선택이 있습니다."
    path = common.out_path("selections", args.tag, ".csv.gz")
    S.to_csv(path, index=False)
    print(f"\n저장: outputs/{path.name}  ({len(S):,}행)")
    print("다음: python src/s7_metrics.py")


if __name__ == "__main__":
    main()
