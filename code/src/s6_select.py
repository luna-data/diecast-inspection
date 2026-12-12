"""
- 검사 수 k를 평가 샷 수와 검사율의 곱을 올림하여 결정함.
- B는 전체 위험도순, Bw는 구간별 비례 배분 후 구간 내 위험도순으로 선정함.
- B와 Bw는 같은 점수와 총검사량을 사용하며 Bw는 P1 전체 평가 폴드에만 적용함.
- C·D 전략은 공정값 거리와 다양성을 이용한 보조 분석임.
- 선정에는 평가 정답을 사용하지 않으며 A·Ralloc의 기대값은 지표 단계에서 계산함.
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
    """
    - 후보 row_id를 위험점수 내림차순으로 정렬함.
    - 동점은 row_id 오름차순으로 처리하여 선정 결과를 고정함.
    """
    return ids[np.lexsort((ids, -p[ids]))]


def maxmin(Z, cand, k, first):
    """
    - 후보 집합에서 지정된 첫 샷으로 선정을 시작함.
    - 이미 선정한 샷들과의 최소 거리가 가장 큰 후보를 순차적으로 추가함.
    - 중복 없이 선정한 k개 이내의 row_id를 반환함.
    """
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
    """
    - 전체 후보를 위험점수순으로 정렬한 뒤 상위 k개를 반환함.
    """
    return by_score(ids, p)[:k]


def pick_D(ids, p, k, alpha, Z):
    """
    - 위험점수 상위 alpha×k개를 후보로 제한함.
    - 최고 위험 샷부터 거리 기반 선정을 수행하여 k개를 반환함.
    """
    cand = by_score(ids, p)[:min(len(ids), math.ceil(alpha * k))]
    return maxmin(Z, cand, k, cand[0])


def pick_C(ids, k, Z):
    """
    - 평가 후보의 공정값 중심에 가장 가까운 샷을 첫 대상으로 선정함.
    - 이후 최소 거리 최대화 규칙으로 k개를 선정함.
    """
    center = Z[ids].mean(axis=0)
    first = ids[int(np.argmin(np.linalg.norm(Z[ids] - center, axis=1)))]
    return maxmin(Z, ids, k, first)


def quotas(runs_of_ids, k):
    """
    - 후보 샷의 구간별 개수에 비례하여 검사량을 계산함.
    - 정수 부분을 먼저 배정한 뒤 잔여가 큰 구간부터 한 개씩 추가함.
    - 잔여 동률은 구간 번호순으로 처리하고 배정 합계를 k로 유지함.
    """
    r, n = np.unique(runs_of_ids, return_counts=True)
    # 구간별 샷 비율을 총검사량에 곱해 실수 배정량을 계산함.
    q = n / n.sum() * k
    base = np.floor(q).astype(int)
    # 정수 배정 후 남은 검사량을 소수점 잔여 순으로 추가함.
    left = k - base.sum()
    # 잔여 동률은 구간 번호 오름차순으로 처리함.
    order = np.lexsort((r, -(q - base)))[:left]
    base[order] += 1
    return dict(zip(r.tolist(), np.minimum(base, n).tolist()))


def pick_Bw(ids, p, k, run):
    """
    - 구간별 후보 샷 수에 비례하여 총검사량 k를 나눔.
    - 각 구간 안에서 위험점수가 높은 샷을 배정량만큼 선택함.
    - 구간별 선택을 합친 row_id를 반환함.
    """
    out = []
    for r, kr in quotas(run[ids], k).items():
        sub = ids[run[ids] == r]
        out.append(by_score(sub, p)[:kr])
    return np.concatenate(out)


# ---------------------------------------------------------------- 실행
def select_unit(ids, scores, Z, run, budgets, with_bw, meta):
    """
    - 전체 평가 폴드 또는 배치의 후보·점수·공정 거리를 입력받음.
    - 모델·검사율·전략별 선정 샷과 선정 순위를 생성함.
    - with_bw가 참인 P1 전체 폴드에서만 Bw를 추가함.
    """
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
    """
    - 실행 옵션에 따라 해당 분석 단계를 수행하고 결과 파일을 저장함.
    """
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
    print("다음: python code/src/s7_metrics.py")


if __name__ == "__main__":
    main()
