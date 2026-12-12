"""
- P1은 동일 공정값 그룹을 유지한 5겹 교차검증을 6개 시드로 반복함.
- P2는 생산구간 하나씩을 학습에서 제외함.
- P2는 100샷 배치, P3는 P1 평가 샷 약 20개로 근사 배치를 구성함.
- 50·200샷 설정은 배치 크기 민감도 분석에 사용함.
"""
import argparse
import hashlib
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as C

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def check(ok, label):
    """
    - 평가 설계의 조건 충족 여부를 출력하고 논리값을 반환함.
    """
    print(f"  [{'통과' if ok else '확인 필요'}] {label}")
    return ok


def make_p1(u):
    """
    - 동일 공정값 그룹이 학습과 평가에 나뉘지 않도록 층화 분할함.
    - 시드별로 각 샷의 평가 폴드 번호를 기록한 표를 반환함.
    """
    out = {}
    X = np.zeros((len(u), 1))
    for seed in C.P1_SEEDS:
        cv = StratifiedGroupKFold(n_splits=C.P1_FOLDS, shuffle=True, random_state=seed)
        fold = np.full(len(u), -1)
        for f, (_, te) in enumerate(cv.split(X, u["y"], groups=u["grp"])):
            fold[te] = f
        out[f"p1_s{seed}"] = fold
    return pd.DataFrame(out)


def chunks(idx, size):
    """
    - 기록 순서의 row_id를 지정된 크기로 묶음.
    - 마지막의 불완전한 배치는 제외함.
    """
    return [idx[i:i + size] for i in range(0, len(idx) - size + 1, size)]


def make_batches(u, sp):
    """
    - P2의 제외 구간에서 기록 순서대로 배치를 구성함.
    - P3는 각 P1 평가 폴드의 구간별 샷을 순서대로 묶음.
    - P3의 평가 샷 수는 명목 배치 크기를 P1 폴드 수로 나눈 값임.
    - 평가 조건과 배치 번호, row_id가 연결된 표를 반환함.
    """
    rows = []
    # P2: 빠진 런 안에서 연속 B샷씩 (B = 50/100/200)
    for r, g in u.groupby("run"):
        idx = g.sort_values("pos_in_run")["row_id"].to_numpy()
        for B in C.BATCH_SHOTS:
            for b, c in enumerate(chunks(idx, B)):
                rows.append(pd.DataFrame({"protocol": "P2", "batch_shots": B, "seed": -1, "fold": r,
                                          "run": r, "batch": b, "row_id": c}))
    # P1 안의 연속 배치(P3): 평가 폴드는 전체의 1/5이므로
    # "연속 B샷" ≈ 같은 런 안에서 평가 샷 B/5개를 순서대로 묶음 (100샷 → 20개)
    for seed in C.P1_SEEDS:
        col = f"p1_s{seed}"
        for f in range(C.P1_FOLDS):
            te = u.loc[sp[col] == f]
            for r, g in te.groupby("run"):
                idx = g.sort_values("pos_in_run")["row_id"].to_numpy()
                for B in C.BATCH_SHOTS:
                    for b, c in enumerate(chunks(idx, B // C.P1_FOLDS)):
                        rows.append(pd.DataFrame({"protocol": "P1", "batch_shots": B, "seed": seed, "fold": f,
                                                  "run": r, "batch": b, "row_id": c}))
    bt = pd.concat(rows, ignore_index=True)
    # 배치마다 고유 번호 (다음 단계에서는 batch_id로 묶으면 됨)
    key = bt[["protocol", "batch_shots", "seed", "fold", "run", "batch"]].astype(str).agg("|".join, axis=1)
    bt.insert(0, "batch_id", pd.factorize(key)[0])
    return bt


def main():
    """
    - 실행 옵션에 따라 해당 분석 단계를 수행하고 결과 파일을 저장함.
    """
    ap = argparse.ArgumentParser(description="S4 평가 분할 생성")
    ap.add_argument("--tag", default="", help="민감도 분석 전처리 꼬리표")
    args = ap.parse_args()

    src = C.OUT_DIR / f"units{args.tag}.csv"
    if not src.exists():
        sys.exit(f"[오류] {src.relative_to(C.ROOT)} 가 없습니다. 먼저 python code/src/preprocess.py 를 실행해 주세요.")
    u = pd.read_csv(src)
    print("=" * 64)
    print(f"S4 평가 설계  (입력: {src.name}, {len(u):,}샷, 런 {u['run'].nunique()}개)")
    print("=" * 64)

    # ---- 누수 점검: 입력 변수 목록에 정답·순서·식별 정보가 섞이지 않았는가
    leak = [c for c in C.FEATURES if c in C.LEAK_COLS]
    check(not leak, f"입력 변수 {len(C.FEATURES)}개에 런 번호·Shot·id·불량 열 없음" + (f" → {leak}" if leak else ""))

    # ---- P1
    print("\n[P1] 그룹 분할 (시드 6 × 5폴드)")
    p1 = make_p1(u)
    sp = pd.concat([u[["row_id", "run", "grp", "y"]], p1], axis=1)
    sp["p2_fold"] = u["run"]                      # P2: 평가 런 = 자기 런
    for seed in C.P1_SEEDS:
        col = f"p1_s{seed}"
        cross = int((sp.groupby("grp")[col].nunique() > 1).sum())
        rates = sp.groupby(col)["y"].mean()
        check(cross == 0 and (sp[col] >= 0).all(),
              f"seed {seed}: 학습·평가에 걸친 그룹 {cross}개, 폴드별 불량률 "
              f"{rates.min():.3f}~{rates.max():.3f}, 폴드 크기 {sp[col].value_counts().min()}~{sp[col].value_counts().max()}")

    # ---- 분할 지문: 팀원끼리 같은 분할인지 한 줄로 비교
    fp = hashlib.sha256(np.ascontiguousarray(p1.to_numpy(dtype=np.int64)).tobytes()).hexdigest()[:12]
    if args.tag == "":
        check(fp == C.EXPECTED["p1_fingerprint"],
              f"분할 지문 {fp} (기대값 {C.EXPECTED['p1_fingerprint']}) — 다르면 requirements.txt 버전 확인")
    else:
        print(f"  분할 지문 {fp}")

    # ---- P2
    print("\n[P2] 새 런 (leave-one-run-out)")
    cross = int((u.groupby("grp")["run"].nunique() > 1).sum())
    check(cross == 0, f"두 런에 걸친 그룹 {cross}개 (0이면 P2에서도 같은 공정값이 학습·평가에 동시에 없음)")
    for r, g in u.groupby("run"):
        print(f"    평가 런 {r}: {len(g):,}샷, 불량률 {g['y'].mean():.3f} / 학습 {len(u) - len(g):,}샷")

    # ---- P3 배치
    print("\n[P3] 연속 배치")
    bt = make_batches(u, sp)
    yb = bt.merge(u[["row_id", "y"]], on="row_id")
    summ = (yb.groupby(["protocol", "batch_shots", "batch_id"])
              .agg(n=("y", "size"), d=("y", "sum")).reset_index()
              .groupby(["protocol", "batch_shots"])
              .agg(batches=("n", "size"), shots_per_batch=("n", "first"), with_defect=("d", lambda x: int((x > 0).sum()))))
    print("    " + summ.to_string().replace("\n", "\n    "))
    print(f"    (P1의 seed는 6개 합계. 본 분석은 batch_shots = {C.MAIN_BATCH_SHOTS}, 나머지는 민감도용)")
    print("    불량이 0개인 배치는 발견율을 계산할 수 없으므로 분석 단계에서 NA로 기록")

    # ---- 저장
    sp_path = C.OUT_DIR / f"splits{args.tag}.csv"
    bt_path = C.OUT_DIR / f"batches{args.tag}.csv"
    sp.to_csv(sp_path, index=False)
    bt.to_csv(bt_path, index=False)
    print(f"\n저장: {sp_path.relative_to(C.ROOT)}  ({len(sp):,}행 × {sp.shape[1]}열)")
    print(f"저장: {bt_path.relative_to(C.ROOT)}  ({len(bt):,}행)")
    print("\n사용 예 (다음 단계 코드에서):")
    print("    te = splits['p1_s0'] == 2          # seed 0, 3번째 폴드의 평가 샷")
    print("    tr = ~te")
    print("    te = splits['p2_fold'] == 4        # P2: 런 4가 평가, 나머지가 학습")


if __name__ == "__main__":
    main()
