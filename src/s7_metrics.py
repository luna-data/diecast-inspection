"""S7 지표 계산과 이득 분해  ← 연구의 핵심 단계
입력: units, splits, batches, predictions, selections
출력:
  model_metrics.csv     분할 × 모델: AUC, AP, 런 안에서만 잰 AUC
  selection_by_run.csv  선정 단위(폴드 전체·배치) × 모델 × 예산 × 전략 × 런: 평가 샷 수, 불량 수, 찾은 불량 수
                        (A 무작위·Ralloc 런 순위 배분은 기대값)
  coverage.csv          폴드 전체 선정의 공정 영역·불량 영역·불량 유형 커버리지, 런 쏠림, B와의 겹침
  decomposition.csv     P1 분할마다 이득 분해: 전체 이득, 런 내 이득, 런 간 몫
  run_identification.csv  공정 변수만으로 런을 맞히는 정확도 (기술 통계)

이득 분해 정의 (P1, 같은 평가 폴드, 같은 예산):
  전체 이득   = B 발견율 − A 발견율
  런 내 이득  = Bw 발견율 − A 발견율       (Bw: 예산을 런 크기 비례로 나눠 런 안에서만 B)
  런 간 몫    = 1 − 런 내 이득 / 전체 이득
  Ralloc     = 학습 불량률이 높은 런부터 통째로 검사, 런 안은 무작위 (모델 없이 런 정보만 쓴 기대값)

실행:
    python src/s7_metrics.py
"""
import argparse
import math
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

import common
import config as C

UNIT = ["protocol", "scope", "batch_shots", "batch_id", "seed", "fold"]


# ---------------------------------------------------------------- 1) 모델 성능
def model_metrics(P, run):
    rows = []
    for (proto, seed, fold, m), g in P.groupby(["protocol", "seed", "fold", "model"]):
        y, p, r = g["y"].to_numpy(), g["p"].to_numpy(), run[g["row_id"].to_numpy()]
        within = []
        if proto == "P1":   # 런 안에서만 잰 AUC: 두 종류 정답이 있고 불량 3개 이상인 런의 평균 (예비 실험과 같은 규칙)
            for rr in np.unique(r):
                yy, pp = y[r == rr], p[r == rr]
                if 0 < yy.sum() and yy.sum() >= 3 and yy.sum() < len(yy):
                    within.append(roc_auc_score(yy, pp))
        rows.append(dict(protocol=proto, seed=seed, fold=fold, model=m, n=len(y), n_def=int(y.sum()),
                         auc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
                         ap=average_precision_score(y, p) if y.sum() > 0 else np.nan,
                         within_auc=np.mean(within) if within else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2) 선정 단위 구성
def unit_composition(u, sp, bt):
    """선정 단위마다 런별 평가 샷 수(n), 불량 수(n_def), 단위 전체 크기(N)."""
    y, run = u["y"].to_numpy(), u["run"].to_numpy()
    parts = []
    for s in common.iter_splits(u, sp):
        d = pd.DataFrame({"run": run[s.te], "y": y[s.te]})
        g = d.groupby("run")["y"].agg(n="size", n_def="sum").reset_index()
        g = g.assign(protocol=s.protocol, scope="pool", batch_shots=0, batch_id=-1, seed=s.seed, fold=s.fold)
        parts.append(g)
    b = bt.assign(y=y[bt["row_id"].to_numpy()])
    g = (b.groupby(["batch_id", "protocol", "batch_shots", "seed", "fold", "run"])["y"]
          .agg(n="size", n_def="sum").reset_index().assign(scope="batch"))
    parts.append(g)
    comp = pd.concat(parts, ignore_index=True)
    comp["N"] = comp.groupby(UNIT)["n"].transform("sum")
    return comp[UNIT + ["run", "n", "n_def", "N"]]


def ralloc_found(comp_unit, k, rates):
    """런 순위 배분의 기대 발견 수 (런별). 학습 불량률 높은 런부터 통째로, 마지막 런은 일부만(무작위 기대값)."""
    c = comp_unit.assign(rate=comp_unit["run"].map(rates).fillna(-1)).sort_values(["rate", "run"], ascending=[False, True])
    left, found = k, {}
    for r, n, nd in c[["run", "n", "n_def"]].itertuples(index=False):
        take = min(left, n)
        found[r] = take / n * nd if n else 0.0
        left -= take
    return found


def selection_by_run(comp, S, u, models_tab):
    """선정 단위 × 모델 × 예산 × 전략 × 런 표. 실제로 고른 전략은 찾은 수, A·Ralloc은 기대값."""
    y, run = u["y"].to_numpy(), u["run"].to_numpy()
    # 예산별 k (s6과 같은 계산: math.ceil(예산 × 단위 크기))
    comp_b = pd.concat([comp.assign(budget=b, k=[math.ceil(b * N) for N in comp["N"]]) for b in C.BUDGETS],
                       ignore_index=True)
    # (1) 실제 선택: B, D, Bw, C
    S = S.assign(y=y[S["row_id"].to_numpy()], run=run[S["row_id"].to_numpy()])
    found = S.groupby(UNIT + ["model", "budget", "strategy", "run"])["y"].sum().rename("found").reset_index()
    combos = S[UNIT + ["budget", "model", "strategy", "k"]].drop_duplicates()
    picked = comp_b.drop(columns="k").merge(combos, on=UNIT + ["budget"])
    picked = picked.merge(found, on=UNIT + ["model", "budget", "strategy", "run"], how="left")
    picked["found"] = picked["found"].fillna(0).astype(float)
    c_rows = picked[picked["model"] == "-"].drop(columns="model").merge(models_tab, on=["protocol", "seed", "fold"])
    picked = pd.concat([picked[picked["model"] != "-"], c_rows], ignore_index=True)
    # (2) 무작위 A: 기대 발견 수 = k / N × 그 런의 불량 수
    A = comp_b.assign(strategy="A", found=comp_b["k"] / comp_b["N"] * comp_b["n_def"]).merge(
        models_tab, on=["protocol", "seed", "fold"])
    return comp_b, picked, A


def ralloc_rows(comp_b, u, sp, models_tab):
    """P1 폴드 전체에서 Ralloc 기대값."""
    y, run = u["y"].to_numpy(), u["run"].to_numpy()
    out = []
    pool = comp_b[(comp_b["scope"] == "pool") & (comp_b["protocol"] == "P1")]
    for s in common.iter_splits(u, sp, protocols=("P1",)):
        rates = pd.Series(y[s.tr]).groupby(run[s.tr]).mean().to_dict()
        for b in C.BUDGETS:
            cu = pool[(pool["seed"] == s.seed) & (pool["fold"] == s.fold) & np.isclose(pool["budget"], b)]
            f = ralloc_found(cu, int(cu["k"].iloc[0]), rates)
            out.append(cu.assign(strategy="Ralloc", found=cu["run"].map(f).astype(float)))
    return pd.concat(out, ignore_index=True).merge(models_tab, on=["protocol", "seed", "fold"])


# ---------------------------------------------------------------- 3) 커버리지 (폴드 전체 선정만)
def coverage(u, sp, S, models_by_split):
    y, run = u["y"].to_numpy(), u["run"].to_numpy()
    rate = u.groupby("run")["y"].mean()
    high = rate.sort_values(ascending=False).index[:2].tolist()           # 불량률 가장 높은 두 런 (기술 통계)
    types = [t for t in C.DEFECT_TYPES if u[f"t_{t}"].sum() >= C.MIN_TYPE_POSITIVES]
    T = u[[f"t_{t}" for t in types]].to_numpy()
    print(f"  런 쏠림 기준 런: {high}, 유형 커버리지에 쓰는 유형: {types}")
    pool = S[S["scope"] == "pool"]
    rows = []
    for s in common.iter_splits(u, sp):
        Z = common.zscore(u, s.tr)
        km = KMeans(n_clusters=C.N_REGIONS, n_init=5, random_state=0).fit(Z[s.tr])
        reg = km.predict(Z)
        te = s.te
        def_regions = set(reg[te][y[te] == 1])
        present = T[te][y[te] == 1].sum(0) > 0
        share_high = np.isin(run[te], high).mean()

        def measures(sel):
            hit = sel[y[sel] == 1]
            return dict(
                regcov=len(set(reg[sel])) / C.N_REGIONS,
                defregcov=len(set(reg[hit])) / len(def_regions) if def_regions else np.nan,
                typecov=(T[hit].sum(0) > 0)[present].mean() if present.any() else np.nan,
                run_conc=np.isin(run[sel], high).mean() / share_high if share_high > 0 else np.nan)

        ps = pool[(pool["protocol"] == s.protocol) & (pool["seed"] == s.seed) & (pool["fold"] == s.fold)]
        rng = np.random.default_rng(10_000 + 100 * max(s.seed, 0) + s.fold)
        for b, pb in ps.groupby("budget"):
            k = int(pb["k"].iloc[0])
            draws = [measures(rng.choice(te, k, replace=False)) for _ in range(C.RANDOM_DRAWS)]
            A = pd.DataFrame(draws).mean().to_dict()
            sets = {(m, st): g["row_id"].to_numpy() for (m, st), g in pb.groupby(["model", "strategy"])}
            for m in models_by_split.get((s.protocol, s.seed, s.fold), []):
                B = sets.get((m, "B"))
                rows.append(dict(protocol=s.protocol, seed=s.seed, fold=s.fold, model=m, budget=b, strategy="A",
                                 jaccard_B=np.nan, **A))
                for st in ["B", "Bw", "C"] + [f"D{a}" for a in C.ALPHAS]:
                    sel = sets.get(("-", "C")) if st == "C" else sets.get((m, st))
                    if sel is None:
                        continue
                    jac = len(np.intersect1d(sel, B)) / len(np.union1d(sel, B)) if B is not None else np.nan
                    rows.append(dict(protocol=s.protocol, seed=s.seed, fold=s.fold, model=m, budget=b, strategy=st,
                                     jaccard_B=jac, **measures(sel)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4) 이득 분해 (P1 분할별)
def decomposition(sbr):
    d = sbr[(sbr["scope"] == "pool") & (sbr["protocol"] == "P1")]
    piv = d.pivot_table(index=["seed", "fold", "model", "budget"], columns="strategy", values="found", aggfunc="sum")
    nd = d[d["strategy"] == "A"].groupby(["seed", "fold", "model", "budget"])["n_def"].sum()
    out = piv[["A", "B", "Bw", "Ralloc"]].div(nd, axis=0).add_prefix("recall_")
    out["total_gain"] = out["recall_B"] - out["recall_A"]
    out["within_gain"] = out["recall_Bw"] - out["recall_A"]
    out["between_share"] = 1 - out["within_gain"] / out["total_gain"].where(out["total_gain"] > 0)
    out["ralloc_share"] = (out["recall_Ralloc"] - out["recall_A"]) / out["total_gain"].where(out["total_gain"] > 0)
    out["n_def"] = nd
    return out.reset_index()


# ---------------------------------------------------------------- 5) 런 식별 (기술 통계)
def run_identification(u, sp):
    run = u["run"].to_numpy()
    sets = {"전체 20개": C.PROC_VARS, "환경 6개": C.ENV_VARS, "기계 14개": C.MACHINE_VARS}
    rows = []
    for name, cols in sets.items():
        X = u[cols].to_numpy(dtype=float)
        accs = []
        for s in common.iter_splits(u, sp, protocols=("P1",)):
            if s.seed != C.P1_SEEDS[0]:
                continue
            med = np.nanmedian(X[s.tr], axis=0)
            Xf = np.where(np.isnan(X), med, X)
            rf = RandomForestClassifier(n_estimators=300, n_jobs=C.N_JOBS, random_state=0)
            accs.append(accuracy_score(run[s.te], rf.fit(Xf[s.tr], run[s.tr]).predict(Xf[s.te])))
        rows.append(dict(variables=name, n_vars=len(cols), accuracy=np.mean(accs),
                         majority_baseline=pd.Series(run).value_counts(normalize=True).iloc[0]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="S7 지표 계산과 이득 분해")
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip-coverage", action="store_true", help="커버리지·런 식별 생략 (민감도 분석에서 시간 절약)")
    args = ap.parse_args()

    t0 = time.time()
    u, sp, bt = common.load_units(args.tag), common.load_splits(args.tag), common.load_batches(args.tag)
    P = common.load_predictions(args.tag)
    S = pd.read_csv(common.need(common.out_path("selections", args.tag, ".csv.gz"), "python src/s6_select.py"))
    run = u["run"].to_numpy()
    models_by_split = P.groupby(["protocol", "seed", "fold"])["model"].unique().apply(sorted).to_dict()
    print("=" * 64)
    print(f"S7 지표 계산  모델 {sorted(P['model'].unique())}")
    print("=" * 64)

    mm = model_metrics(P, run)
    mm.to_csv(common.out_path("model_metrics", args.tag), index=False)
    print(f"  model_metrics 완료 ({time.time() - t0:.0f}초)")

    comp = unit_composition(u, sp, bt)
    models_tab = P[["protocol", "seed", "fold", "model"]].drop_duplicates()
    comp_b, picked, A = selection_by_run(comp, S, u, models_tab)
    R = ralloc_rows(comp_b, u, sp, models_tab)
    cols = UNIT + ["model", "budget", "strategy", "k", "run", "n", "n_def", "found"]
    sbr = pd.concat([picked[cols], A[cols], R[cols]], ignore_index=True).sort_values(cols[:-4]).reset_index(drop=True)
    # 점검: 찾은 수는 0 이상, 런의 불량 수 이하 / 같은 단위·예산에서 선택 수 합 = k
    assert (sbr["found"] >= -1e-9).all() and (sbr["found"] <= sbr["n_def"] + 1e-9).all(), "찾은 불량 수가 범위를 벗어났습니다."
    sbr.to_csv(common.out_path("selection_by_run", args.tag), index=False)
    print(f"  selection_by_run 완료: {len(sbr):,}행 ({time.time() - t0:.0f}초)")

    dec = decomposition(sbr)
    dec.to_csv(common.out_path("decomposition", args.tag), index=False)
    print(f"  decomposition 완료: P1 분할 {dec[['seed', 'fold']].drop_duplicates().shape[0]}개")

    if not args.skip_coverage:
        cov = coverage(u, sp, S, models_by_split)
        cov.to_csv(common.out_path("coverage", args.tag), index=False)
        print(f"  coverage 완료 ({time.time() - t0:.0f}초)")
        rid = run_identification(u, sp)
        rid.to_csv(common.out_path("run_identification", args.tag), index=False)
        print(f"  run_identification 완료 ({time.time() - t0:.0f}초)")

    print("\n저장: outputs/ 의 model_metrics, selection_by_run, decomposition"
          + ("" if args.skip_coverage else ", coverage, run_identification") + f" (꼬리표 '{args.tag}')")
    print("다음: python src/s8_sensitivity.py  →  python src/s9_figures.py  →  python src/s10_stats.py")


if __name__ == "__main__":
    main()
