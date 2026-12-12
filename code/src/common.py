"""
- 평가 분할, 예측 파일 검증, 지표 집계와 부트스트랩 함수를 제공함.
- 평가 샷의 정답과 위험점수는 분할·모델·row_id 키로 연결함.
- 완성된 모델 예측만 후속 선정과 지표 계산에 포함함.
"""
import sys
from collections import namedtuple

import numpy as np
import pandas as pd

import config as C

try:  # Windows 터미널 한글 출력
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ====================================================================== 파일 읽기
def out_path(stem, tag="", ext=".csv"):
    """
    - 출력 항목명·민감도 꼬리표·확장자로 outputs 경로를 구성함.
    """
    return C.OUT_DIR / f"{stem}{tag}{ext}"


def need(path, hint):
    """
    - 입력 파일 존재 여부를 확인함.
    - 파일 부재 시 선행 실행 단계를 출력하고 종료함.
    """
    if not path.exists():
        sys.exit(f"\n[오류] {path.relative_to(C.ROOT)} 가 없습니다.\n→ 먼저 실행: {hint}\n")
    return path


def load_units(tag=""):
    """
    - 전처리 자료를 읽고 row_id와 행 위치의 일치 여부를 확인함.
    """
    u = pd.read_csv(need(out_path("units", tag), f"python code/src/preprocess.py  (꼬리표 {tag or '없음'})"))
    assert (u["row_id"].to_numpy() == np.arange(len(u))).all(), "units.csv의 row_id가 0부터 차례대로가 아닙니다."
    return u


def load_splits(tag=""):
    """
    - 지정된 전처리 설정의 P1·P2 분할 정보를 읽음.
    """
    hint = f"python code/src/make_splits.py --tag {tag}" if tag else "python code/src/make_splits.py"
    return pd.read_csv(need(out_path("splits", tag), hint))


def load_batches(tag=""):
    """
    - 지정된 전처리 설정의 배치별 평가 샷 목록을 읽음.
    """
    hint = f"python code/src/make_splits.py --tag {tag}" if tag else "python code/src/make_splits.py"
    return pd.read_csv(need(out_path("batches", tag), hint))


def load_predictions(tag="", models=None):
    """
    - CPU 결과와 존재하는 TabPFN 결과를 합쳐 읽음.
    - 실제 평가 설계에 필요한 모든 분할의 완성 여부를 확인함.
    - 샷 목록·정답·점수 검증을 통과한 모델의 예측표를 반환함.
    """
    parts = [pd.read_csv(need(out_path("predictions_cpu", tag), "python code/src/s5_scores.py"))]
    gpu = out_path("predictions_tabpfn", tag)
    if gpu.exists():
        parts.append(pd.read_csv(gpu))
    P = pd.concat(parts, ignore_index=True)
    if models:
        P = P[P["model"].isin(models)]
    # 파일에 있는 분할 수 대신 실제 평가 설계와 샷 목록을 대조한다.
    u, sp = load_units(tag), load_splits(tag)
    expected = list(iter_splits(u, sp))
    keep = []
    for model, predictions in P.groupby("model", sort=False):
        required = [s for s in expected if model != "RunRate" or s.protocol == "P1"]
        complete = complete_prediction_splits(predictions, u, sp)
        keys = {(s.protocol, s.seed, s.fold, model) for s in required}
        if complete != keys:
            print(f"  [주의] {model}: 평가 설계와 일치하는 완성된 분할 "
                  f"{len(complete & keys)}/{len(keys)}개 → 이번 계산에서 제외")
            continue
        keep.append(predictions)
    if not keep:
        raise ValueError("완성된 예측 결과가 없습니다. 점수 계산 단계를 완료하세요.")
    return pd.concat(keep, ignore_index=True)



# ====================================================================== 분할
Split = namedtuple("Split", "protocol seed fold tr te")


def iter_splits(u, sp, protocols=("P1", "P2"), quick=False):
    """
    - 분할표에서 학습·평가 row_id를 추출함.
    - P1은 시드와 폴드별로, P2는 제외 구간별로 반환함.
    - quick 설정은 각 평가 환경의 첫 분할만 선택함.
    """
    ids = u["row_id"].to_numpy()
    if "P1" in protocols:
        for seed in C.P1_SEEDS[:1] if quick else C.P1_SEEDS:
            col = sp[f"p1_s{seed}"].to_numpy()
            for f in range(1 if quick else C.P1_FOLDS):
                yield Split("P1", seed, f, ids[col != f], ids[col == f])
    if "P2" in protocols:
        runs = sorted(sp["p2_fold"].unique())
        for r in runs[:1] if quick else runs:
            col = sp["p2_fold"].to_numpy()
            yield Split("P2", -1, int(r), ids[col != r], ids[col == r])


def complete_prediction_splits(predictions, u, sp):
    """
    - 각 분할의 평가 row_id를 예상 샷 목록과 대조함.
    - 중복·누락·라벨 불일치·비유한 점수가 없는 분할 키를 반환함.
    """
    expected = {(s.protocol, s.seed, s.fold): s.te for s in iter_splits(u, sp)}
    complete = set()
    for key, group in predictions.groupby(["protocol", "seed", "fold", "model"]):
        ids = expected.get(key[:3])
        if ids is None or len(group) != len(ids):
            continue
        ordered = group.sort_values("row_id")
        if not np.array_equal(ordered["row_id"].to_numpy(), np.sort(ids)):
            continue
        labels = u.set_index("row_id").loc[ordered["row_id"], "y"].to_numpy()
        if np.array_equal(ordered["y"].to_numpy(), labels) and np.isfinite(ordered["p"]).all():
            complete.add(key)
    return complete


def zscore(u, tr):
    """
    - 공정값 결측을 학습 샷의 중앙값으로 대체함.
    - 학습 샷의 평균·표준편차로 전체 후보를 변환함.
    - 거리 기반 선정과 영역 분석에 사용하는 표준화 배열을 반환함.
    """
    X = u[C.PROC_VARS].to_numpy(dtype=float)
    med = np.nanmedian(X[tr], axis=0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def pred_table(P, n):
    """
    - 예측표를 평가 분할·모델별 row_id 인덱스 배열로 변환함.
    - 해당 분할의 평가 샷이 아닌 위치는 NaN으로 유지함.
    """
    out = {}
    for key, g in P.groupby(["protocol", "seed", "fold", "model"]):
        arr = np.full(n, np.nan)
        arr[g["row_id"].to_numpy()] = g["p"].to_numpy()
        out[key] = arr
    return out


# ====================================================================== 요약·부트스트랩
def boot(piv, nd, fn, n_boot=None, seed=0):
    """
    - 행이 구간 또는 평가 분할인 전략별 발견 수 표를 입력받음.
    - 같은 클러스터 인덱스로 발견 수와 전체 불량 수를 함께 복원추출함.
    - 합산한 발견 수·불량 수에 지표 함수를 적용함.
    - 전체 추정값과 부트스트랩 95% 구간을 반환함.
    """
    n_boot = n_boot or C.N_BOOT
    cols = list(piv.columns)
    F, N = piv.to_numpy(dtype=float), nd.reindex(piv.index).to_numpy(dtype=float)
    est = fn(dict(zip(cols, F.sum(0))), N.sum())
    rng = np.random.default_rng(seed)
    # 같은 클러스터 인덱스로 발견 수와 불량 수를 함께 추출함.
    idx = rng.integers(0, len(N), size=(n_boot, len(N)))
    vals = np.array([fn(dict(zip(cols, F[i].sum(0))), N[i].sum()) for i in idx], dtype=float)
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(vals, [2.5, 97.5]) if np.isfinite(vals).any() else (np.nan, np.nan)
    return est, lo, hi


def safe_div(a, b):
    """
    - 분모가 0이거나 유한하지 않으면 NaN을 반환함.
    """
    return a / b if b not in (0, 0.0) and np.isfinite(b) else np.nan


# 지표 정의: 이름 → (사용할 범위, 부트스트랩 묶음, 계산식). s = 전략별 찾은 불량 수 합, n = 전체 불량 수 합
#
# 부트스트랩 묶음을 지표마다 다르게 쓰는 이유:
#   - 'run'  : 런 안에서 생기는 이득(런 내 이득, 연속 배치 이득, 새 런 이득)은 "다른 런에서도 그런가"가
#              관심이므로 런 6개를 복원추출한다 (런 단위 부트스트랩).
#   - 'split': P1 평가 분할을 복원추출하여 분할에 따른 결과 변동을 계산함.
# 동일 샷을 공유하는 반복 분할의 구간은 새 생산구간 전체의 불확실성과 구분함.
QUANTITIES = {
    "P1_recall_A":      ("pool_P1", "split", lambda s, n: s["A"] / n),
    "P1_recall_B":      ("pool_P1", "split", lambda s, n: s["B"] / n),
    "P1_recall_Bw":     ("pool_P1", "run",   lambda s, n: s["Bw"] / n),
    "P1_recall_Ralloc": ("pool_P1", "split", lambda s, n: s["Ralloc"] / n),
    "P1_total_gain":    ("pool_P1", "split", lambda s, n: (s["B"] - s["A"]) / n),
    "P1_within_gain":   ("pool_P1", "run",   lambda s, n: (s["Bw"] - s["A"]) / n),
    "P1_between_share": ("pool_P1", "split", lambda s, n: safe_div(s["B"] - s["Bw"], s["B"] - s["A"])),
    "P1_ralloc_share":  ("pool_P1", "split", lambda s, n: safe_div(s["Ralloc"] - s["A"], s["B"] - s["A"])),
    "P1_D2_minus_B":    ("pool_P1", "split", lambda s, n: (s["D2"] - s["B"]) / n),
    "P3_recall_A":      ("batch_P1", "run",  lambda s, n: s["A"] / n),
    "P3_recall_B":      ("batch_P1", "run",  lambda s, n: s["B"] / n),
    "P3_gain":          ("batch_P1", "run",  lambda s, n: (s["B"] - s["A"]) / n),
    "P3_D2_minus_B":    ("batch_P1", "run",  lambda s, n: (s["D2"] - s["B"]) / n),
    "P2_recall_B":      ("batch_P2", "run",  lambda s, n: s["B"] / n),
    "P2_gain":          ("batch_P2", "run",  lambda s, n: (s["B"] - s["A"]) / n),
    "P2_D5_minus_B":    ("batch_P2", "run",  lambda s, n: (s["D5"] - s["B"]) / n),
}
CI_METHOD = {"run": "런 단위 부트스트랩", "split": "P1 분할 단위 부트스트랩"}


def scope_rows(sel, scope_key, budget, batch_shots):
    """
    - 전체 폴드·배치 범위와 평가 환경·검사율에 해당하는 결과를 추출함.
    - 배치 범위에서는 명목 배치 크기를 추가로 제한함.
    """
    scope, protocol = scope_key.split("_")
    d = sel[(sel["scope"] == scope) & (sel["protocol"] == protocol) & np.isclose(sel["budget"], budget)]
    if scope == "batch":
        d = d[d["batch_shots"] == batch_shots]
    return d


def summarize(tag="", budget=None, batch_shots=None, with_ci=False, models=None):
    """
    - 모델·지표별 평가 범위와 부트스트랩 단위를 적용함.
    - 발견율은 발견 수 합을 전체 불량 수 합으로 나누어 집계함.
    - ROC-AUC·AP는 평가 분할별 값의 평균으로 집계함.
    - 추정값·95% 구간·구간 계산 방법을 담은 표를 반환함.
    """
    budget = budget if budget is not None else C.MAIN_BUDGET
    batch_shots = batch_shots or C.MAIN_BATCH_SHOTS
    sel = pd.read_csv(need(out_path("selection_by_run", tag), "python code/src/s7_metrics.py"))
    mm = pd.read_csv(need(out_path("model_metrics", tag), "python code/src/s7_metrics.py"))
    models = models or [m for m in sel["model"].unique()]
    rows = []
    for m in models:
        sm = sel[sel["model"] == m]
        for q, (scope_key, cluster, fn) in QUANTITIES.items():
            d = scope_rows(sm, scope_key, budget, batch_shots)
            if d.empty:
                continue
            idx = "run" if cluster == "run" else ["seed", "fold"]
            piv = d.pivot_table(index=idx, columns="strategy", values="found", aggfunc="sum")
            # 전략별 분모의 중복 합산을 방지하도록 B의 평가 불량 수를 한 번만 집계함.
            nd = d[d["strategy"] == "B"].groupby(idx)["n_def"].sum()
            need_cols = {"pool_P1": ["A", "B", "Bw", "Ralloc", "D2"], "batch_P1": ["A", "B", "D2"],
                         "batch_P2": ["A", "B", "D5"]}[scope_key]
            if any(c not in piv.columns for c in need_cols) or nd.sum() == 0:
                continue
            if with_ci:
                est, lo, hi = boot(piv, nd, fn)
            else:
                est, lo, hi = fn(dict(piv.sum()), nd.sum()), np.nan, np.nan
            rows.append(dict(model=m, quantity=q, estimate=est, ci_low=lo, ci_high=hi,
                             ci_method=CI_METHOD[cluster] if with_ci else ""))
        g = mm[mm["model"] == m]
        for proto, col, name in [("P1", "auc", "P1_AUC"), ("P1", "ap", "P1_AP"), ("P1", "within_auc", "P1_within_run_AUC"),
                                 ("P2", "auc", "P2_AUC"), ("P2", "ap", "P2_AP")]:
            v = g.loc[g["protocol"] == proto, col].dropna().to_numpy()
            if len(v) == 0:
                continue
            lo = hi = np.nan
            if with_ci:   # 평균의 부트스트랩 (P1: 분할 30개, P2: 런 6개)
                rng = np.random.default_rng(0)
                bs = v[rng.integers(0, len(v), size=(C.N_BOOT, len(v)))].mean(axis=1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(model=m, quantity=name, estimate=v.mean(), ci_low=lo, ci_high=hi,
                             ci_method=("P1 분할 단위 부트스트랩" if proto == "P1" else "런 단위 부트스트랩") if with_ci else ""))
    return pd.DataFrame(rows)


# ====================================================================== 그림 공통
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # 런 0~5 (색 검증 통과)
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"


def setup_matplotlib():
    """
    - 사용 가능한 한글 글꼴과 공통 그림 서식을 설정함.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
        if name in have:
            plt.rcParams["font.family"] = name
            break
    else:
        print("  [주의] 한글 글꼴을 찾지 못했습니다. 그림의 한글이 네모로 보이면 맑은 고딕/나눔고딕을 설치하세요.")
    plt.rcParams.update({
        "axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    return plt
