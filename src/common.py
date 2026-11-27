"""S5~S10 스크립트가 같이 쓰는 함수 모음.

직접 실행하는 파일이 아니다. 다른 스크립트가 `import common`으로 불러 쓴다.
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
    """outputs/<stem><tag><ext> 경로. 예: out_path('metrics', '_keepdup')"""
    return C.OUT_DIR / f"{stem}{tag}{ext}"


def need(path, hint):
    """파일이 없으면 무엇을 먼저 실행해야 하는지 알려주고 멈춘다."""
    if not path.exists():
        sys.exit(f"\n[오류] {path.relative_to(C.ROOT)} 가 없습니다.\n→ 먼저 실행: {hint}\n")
    return path


def load_units(tag=""):
    u = pd.read_csv(need(out_path("units", tag), f"python src/preprocess.py  (꼬리표 {tag or '없음'})"))
    assert (u["row_id"].to_numpy() == np.arange(len(u))).all(), "units.csv의 row_id가 0부터 차례대로가 아닙니다."
    return u


def load_splits(tag=""):
    hint = f"python src/make_splits.py --tag {tag}" if tag else "python src/make_splits.py"
    return pd.read_csv(need(out_path("splits", tag), hint))


def load_batches(tag=""):
    hint = f"python src/make_splits.py --tag {tag}" if tag else "python src/make_splits.py"
    return pd.read_csv(need(out_path("batches", tag), hint))


def load_predictions(tag="", models=None):
    """CPU 결과(predictions_cpu)와 GPU 결과(predictions_tabpfn)를 합쳐 읽는다. GPU 결과는 없어도 됨."""
    parts = [pd.read_csv(need(out_path("predictions_cpu", tag), "python src/s5_scores.py"))]
    gpu = out_path("predictions_tabpfn", tag)
    if gpu.exists():
        parts.append(pd.read_csv(gpu))
    P = pd.concat(parts, ignore_index=True)
    if models:
        P = P[P["model"].isin(models)]
    # 분할이 덜 끝난 모델(예: TabPFN을 중간에 멈춤)은 다른 모델과 공정하게 비교할 수 없으므로 뺀다
    sp = P[["protocol", "seed", "fold", "model"]].drop_duplicates()
    full = sp.groupby("protocol")[["seed", "fold"]].apply(lambda d: len(d.drop_duplicates()))
    drop = []
    for m, d in sp.groupby("model"):
        cnt = d["protocol"].value_counts()
        protos = ["P1"] if m == "RunRate" else list(full.index)   # 런 기준선은 P2에서 정의되지 않음
        if any(cnt.get(p, 0) < full[p] for p in protos):
            drop.append(m)
            print(f"  [주의] {m}: 끝난 분할 {len(d)}개 (전체 {int(full[protos].sum())}개) → 이번 계산에서 제외. "
                  "s5_tabpfn.py를 다시 실행하면 이어서 채웁니다.")
    return P[~P["model"].isin(drop)]


# ====================================================================== 분할
Split = namedtuple("Split", "protocol seed fold tr te")


def iter_splits(u, sp, protocols=("P1", "P2"), quick=False):
    """학습/평가 row_id 묶음을 차례로 돌려준다.

    P1: seed 0~5 × fold 0~4 (30개) / P2: 런 하나씩 평가 (6개, seed = -1, fold = 평가 런 번호)
    quick=True면 P1 seed 0 fold 0, P2 첫 런만 (코드 점검용)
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


def zscore(u, tr):
    """공정 변수 20개를 학습 데이터 기준으로 표준화 (결측은 학습 중앙값으로 채움). 거리·영역 계산용."""
    X = u[C.PROC_VARS].to_numpy(dtype=float)
    med = np.nanmedian(X[tr], axis=0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def pred_table(P, n):
    """{(protocol, seed, fold, model): row_id 위치에 점수가 들어간 길이 n 배열} 사전."""
    out = {}
    for key, g in P.groupby(["protocol", "seed", "fold", "model"]):
        arr = np.full(n, np.nan)
        arr[g["row_id"].to_numpy()] = g["p"].to_numpy()
        out[key] = arr
    return out


# ====================================================================== 요약·부트스트랩
def boot(piv, nd, fn, n_boot=None, seed=0):
    """묶음(클러스터) 부트스트랩.

    piv: 행 = 묶음(런 또는 P1 분할), 열 = 전략, 값 = 찾은 불량 수 합계 / nd: 묶음별 불량 수 합계
    fn(s, n): s = {전략: 찾은 수 합}, n = 불량 수 합 → 숫자 하나
    묶음을 복원추출해 fn을 다시 계산하고 2.5%·97.5% 분위수를 95% 구간으로 쓴다.
    """
    n_boot = n_boot or C.N_BOOT
    cols = list(piv.columns)
    F, N = piv.to_numpy(dtype=float), nd.reindex(piv.index).to_numpy(dtype=float)
    est = fn(dict(zip(cols, F.sum(0))), N.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(N), size=(n_boot, len(N)))
    vals = np.array([fn(dict(zip(cols, F[i].sum(0))), N[i].sum()) for i in idx], dtype=float)
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(vals, [2.5, 97.5]) if np.isfinite(vals).any() else (np.nan, np.nan)
    return est, lo, hi


def safe_div(a, b):
    return a / b if b not in (0, 0.0) and np.isfinite(b) else np.nan


# 지표 정의: 이름 → (사용할 범위, 부트스트랩 묶음, 계산식). s = 전략별 찾은 불량 수 합, n = 전체 불량 수 합
#
# 부트스트랩 묶음을 지표마다 다르게 쓰는 이유:
#   - 'run'  : 런 안에서 생기는 이득(런 내 이득, 연속 배치 이득, 새 런 이득)은 "다른 런에서도 그런가"가
#              관심이므로 런 6개를 복원추출한다 (런 단위 부트스트랩).
#   - 'split': B 발견율·전체 이득·런 간 몫처럼 '여러 런이 섞인 구성' 자체가 결과를 만드는 지표는
#              런을 복원추출하면 런 구성이 바뀌어 지표의 뜻이 달라진다 (예비 점검에서 런 간 몫 구간이
#              −300%~+300%로 무의미하게 나옴). 그래서 P1 분할 30개를 복원추출한다 (분할 간 변동).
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
    scope, protocol = scope_key.split("_")
    d = sel[(sel["scope"] == scope) & (sel["protocol"] == protocol) & np.isclose(sel["budget"], budget)]
    if scope == "batch":
        d = d[d["batch_shots"] == batch_shots]
    return d


def summarize(tag="", budget=None, batch_shots=None, with_ci=False, models=None):
    """핵심 수치 표 (모델 × 지표). s8·s9·s10이 공통으로 쓴다."""
    budget = budget if budget is not None else C.MAIN_BUDGET
    batch_shots = batch_shots or C.MAIN_BATCH_SHOTS
    sel = pd.read_csv(need(out_path("selection_by_run", tag), "python src/s7_metrics.py"))
    mm = pd.read_csv(need(out_path("model_metrics", tag), "python src/s7_metrics.py"))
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
    """한글 글꼴(Windows: 맑은 고딕, macOS: AppleGothic)과 공통 스타일."""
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
