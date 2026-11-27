"""S9 시각화: 그림 3개 + 표 1 + 사례 분석
→ figures/fig1_gain_decomposition.png, fig2_run_concentration.png, fig3_process_map.png
→ outputs/table1.csv, outputs/case_study.txt

  그림 1 이득 분해   : 모델별 'P1 전체 이득 / P1 런 내 이득 / P3 연속 배치 이득 / P2 새 런 이득' (막대 + 런 단위 95% 구간)
                       점선 = 모델 없이 런 정보만 쓴 '런 순위 배분'의 이득
  그림 2 런 쏠림     : 런별 '평가 대상 비율 / B 선택 비율 / D2 선택 비율' (대표 모델, 예산 20%)
  그림 3 공정 조건 지도 : PCA 2차원. (a) 전체 샷을 런 색으로 (b) 한 평가 폴드에서 B·D2 선택 위치
  사례 분석 규칙 (보고서 S9): P1에서 B와 D2 선택이 가장 다른 폴드, P2에서 B가 무작위보다 가장 낮은 런

실행 (S7 다음, S8은 없어도 됨):
    python src/s9_figures.py
    python src/s9_figures.py --model TabPFN_v3.5    # 그림 2·3과 사례 분석의 대표 모델 바꾸기
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import common
import config as C

MODEL_ORDER = ["LR", "XGB", "TabPFN_v2", "TabPFN_v3.5"]
BAR_SERIES = [("P1_total_gain", "P1 전체 이득"), ("P1_within_gain", "P1 런 내 이득"),
              ("P3_gain", "P3 연속 배치 이득"), ("P2_gain", "P2 새 런 이득")]


def fig1(plt, summ, models):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.8 / len(BAR_SERIES)
    x = np.arange(len(models))
    for j, (q, label) in enumerate(BAR_SERIES):
        d = summ[summ["quantity"] == q].set_index("model").reindex(models)
        est, lo, hi = d["estimate"] * 100, d["ci_low"] * 100, d["ci_high"] * 100
        xs = x - 0.4 + width * (j + 0.5)
        ax.bar(xs, est, width * 0.9, color=common.RUN_COLORS[j], label=label, zorder=2)
        ax.errorbar(xs, est, yerr=[est - lo, hi - est], fmt="none", ecolor=common.INK2, elinewidth=0.8, capsize=2, zorder=3)
    tg = summ[(summ["quantity"] == "P1_recall_Ralloc")]["estimate"].mean() - summ[summ["quantity"] == "P1_recall_A"]["estimate"].mean()
    if np.isfinite(tg):
        ax.axhline(tg * 100, color=common.INK2, ls="--", lw=1, zorder=1)
        ax.text(len(models) - 0.45, tg * 100, " 런 순위 배분\n (모델 없음)", va="center", ha="left", fontsize=8, color=common.INK2)
    ax.axhline(0, color=common.INK2, lw=0.8)
    ax.set_xticks(x, [m.replace("_", " ") for m in models])
    ax.set_ylabel("무작위 대비 발견율 증가 (%p)")
    ax.set_title(f"검사 예산 {int(C.MAIN_BUDGET * 100)}%에서 이득의 출처", loc="left")
    ax.legend(ncol=2, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.14))
    ax.set_xlim(-0.6, len(models) - 0.4)
    path = C.FIG_DIR / "fig1_gain_decomposition.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def run_shares(sbr, model):
    d = sbr[(sbr["scope"] == "pool") & (sbr["protocol"] == "P1") & (sbr["model"] == model)
            & np.isclose(sbr["budget"], C.MAIN_BUDGET)]
    eval_share = d[d["strategy"] == "A"].groupby("run")["n"].sum()
    eval_share = eval_share / eval_share.sum()
    return d, eval_share


def fig2(plt, S, u, model):
    y, run = u["y"].to_numpy(), u["run"].to_numpy()
    pool = S[(S["scope"] == "pool") & (S["protocol"] == "P1") & np.isclose(S["budget"], C.MAIN_BUDGET)]
    ev = pd.Series(run).groupby(run).size()       # 평가 대상 = 30개 폴드 합 = 전체 × 6 → 비율은 전체 비율과 같음
    shares = {"평가 대상": ev / ev.sum()}
    for st, label in [("B", "B 위험도 우선"), ("D2", "D2 위험도+다양성")]:
        r = run[pool[(pool["model"] == model) & (pool["strategy"] == st)]["row_id"].to_numpy()]
        c = pd.Series(r).value_counts().reindex(ev.index, fill_value=0)
        shares[label] = c / c.sum()
    rates = pd.Series(y).groupby(run).mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(ev))
    colors = ["#b9b8b2", common.RUN_COLORS[1], common.RUN_COLORS[0]]
    for j, (label, s) in enumerate(shares.items()):
        ax.bar(x - 0.27 + 0.27 * j, s.to_numpy() * 100, 0.25, color=colors[j], label=label, zorder=2)
    ax.set_xticks(x, [f"런 {r}\n(불량 {rates[r] * 100:.0f}%)" for r in ev.index])
    ax.set_ylabel("비율 (%)")
    ax.set_title(f"선택이 어느 런에서 나오는가 ({model.replace('_', ' ')}, 예산 {int(C.MAIN_BUDGET * 100)}%, P1 30회 합)", loc="left")
    top = max(float(v.max()) for v in shares.values()) * 100
    ax.set_ylim(0, top * 1.25)                      # 범례 자리 확보 (막대를 가리지 않게)
    ax.legend(fontsize=8, loc="upper left", ncol=3)
    path = C.FIG_DIR / "fig2_run_concentration.png"
    fig.savefig(path)
    plt.close(fig)
    return path, shares


def fig3(plt, u, sp, S, model):
    X = u[C.PROC_VARS].to_numpy(dtype=float)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    pca = PCA(n_components=2, random_state=0).fit(Z)
    xy = pca.transform(Z)
    run = u["run"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True, sharey=True)
    ax = axes[0]
    for r in np.unique(run):
        m = run == r
        ax.scatter(xy[m, 0], xy[m, 1], s=4, color=common.RUN_COLORS[r % 6], alpha=0.6, lw=0, label=f"런 {r}")
        cx, cy = np.median(xy[m], axis=0)
        ax.text(cx, cy, f"런 {r}", fontsize=8, weight="bold", color=common.INK, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_title("(a) 전체 샷: 색 = 런", loc="left")
    ax.legend(fontsize=7, markerscale=2.5, loc="best")
    seed, fold = C.P1_SEEDS[0], 0
    te = sp.loc[sp[f"p1_s{seed}"] == fold, "row_id"].to_numpy()
    pool = S[(S["scope"] == "pool") & (S["protocol"] == "P1") & (S["seed"] == seed) & (S["fold"] == fold)
             & np.isclose(S["budget"], C.MAIN_BUDGET) & (S["model"] == model)]
    ax = axes[1]
    ax.scatter(xy[te, 0], xy[te, 1], s=4, color="#c9c8c2", lw=0, label="평가 샷")
    b = pool[pool["strategy"] == "B"]["row_id"].to_numpy()
    d = pool[pool["strategy"] == "D2"]["row_id"].to_numpy()
    ax.scatter(xy[b, 0], xy[b, 1], s=14, color=common.RUN_COLORS[1], lw=0, label="B 선택")
    ax.scatter(xy[d, 0], xy[d, 1], s=18, facecolors="none", edgecolors=common.RUN_COLORS[0], lw=0.9, marker="^", label="D2 선택")
    ax.set_title(f"(b) 평가 폴드 1개 (seed {seed}, fold {fold})", loc="left")
    ax.legend(fontsize=7, loc="best")
    ev = pca.explained_variance_ratio_ * 100
    for a in axes:
        a.set_xlabel(f"PC1 ({ev[0]:.0f}%)")
    axes[0].set_ylabel(f"PC2 ({ev[1]:.0f}%)")
    path = C.FIG_DIR / "fig3_process_map.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def table1(summ, models):
    q = ["P1_AUC", "P1_within_run_AUC", "P2_AUC", "P1_recall_A", "P1_recall_B", "P1_recall_Bw", "P1_recall_Ralloc",
         "P1_between_share", "P1_ralloc_share", "P3_gain", "P2_gain"]
    t = summ[summ["quantity"].isin(q)].pivot(index="model", columns="quantity", values="estimate")
    order = [m for m in models + ["RunRate", "ProductRate"] if m in t.index]
    return t.reindex(index=order, columns=q)


def case_study(u, S, sbr, cov, model):
    y, run = u["y"].to_numpy(), u["run"].to_numpy()
    lines = [f"사례 분석 (대표 모델 {model}, 예산 {int(C.MAIN_BUDGET * 100)}%)", ""]
    c = cov[(cov["protocol"] == "P1") & (cov["model"] == model) & (cov["strategy"] == "D2")
            & np.isclose(cov["budget"], C.MAIN_BUDGET)].sort_values("jaccard_B")
    if len(c):
        seed, fold, jac = c.iloc[0][["seed", "fold", "jaccard_B"]]
        seed, fold = int(seed), int(fold)
        lines.append(f"[사례 1] P1에서 B와 D2 선택이 가장 다른 폴드: seed {seed}, fold {fold} (겹침 Jaccard {jac:.2f})")
        p = S[(S["scope"] == "pool") & (S["protocol"] == "P1") & (S["seed"] == seed) & (S["fold"] == fold)
              & (S["model"] == model) & np.isclose(S["budget"], C.MAIN_BUDGET)]
        rows = []
        d = sbr[(sbr["scope"] == "pool") & (sbr["protocol"] == "P1") & (sbr["seed"] == seed) & (sbr["fold"] == fold)
                & (sbr["model"] == model) & np.isclose(sbr["budget"], C.MAIN_BUDGET) & (sbr["strategy"] == "A")]
        for r, n, nd in d[["run", "n", "n_def"]].itertuples(index=False):
            rec = dict(런=r, 평가샷=n, 불량=nd)
            for st in ["B", "D2"]:
                ids = p[p["strategy"] == st]["row_id"].to_numpy()
                ids = ids[run[ids] == r]
                rec[f"{st}_선택"] = len(ids)
                rec[f"{st}_찾음"] = int(y[ids].sum())
            rows.append(rec)
        lines.append(pd.DataFrame(rows).to_string(index=False))
        lines.append("")
    d = sbr[(sbr["scope"] == "batch") & (sbr["protocol"] == "P2") & (sbr["batch_shots"] == C.MAIN_BATCH_SHOTS)
            & (sbr["model"] == model) & np.isclose(sbr["budget"], C.MAIN_BUDGET)]
    if len(d):
        g = d.pivot_table(index="run", columns="strategy", values="found", aggfunc="sum")
        nd = d[d["strategy"] == "A"].groupby("run")["n_def"].sum()
        gain = (g["B"] - g["A"]) / nd
        r = gain.idxmin()
        lines.append(f"[사례 2] P2(새 런)에서 B가 무작위보다 가장 낮은 런: 런 {r} "
                     f"(연속 {C.MAIN_BATCH_SHOTS}샷 배치 합계, B 발견율 {g.loc[r, 'B'] / nd[r]:.3f} vs 무작위 {g.loc[r, 'A'] / nd[r]:.3f})")
        lines.append("런별 P2 배치 이득 (B − 무작위): " + ", ".join(f"런 {k} {v:+.3f}" for k, v in gain.items()))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="S9 그림·표·사례")
    ap.add_argument("--model", default=C.MAIN_MODEL, help="그림 2·3과 사례 분석의 대표 모델")
    args = ap.parse_args()

    plt = common.setup_matplotlib()
    C.FIG_DIR.mkdir(exist_ok=True)
    u, sp = common.load_units(), common.load_splits()
    S = pd.read_csv(common.need(common.out_path("selections", "", ".csv.gz"), "python src/s6_select.py"))
    sbr = pd.read_csv(common.need(common.out_path("selection_by_run"), "python src/s7_metrics.py"))
    cov = pd.read_csv(common.need(common.out_path("coverage"), "python src/s7_metrics.py"))
    models = [m for m in MODEL_ORDER if m in set(sbr["model"])]
    if args.model not in models:
        raise SystemExit(f"[오류] 대표 모델 {args.model}의 결과가 없습니다. 있는 모델: {models}")
    print("=" * 64)
    print(f"S9 그림·표  모델 {models}, 대표 모델 {args.model}")
    print("=" * 64)

    summ = common.summarize("", with_ci=True)
    print("  " + str(fig1(plt, summ, models).relative_to(C.ROOT)))
    p, _ = fig2(plt, S, u, args.model)
    print("  " + str(p.relative_to(C.ROOT)))
    print("  " + str(fig3(plt, u, sp, S, args.model).relative_to(C.ROOT)))
    t = table1(summ, models)
    t.to_csv(common.out_path("table1"))
    print("  outputs/table1.csv")
    txt = case_study(u, S, sbr, cov, args.model)
    (C.OUT_DIR / "case_study.txt").write_text(txt + "\n", encoding="utf-8")
    print("  outputs/case_study.txt")
    print("\n다음: python src/s10_stats.py")


if __name__ == "__main__":
    main()
