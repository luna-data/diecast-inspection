"""
- 두 줄 헤더의 원본 CSV를 읽고 불량 라벨을 구성함.
- 직전 행과 샷 번호·공정값·불량 기록이 일치하는 중복을 제거함.
- 샷 번호 감소와 제품 종류 변경으로 생산구간을 추정함.
- 20샷 미만 조각은 앞 구간에 병합하고 동일 공정값 그룹을 생성함.
- 결측 대체값과 표준화 기준은 후속 모델의 학습 자료에서 계산함.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import config as C

try:  # Windows 터미널에서도 한글 출력이 깨지지 않게
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ====================================================================== 공통
class Log:
    """
    - 전처리 단계의 확인 결과를 화면과 로그에 기록함.
    """

    def __init__(self):
        self.lines = []

    def __call__(self, msg=""):
        print(msg)
        self.lines.append(str(msg))

    def save(self, path):
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def check(log, ok, label):
    """
    - 조건 충족 여부를 출력하고 논리값을 반환함.
    """
    log(f"  [{'통과' if ok else '확인 필요'}] {label}")
    return ok


# ====================================================================== S1
def load_raw(log):
    """
    - 1행 분류 헤더를 제외하고 2행을 변수명으로 읽음.
    - 원본 순서를 file_row로 보존하고 필수 열 존재 여부를 확인함.
    """
    if not C.RAW_FILE.exists():
        sys.exit(
            f"\n[오류] 원본 파일이 없습니다:\n  {C.RAW_FILE}\n"
            "→ KAMP에서 받은 DieCasting_Quality_Raw_Data.csv를 data/raw/ 폴더에 넣어 주세요.\n"
        )
    df = pd.read_csv(C.RAW_FILE, header=1, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]   # 'Biscuit_Thickness ' 같은 공백 제거
    df.insert(0, "file_row", np.arange(len(df)))  # 파일 안의 원래 순서 (= 생산 순서로 가정)

    need = ["id", "Product_Type", "Shot"] + C.PROC_VARS + C.CONST_VARS_EXPECTED + C.DEFECT_COLS
    missing = [c for c in need if c not in df.columns]
    if missing:
        sys.exit(f"[오류] 예상한 열이 없습니다: {missing}\n→ 원본 파일이 맞는지 확인해 주세요.")
    log(f"원본: {len(df):,}행 × {df.shape[1] - 1}열  ({C.RAW_FILE.name})")
    return df


def s1_clean(df, label_rule, log):
    """
    - 공정·불량 기록을 수치형으로 정리하고 상수 열을 확인함.
    - 두 캐비티의 불량 기록으로 y1·y2·샷 단위 y를 구성함.
    - 기본 라벨은 불량값 양수이며 민감도 설정에서는 값 1만 사용함.
    """
    log("\n[S1] 데이터 정리")

    # 1) 상수 열 확인 후 제외
    cand = [c for c in df.columns if c not in ["file_row", "id", "Product_Type", "Shot"] + C.DEFECT_COLS]
    # 결측을 뺀 나머지 값이 하나뿐인 열 (Factory_*_Min/Max는 결측 90개 + 같은 값)
    const = [c for c in cand if df[c].nunique(dropna=True) <= 1]
    check(log, sorted(const) == sorted(C.CONST_VARS_EXPECTED),
          f"값이 하나뿐인 열 {len(const)}개 제외: {', '.join(const)}")
    df = df.drop(columns=const)
    extra = [c for c in cand if c not in const and c not in C.PROC_VARS]
    if extra:
        log(f"  [확인 필요] 설정에 없는 열이 남아 있습니다 (입력에 쓰지 않음): {extra}")
    check(log, len(C.PROC_VARS) == 20, f"입력 변수 {len(C.PROC_VARS)}개 + Product_Type")

    # 2) 결측치 현황 (채우지 않고 기록만)
    na = df[C.PROC_VARS].isna().sum()
    na = na[na > 0]
    log("  결측치: " + (", ".join(f"{k} {v}개" for k, v in na.items()) if len(na) else "없음")
        + "  → S5에서 학습 데이터 기준으로 채움")

    # 3) 정답 만들기
    vals = df[C.DEFECT_COLS]
    counts = pd.Series(vals.to_numpy().ravel()).value_counts().sort_index()
    log("  불량 열 값 분포: " + ", ".join(f"{int(k)}={v:,}" for k, v in counts.items()))
    if label_rule == "any":      # 기본: 1~3 중 하나라도 있으면 불량
        hit = vals > 0
        log("  정답 규칙: 불량 열 중 하나라도 0보다 크면 불량 (기본)")
    else:                         # 민감도: 값 1만 불량으로 인정, 2·3은 불량으로 보지 않음
        hit = vals == 1
        log("  정답 규칙: 불량 열 값이 1인 경우만 불량 (민감도 분석)")
    df["y1"] = hit[C.DEFECT_COLS_1].any(axis=1).astype(int)
    df["y2"] = hit[C.DEFECT_COLS_2].any(axis=1).astype(int)
    df["y"] = df[["y1", "y2"]].max(axis=1)
    for t in C.DEFECT_TYPES:                       # 유형별 표시 (평가·사례 분석 전용)
        df[f"t_{t}"] = (hit[f"{t}_1"] | hit[f"{t}_2"]).astype(int)
    df["max_defect_value"] = vals.max(axis=1)
    log(f"  행 기준 불량률: {df['y'].mean():.1%} ({df['y'].sum():,} / {len(df):,})")
    return df


# ====================================================================== S2
def s2_dedup(df, keep_dup, log):
    """
    - 샷 번호와 공정·불량 기록이 직전 행과 모두 같은 중복을 판정함.
    - 샷 번호만 같고 값이 다른 기록은 보존함.
    - keep_dup 설정에 따라 중복을 유지하거나 제거함.
    """
    log("\n[S2] 샷 중복 제거")
    # 비교 대상: 파일 순번(file_row)과 id를 뺀 모든 열 (공정값 + 불량값 + 정답)
    cmp_cols = [c for c in df.columns if c not in ("file_row", "id")]
    a = df[cmp_cols].astype(float).fillna(-1e9)
    same_shot = df["Shot"].eq(df["Shot"].shift()).to_numpy()
    same_all = a.eq(a.shift()).all(axis=1).to_numpy()
    dup = same_shot & same_all
    conflict = same_shot & ~same_all

    log(f"  바로 앞 행과 Shot 번호가 같은 행: {same_shot.sum():,}")
    log(f"   └ 공정값·불량값까지 모두 같은 행 (중복): {dup.sum():,}")
    check(log, conflict.sum() == 0,
          f"Shot만 같고 값이 다른 행: {conflict.sum()}개 (있으면 지우지 않고 남김)")
    # 중복 쌍의 정답 일치율 (모든 값이 같으므로 100%가 나와야 함)
    if dup.any():
        prev_y = df["y"].shift().to_numpy()[dup]
        agree = (prev_y == df["y"].to_numpy()[dup]).mean()
        check(log, agree == 1.0, f"제거 대상 쌍의 정답 일치율 {agree:.0%}")

    if keep_dup:
        log("  --keep-dup: 중복을 지우지 않고 유지 (민감도 분석)")
        return df.reset_index(drop=True)
    out = df.loc[~dup].reset_index(drop=True)
    log(f"  결과: {len(df):,}행 → {len(out):,}샷")
    return out


# ====================================================================== S3
def s3_runs_groups(df, drop_fragment, drop_warmup, log):
    """
    - 샷 번호 감소 또는 제품 종류 변경을 생산구간 경계로 사용함.
    - 짧은 조각 병합·제외와 구간 앞부분 제외 규칙을 적용함.
    - 제품 종류와 공정값 20개를 소수점 6자리로 반올림하여 그룹화함.
    - 구간 번호와 구간 내 순서, 공정값 그룹을 추가한 자료를 반환함.
    """
    log("\n[S3] 생산 런 복원과 그룹 생성")
    log("  가정: 파일 안의 행 순서 = 생산 순서 (id 열은 순서가 섞여 있어 쓰지 않음)")

    # 1) 런 경계: Shot 번호가 이전보다 작아지거나(카운터 재시작) 제품 종류가 바뀌는 곳
    s = df["Shot"].to_numpy()
    pt = df["Product_Type"].to_numpy()
    brk = np.r_[False, (s[1:] < s[:-1]) | (pt[1:] != pt[:-1])]
    raw_run = np.cumsum(brk)
    sizes = pd.Series(raw_run).value_counts().sort_index()
    log(f"  경계 규칙으로 나눈 조각: {len(sizes)}개, 크기 {sizes.tolist()}")

    # 2) 너무 짧은 조각 처리 (기본: 앞 런에 병합 / 옵션: 제외)
    small = [r for r in sizes.index if sizes[r] < C.MIN_RUN_SIZE]
    if small:
        log(f"  {C.MIN_RUN_SIZE}샷 미만 조각: {[(int(r), int(sizes[r])) for r in small]} (조각 번호, 샷 수)")
    if drop_fragment:
        keep = ~np.isin(raw_run, small)
        df, raw_run = df.loc[keep].reset_index(drop=True), raw_run[keep]
        log("  --drop-fragment: 짧은 조각을 분석에서 제외 (민감도 분석)")
    else:
        target, last_big = {}, None
        for r in sizes.index:
            if r in small and last_big is not None:
                target[r] = last_big          # 바로 앞의 정상 런에 붙임
            else:
                target[r] = r
                if r not in small:
                    last_big = r
        raw_run = np.array([target[r] for r in raw_run])
        if small:
            log("  짧은 조각은 바로 앞 런에 병합")
    # 런 번호를 0부터 순서대로 다시 매김
    df["run"] = pd.factorize(raw_run)[0]
    df["pos_in_run"] = df.groupby("run").cumcount()

    # 3) 예열 구간 제외 옵션
    if drop_warmup > 0:
        before = len(df)
        df = df.loc[df["pos_in_run"] >= drop_warmup].reset_index(drop=True)
        log(f"  --drop-warmup {drop_warmup}: 각 런 앞 {drop_warmup}샷 제외 ({before:,} → {len(df):,})")

    # 4) 런 요약표
    tab = df.groupby("run").agg(
        shots=("y", "size"), product=("Product_Type", "first"),
        shot_min=("Shot", "min"), shot_max=("Shot", "max"),
        defects=("y", "sum"), defect_rate=("y", "mean"),
    )
    tab["defect_rate"] = tab["defect_rate"].round(3)
    log("  런 요약:")
    log("    " + tab.to_string().replace("\n", "\n    "))

    # 5) 그룹: 제품 종류 + 공정값 20개가 모두 같은 샷 = 같은 그룹
    key = (df[["Product_Type"] + C.PROC_VARS].astype(float).fillna(-999)   # 결측도 하나의 값으로 취급
           .round(C.GROUP_ROUND).astype(str).agg("|".join, axis=1))
    df["grp"] = pd.factorize(key)[0]
    g = df.groupby("grp")
    n_conf = int(((g["y"].mean() > 0) & (g["y"].mean() < 1)).sum())
    n_cross = int((g["run"].nunique() > 1).sum())
    log(f"  그룹 수: {df['grp'].nunique():,} (크기 2 이상 {int((g.size() > 1).sum()):,}개)")
    log(f"  정답이 섞인 그룹: {n_conf}개 / 두 런 이상에 걸친 그룹: {n_cross}개")
    return df


# ====================================================================== 저장
def save_units(df, tag, log):
    """
    - 행 번호를 연속적인 row_id로 부여하여 배열 인덱스와 일치시킴.
    - 입력 변수·구간·그룹·평가용 라벨을 units CSV에 저장함.
    """
    df = df.reset_index(drop=True)
    df.insert(0, "row_id", np.arange(len(df)))
    cols = (["row_id", "file_row", "id", "run", "pos_in_run", "grp", "Product_Type", "Shot"]
            + C.PROC_VARS + ["y1", "y2", "y", "max_defect_value"]
            + [f"t_{t}" for t in C.DEFECT_TYPES] + C.DEFECT_COLS)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = C.OUT_DIR / f"units{tag}.csv"
    df[cols].to_csv(path, index=False, encoding="utf-8")
    log(f"\n저장: {path.relative_to(C.ROOT)}  ({len(df):,}행 × {len(cols)}열)")
    return df[cols]


def final_checks(u, is_default, log):
    """
    - 기본 전처리의 샷 수·구간 수·그룹 수·불량 수를 기준값과 대조함.
    - 민감도 설정에서는 기본 데이터의 기준값 비교를 생략함.
    """
    log("\n[최종 확인]")
    log(f"  샷 {len(u):,} / 런 {u['run'].nunique()} / 그룹 {u['grp'].nunique():,} / "
        f"불량 {int(u['y'].sum()):,} ({u['y'].mean():.1%})")
    if not is_default:
        log("  (옵션을 바꾼 실행이므로 기대값 비교는 생략)")
        return True
    E = C.EXPECTED
    ok = all([
        check(log, len(u) == E["units"], f"샷 수 {E['units']:,}"),
        check(log, u["run"].nunique() == E["runs"], f"런 수 {E['runs']}"),
        check(log, u.groupby("run").size().tolist() == E["run_sizes"], f"런별 샷 수 {E['run_sizes']}"),
        check(log, u["grp"].nunique() == E["groups"], f"그룹 수 {E['groups']:,}"),
        check(log, int(u["y"].sum()) == E["defects"], f"불량 샷 수 {E['defects']:,}"),
    ])
    log("  → 예비 실험과 같은 데이터가 만들어졌습니다." if ok
        else "  → 예비 실험 수치와 다릅니다. 원본 파일 버전과 위 로그를 확인해 주세요.")
    return ok


def main():
    """
    - 실행 옵션에 따라 해당 분석 단계를 수행하고 결과 파일을 저장함.
    """
    ap = argparse.ArgumentParser(description="S1~S3 전처리 (KAMP 다이캐스팅)")
    ap.add_argument("--keep-dup", action="store_true", help="중복 샷을 지우지 않음")
    ap.add_argument("--label-rule", choices=["any", "only1"], default="any",
                    help="any: 1~3이면 불량(기본) / only1: 1만 불량")
    ap.add_argument("--drop-fragment", action="store_true", help="짧은 런 조각을 병합하지 않고 제외")
    ap.add_argument("--drop-warmup", type=int, default=0, metavar="N", help="각 런 앞 N샷 제외")
    args = ap.parse_args()

    tag = ""
    if args.keep_dup:
        tag += "_keepdup"
    if args.label_rule != "any":
        tag += f"_{args.label_rule}"
    if args.drop_fragment:
        tag += "_nofrag"
    if args.drop_warmup:
        tag += f"_warmup{args.drop_warmup}"

    log = Log()
    log("=" * 64)
    log(f"전처리 S1~S3  (설정: {tag[1:] if tag else '기본'})")
    log("=" * 64)
    df = load_raw(log)
    check(log, len(df) == C.EXPECTED["raw_rows"], f"원본 행 수 {C.EXPECTED['raw_rows']:,}")
    df = s1_clean(df, args.label_rule, log)
    df = s2_dedup(df, args.keep_dup, log)
    df = s3_runs_groups(df, args.drop_fragment, args.drop_warmup, log)
    u = save_units(df, tag, log)
    final_checks(u, tag == "", log)
    rep = C.OUT_DIR / f"prep_report{tag}.txt"
    log.save(rep)
    print(f"보고서: {rep.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
