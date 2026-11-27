"""S5 불량 점수 계산 (GPU): TabPFN v2, TabPFN 3.5
→ outputs/predictions_tabpfn.csv, outputs/tabpfn_log.csv

RTX 3060 컴퓨터에서만 실행한다. 설치 방법은 TabPFN_가이드.txt (또는 README 'GPU 컴퓨터 추가 설치').
  - s5_scores.py와 같은 분할(P1 30회 + P2 6회), 같은 입력 변수 21개를 쓴다.
  - TabPFN은 설정을 고르지 않고 기본값 그대로 쓴다 (보고서 S5 표). 결측치도 TabPFN이 직접 처리한다.
  - 분할 하나가 끝날 때마다 바로 파일에 덧붙여 저장한다. 중간에 멈추면 다시 실행하면
    끝난 분할은 건너뛰고 이어서 한다. 처음부터 다시 하려면 --restart.
  - 모델 파일은 처음 한 번만 내려받는다.
      v2   : 로그인 없이 바로 내려받음
      v3.5 : (1) Hugging Face 계정으로 모델 페이지 약관 동의 + 토큰 로그인
             (2) 첫 실행 때 브라우저에서 PriorLabs 로그인·라이선스 동의
    한 버전이 실패해도 다른 버전은 계속 진행하고, 무엇을 해야 하는지 안내를 출력한다.

실행:
    python src/s5_tabpfn.py --quick          # 먼저: GPU 인식·다운로드·속도 점검 (분할 1개, 저장 안 함)
    python src/s5_tabpfn.py                  # 전체 (v2 → v3.5 순서)
    python src/s5_tabpfn.py --versions v2    # 한 버전만
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

import common
import config as C

HELP_V35 = """
[TabPFN 3.5를 쓰려면 한 번만 해야 하는 일]
  1) huggingface.co 회원가입 → https://huggingface.co/Prior-Labs/tabpfn_3_5 접속 → 약관 동의(Agree)
  2) huggingface.co → 오른쪽 위 프로필 → Settings → Access Tokens → Create new token (Read) → 토큰 복사
  3) 터미널에서 아래 실행 후 토큰 붙여넣기 (화면에 안 보여도 붙여넣고 Enter)
       & $py -c "from huggingface_hub import login; login()"
  4) & $py src\\s5_tabpfn.py --versions v3.5 --quick
     → 브라우저가 열리면 PriorLabs 로그인(회원가입) → Licenses 탭에서 라이선스 동의
  ※ TabPFN 3.5는 비상업(학술) 라이선스입니다.
  ※ 3.5가 끝내 안 되면 v2 결과만으로 진행해도 됩니다 (이후 단계가 자동으로 v2만 사용).
"""


def check_device(device):
    try:
        import torch
    except ImportError:
        sys.exit("[오류] PyTorch가 없습니다. TabPFN_가이드.txt의 'GPU용 PyTorch 설치'를 먼저 해 주세요.")
    if device == "cuda":
        if not torch.cuda.is_available():
            sys.exit("[오류] GPU(CUDA)를 찾지 못했습니다.\n"
                     "→ CPU용 PyTorch가 깔린 경우가 대부분입니다. TabPFN_가이드.txt의 PyTorch 설치를 다시 하세요.\n"
                     "  (GPU 없이 억지로 돌리려면 --device cpu, 매우 느림)")
        mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({mem:.1f} GB)  /  PyTorch {torch.__version__}")
    else:
        print("  [주의] CPU로 실행합니다. 매우 느릴 수 있습니다.")


def build(version, device):
    try:
        import tabpfn
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
    except ImportError as e:
        sys.exit(f"[오류] tabpfn을 불러오지 못했습니다 ({e}).\n→ & $py -m pip install tabpfn -c requirements.txt")
    try:
        clf = TabPFNClassifier.create_default_for_version(ModelVersion(version), device=device, random_state=0)
    except (AttributeError, ValueError) as e:
        sys.exit(f"[오류] 설치된 tabpfn {tabpfn.__version__}에서 '{version}' 모델을 고를 수 없습니다 ({e}).\n"
                 "→ & $py -m pip install -U tabpfn -c requirements.txt")
    return clf, tabpfn.__version__


def explain_failure(version, err):
    """모델 내려받기·라이선스·메모리 문제를 알아보기 쉽게 안내."""
    msg = f"{type(err).__name__}: {err}"
    print(f"\n  [실패] TabPFN {version}: {msg[:600]}")
    low = msg.lower()
    if "out of memory" in low or "outofmemory" in low:
        print("  → GPU 메모리 부족입니다. 다른 프로그램(게임, 브라우저 탭 등)을 끄고 다시 실행하세요.")
    elif version == "v3.5" and any(k in low for k in ["license", "gated", "huggingface", "401", "403", "token"]):
        print(HELP_V35)
    elif any(k in low for k in ["connection", "timed out", "urlopen", "download", "resolve"]):
        print("  → 모델 파일을 내려받지 못했습니다. 인터넷 연결(학교 방화벽)을 확인하고 다시 실행하세요.")
    else:
        print("  → 위 오류 메시지를 그대로 복사해서 공유해 주세요.")
    print(f"  → TabPFN {version}은 건너뛰고 다음으로 넘어갑니다. 끝난 분할은 저장되어 있어 다시 실행하면 이어서 합니다.")


def main():
    ap = argparse.ArgumentParser(description="S5 점수 계산 (TabPFN, GPU)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--versions", nargs="+", default=C.TABPFN_VERSIONS, choices=C.TABPFN_VERSIONS)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--quick", action="store_true", help="분할 1개만 실행하고 저장하지 않음")
    ap.add_argument("--restart", action="store_true", help="기존 결과를 지우고 처음부터")
    args = ap.parse_args()

    u, sp = common.load_units(args.tag), common.load_splits(args.tag)
    X = u[C.FEATURES].to_numpy(dtype=float)
    y = u["y"].to_numpy()
    out = common.out_path("predictions_tabpfn", args.tag)
    log_path = common.out_path("tabpfn_log", args.tag)

    print("=" * 64)
    print(f"S5 점수 계산 (TabPFN)  버전 {args.versions}" + ("  [quick: 저장 안 함]" if args.quick else ""))
    print("=" * 64)
    check_device(args.device)

    if args.restart and not args.quick:
        out.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)
    done = set()
    if out.exists() and not args.quick:
        prev = pd.read_csv(out, usecols=["protocol", "seed", "fold", "model"]).drop_duplicates()
        done = {(p, int(s), int(f), m) for p, s, f, m in prev.itertuples(index=False)}
        print(f"  이어서 실행: 이미 끝난 (분할, 버전) {len(done)}개는 건너뜀")

    splits = list(common.iter_splits(u, sp, quick=args.quick))
    if args.quick:
        splits = splits[:1]
    t_all = time.time()
    failed = []
    for version in args.versions:
        model = f"TabPFN_{version}"
        todo = [s for s in splits if (s.protocol, s.seed, s.fold, model) not in done]
        print(f"\n[{model}]  남은 분할 {len(todo)}개")
        if not todo:
            continue
        clf, pkg = build(version, args.device)
        if version == "v3.5":
            print("  (처음이면 브라우저가 열리고 PriorLabs 로그인·라이선스 동의 화면이 나옵니다)")
        for i, s in enumerate(todo, 1):
            t0 = time.time()
            try:
                clf.fit(X[s.tr], y[s.tr])                       # 첫 실행 때 모델 파일 다운로드
                p = clf.predict_proba(X[s.te])[:, 1]
            except Exception as e:  # 라이선스·다운로드·메모리 문제 → 안내 후 다음 버전으로
                explain_failure(version, e)
                failed.append(version)
                break
            sec = time.time() - t0
            if not np.isfinite(p).all():
                sys.exit("[오류] TabPFN 점수에 빈 값이 있습니다. 출력 내용을 공유해 주세요.")
            print(f"  [{i:>2}/{len(todo)}] {s.protocol} seed {s.seed:>2} fold {s.fold}  "
                  f"학습 {len(s.tr):,} / 평가 {len(s.te):,}  ({sec:.1f}초)")
            if args.quick:
                continue
            pd.DataFrame({"protocol": s.protocol, "seed": s.seed, "fold": s.fold, "model": model,
                          "row_id": s.te, "y": y[s.te], "p": p}).to_csv(
                out, mode="a", header=not out.exists(), index=False)
            pd.DataFrame([dict(protocol=s.protocol, seed=s.seed, fold=s.fold, model=model,
                               tabpfn=pkg, device=args.device, seconds=round(sec, 2))]).to_csv(
                log_path, mode="a", header=not log_path.exists(), index=False)

    print(f"\n완료: {time.time() - t_all:.0f}초")
    if args.quick:
        if failed:
            print(f"quick 점검 실패: {failed} → 위 안내대로 한 뒤 --quick을 다시 실행하세요.")
        else:
            print("quick 점검 통과 (저장 안 함). 위 1개 분할 시간 × 36 ≈ 버전당 전체 시간.")
            print("다음: python src/s5_tabpfn.py")
        return
    if not out.exists():
        sys.exit("저장된 결과가 없습니다. 위 안내를 확인하세요.")
    P = pd.read_csv(out, usecols=["protocol", "seed", "fold", "model"]).drop_duplicates()
    n_split = P.groupby("model").size()
    total = len(splits)
    print(f"버전별 완료 분할 수 ({total}개면 완료): " + ", ".join(f"{k} {v}" for k, v in n_split.items()))
    if any(n_split.get(f"TabPFN_{v}", 0) < total for v in args.versions):
        print("→ 덜 끝난 버전이 있습니다. 같은 명령을 다시 실행하면 이어서 합니다.")
        print("  (덜 끝난 버전은 다음 단계에서 자동으로 빠지므로 그대로 진행해도 오류는 나지 않습니다)")
    print(f"저장: outputs/{out.name}")
    print("다음: python src/s6_select.py → s7_metrics.py → s8_sensitivity.py --summary-only → s9_figures.py → s10_stats.py")


if __name__ == "__main__":
    main()
