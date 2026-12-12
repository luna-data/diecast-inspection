"""
- TabPFN v2·v3.5에 CPU 모델과 같은 입력과 평가 분할을 적용함.
- 사전학습된 모델의 기본 설정으로 평가 샷의 위험점수를 산출함.
- 완료 분할의 샷 목록·라벨·점수를 확인하여 재시작함.
- 완성된 예측 파일을 임시 경로에 저장한 뒤 기존 파일과 교체함.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import common
import config as C

HELP_V35 = r"""
[TabPFN 3.5를 쓰려면 한 번만 해야 하는 일]
  1) huggingface.co 회원가입 → https://huggingface.co/Prior-Labs/tabpfn_3_5 접속 → 약관 동의(Agree)
  2) huggingface.co → 오른쪽 위 프로필 → Settings → Access Tokens → Create new token (Read) → 토큰 복사
  3) 터미널에서 아래 실행 후 토큰 붙여넣기 (화면에 안 보여도 붙여넣고 Enter)
       & $py -c "from huggingface_hub import login; login()"
  4) & $py code\src\\s5_tabpfn.py --versions v3.5 --quick
     → 브라우저가 열리면 PriorLabs 로그인(회원가입) → Licenses 탭에서 라이선스 동의
  ※ TabPFN 3.5는 비상업(학술) 라이선스입니다.
  ※ 3.5가 끝내 안 되면 v2 결과만으로 진행해도 됩니다 (이후 단계가 자동으로 v2만 사용).
"""


def check_device(device):
    """
    - 지정한 CPU 또는 CUDA 실행 환경의 사용 가능 여부를 확인함.
    """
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
    """
    - 모델 버전에 대응하는 기본 TabPFN 분류기를 생성함.
    - 분류기와 설치된 TabPFN 패키지 버전을 반환함.
    """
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
    """
    - 모델 실행 오류를 메모리·인증·다운로드 문제로 구분하여 출력함.
    """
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
    """
    - 실행 옵션에 따라 해당 분석 단계를 수행하고 결과 파일을 저장함.
    """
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
    previous = pd.DataFrame()
    done = set()
    if out.exists() and not args.quick:
        previous = pd.read_csv(out)
        done = common.complete_prediction_splits(previous, u, sp)
        # 불완전한 분할은 다시 계산해 완성된 결과로 교체한다.
        keys = list(zip(previous.protocol, previous.seed, previous.fold, previous.model))
        previous = previous.loc[[key in done for key in keys]].copy()
        print(f"  이어서 실행: 샷 수와 라벨을 확인한 완성된 분할 {len(done)}개는 건너뜀")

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
            current = pd.DataFrame({
                "protocol": s.protocol, "seed": s.seed, "fold": s.fold, "model": model,
                "row_id": s.te, "y": y[s.te], "p": p,
            })
            previous = pd.concat([previous, current], ignore_index=True)
            # 임시 파일에 완전히 쓴 뒤 교체해 중단 시 기존 체크포인트를 보존한다.
            pending = out.with_suffix(".pending.csv")
            previous.to_csv(pending, index=False)
            os.replace(pending, out)
            pd.DataFrame([dict(protocol=s.protocol, seed=s.seed, fold=s.fold, model=model,
                               tabpfn=pkg, device=args.device, seconds=round(sec, 2))]).to_csv(
                log_path, mode="a", header=not log_path.exists(), index=False)

    print(f"\n완료: {time.time() - t_all:.0f}초")
    if args.quick:
        if failed:
            print(f"quick 점검 실패: {failed} → 위 안내대로 한 뒤 --quick을 다시 실행하세요.")
        else:
            print("quick 점검 통과 (저장 안 함). 위 1개 분할 시간 × 36 ≈ 버전당 전체 시간.")
            print("다음: python code/src/s5_tabpfn.py")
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
    print("다음: python code/src/s6_select.py → s7_metrics.py → s8_sensitivity.py --summary-only → s9_figures.py → s10_stats.py")


if __name__ == "__main__":
    main()
