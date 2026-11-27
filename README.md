# TabPFN을 포함한 다이캐스팅 불량 검사 모델 비교와 생산구간별 검사 이득 분해 분석

**Segment-Level Decomposition of Inspection Gains Across Die-Casting Defect Prediction Models Including TabPFN**

빅데이터 시각화 PBL Team 01 · 덕성여자대학교 데이터사이언스학과
2026 한국디지털산업학회 추계학술대회 발표 논문의 분석 코드와 결과를 담은 저장소입니다.

---

## 1. 프로젝트 소개

다이캐스팅 공정에서는 모든 제품을 검사할 수 없어서, 정해진 검사량 안에서 불량을 최대한 많이 찾아야 합니다. 이때 머신러닝 모델이 매긴 **불량 위험점수가 높은 샷부터 검사**하는 방식(위험도 기반 검사)을 많이 씁니다.

그런데 이 공장은 **생산구간(같은 조건으로 연속 생산한 묶음)마다 불량률이 1%에서 41%까지 크게 달라요.** 그래서 위험도 기반 검사의 높은 발견율이

1. 모델이 같은 구간 안에서 불량 샷을 **잘 골라낸 결과**인지,
2. 단지 **불량이 많은 구간에 검사가 몰린 결과**인지

전체 발견율만 보고는 구분할 수 없습니다. 이 프로젝트는 같은 모델과 같은 검사량에서 **구간별 검사량 배분 방식만 바꿔** 두 효과를 분해하고, 학습에 없던 생산구간과 기존 평가 방식(행 단위 무작위 분할)에서 결과가 어떻게 달라지는지 시각화와 통계로 보여 줍니다.

## 2. 연구 목적

| 연구 질문 | 내용 |
| --- | --- |
| RQ1 | 위험도 기반 검사의 발견율 이득 중 얼마가 **구간 배분**에서, 얼마가 **구간 내 선별**에서 나오는가? |
| RQ2 | 최신 표 형식 파운데이션 모델(**TabPFN**)을 포함해 모델이 바뀌어도 같은 결과가 나오는가? |
| RQ3 | 학습에서 **제외한 생산구간**과 같은 구간의 **연속 배치**에서도 이득이 유지되는가? |
| RQ4 | 중복 행을 그대로 두고 **행 단위로 무작위 분할**하는 기존 평가는 성능을 얼마나 다르게 보여 주는가? |

## 3. 팀원 및 역할

| 이름 | 역할 |
| --- | --- |
| 강예은 (팀원1) | **데이터 전처리** (중복 제거, 생산구간 복원, 평가 분할), 모델 학습·평가 파이프라인 (`src/`) |
| 김홍빈 (팀원2) | **시각화** (데이터 탐색·결과 분석 노트북, 그림 생성 코드 `src/s9_figures.py`, `figures/`), 결과 정리 (`results/`), 저장소 관리 |
| 문지훈 (지도교수) | 연구 지도 및 검토 |

## 4. 데이터

- **출처:** KAMP(인공지능 중소벤처 제조 플랫폼) 주조 품질보증 AI 데이터셋 `DieCasting_Quality_Raw_Data.csv` (7,535행, 57열)
- **재배포 제한 데이터라 저장소에 올리지 않았습니다.** KAMP에서 직접 받아 `data/raw/`에 넣으면 모든 코드가 그대로 동작합니다.
- 전처리 후 분석 단위: 연속 중복 2,918행 제거 → **4,617샷, 6개 생산구간**, 불량률 23.2%
- 입력 변수: 제품 종류 + 공정·환경 변수 20개 / 정답: 캐비티 1·2 중 하나라도 불량이면 불량

## 5. 분석 파이프라인

```
원본 CSV
  │  S1~S3  preprocess.py         중복 제거, 생산구간 복원, 같은 공정값 그룹
  │  S4     make_splits.py        P1 그룹 분할(6×5=30회) · P2 미관찰 구간(6회) · P3 연속 배치
  │  S5     s5_scores.py          로지스틱 회귀, XGBoost, 구간·제품 기준선 (CPU)
  │  S5     s5_tabpfn.py          TabPFN v2, v3.5 (GPU)
  │  비교   s5b_naive_compare.py  기존 방식: 원본 행 + 행 단위 무작위 분할
  │  S6     s6_select.py          검사 전략 A(무작위)·B(위험도순)·Bw(구간 내 위험도순)·C·D
  │  S7     s7_metrics.py         발견율, 이득 분해, 커버리지
  │  S8     s8_sensitivity.py     민감도 분석 5개 조건
  │  S9     s9_figures.py         그림·표·사례 분석
  ▼  S10    s10_stats.py          부트스트랩 95% 구간, 부호 검정 → results.md
```

**핵심 정의:** 구간 배분 관련 몫 = (B 발견율 − Bw 발견율) / (B 발견율 − 무작위 발견율)
B와 Bw는 같은 위험점수, 같은 총검사량을 쓰고, Bw만 검사량을 구간 크기에 비례해 먼저 나눈 뒤 구간 안에서 고릅니다.

## 6. 저장소 구조

```
├─ README.md
├─ requirements.txt          패키지 버전 (고정)
├─ .gitignore                원본 데이터·중간 결과 업로드 방지
├─ src/                      전처리 · 모델 학습 · 평가 코드 (S1~S10)
├─ notebooks/
│   ├─ 01_data_exploration.ipynb   데이터 탐색 (중복, 생산구간, 구간별 불량률·공정 조건)
│   └─ 02_results_visualization.ipynb  실험 결과 시각화 (논문 그림, 610 dpi)
├─ figures/                  데이터 탐색 그림(eda_*) · 실험 결과 그림(fig01~fig07)
├─ results/                  실험 결과 요약 (results.md, 표, 통계 검정, 민감도)
├─ docs/                     실행 가이드, TabPFN 가이드, 코드 상세 설명
├─ data/raw/                 원본 데이터 위치 (저장소에는 없음)
└─ outputs/                  실행 중 생기는 중간 결과 (저장소에는 없음)
```

## 7. 실행 방법

```bash
conda create -n casting python=3.11 -y
conda activate casting
pip install -r requirements.txt
# KAMP 원본 CSV를 data/raw/DieCasting_Quality_Raw_Data.csv 로 저장

python src/preprocess.py
python src/make_splits.py          # 분할 지문 491aa35f2e4b 확인
python src/s5_scores.py
python src/s5b_naive_compare.py
python src/s6_select.py
python src/s7_metrics.py
python src/s8_sensitivity.py
python src/s9_figures.py
python src/s10_stats.py            # → outputs/results.md
```

- TabPFN(GPU)은 `docs/TabPFN_가이드.txt`, Windows 단계별 안내는 `docs/실행_가이드.txt`를 참고하세요.
- 노트북은 `notebooks/` 폴더에서 VS Code 또는 Jupyter로 엽니다. `01_data_exploration.ipynb`는 원본 CSV를, `02_results_visualization.ipynb`는 파이프라인 결과(`outputs/`의 `table1.csv`, `units.csv`, `selection_by_run.csv`)를 읽습니다.

## 8. 재현성

- 패키지 버전을 `requirements.txt`에 고정했습니다. scikit-learn 버전이 다르면 분할이 달라지는 것을 확인했습니다.
- `make_splits.py`가 출력하는 **분할 지문(`491aa35f2e4b`)**이 같으면 모두 같은 분할로 실험한 것입니다.
- 모든 시드는 `src/config.py`에 고정되어 있습니다.

## 9. 주의 사항

- KAMP 원본 데이터와 샷 단위 중간 결과(`outputs/`)는 재배포 제한으로 업로드하지 않습니다.
- TabPFN v3.5는 비상업(학술) 라이선스 모델입니다.

## 10. 주요 결과

검사율 20%, P1(그룹 분할 30회) 기준. 자세한 수치와 95% 구간은 [`results/results.md`](results/results.md), 그림 코드는 [`notebooks/02_results_visualization.ipynb`](notebooks/02_results_visualization.ipynb)에 있습니다.

| 모델 | P1 AUC | 구간 내 AUC | P2 AUC | B 발견율 | Bw 발견율 | 구간 배분 관련 몫 | P3 이득 | P2 이득 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 로지스틱 회귀 | 0.720 | 0.553 | 0.547 | 37.2% | 25.8% | 66.6% | +1.3%p | +1.4%p |
| XGBoost | 0.749 | 0.611 | 0.434 | 39.9% | 27.6% | 61.9% | +2.4%p | −0.7%p |
| TabPFN v2 | 0.756 | 0.615 | 0.464 | 40.6% | 28.8% | 57.5% | +3.5%p | −0.8%p |
| TabPFN v3.5 | 0.759 | 0.621 | 0.453 | 41.4% | 28.6% | 60.0% | +3.6%p | +0.7%p |
| 구간 기준선 (모델 없음) | 0.720 | — | — | — | — | — | — | — |

1. **공정값만으로 생산구간을 99.9% 맞힙니다.** 환경 변수 6개만으로도 100%입니다. 공정 조건과 생산구간이 분리되지 않습니다.
2. **위험도순 검사(B)는 무작위(20%)의 약 2배(37.2~41.4%)를 찾지만, 그 이득의 57.5~66.6%는 구간 배분과 관련됩니다.** 모델 없이 학습 자료의 구간 불량률 순으로만 배분해도(Ralloc) 34.8%를 찾습니다.
3. **구간 안에서의 선별 이득(+5.7~8.7%p)은 작지만 네 모델 모두 30회 중 30회 무작위보다 높았습니다.** 최신 TabPFN도 같은 양상입니다.
4. **학습에서 제외한 생산구간(P2)에서는 일관된 이득이 없었습니다(−0.8~+1.4%p).** 같은 구간의 근사 연속 배치(P3)에서는 +1.3~+3.6%p로 줄었습니다.
5. **기존 방식(원본 행 + 행 단위 무작위 분할)은 성능을 크게 부풀립니다.** XGBoost AUC 0.903 → 우리 방식 0.749, B 발견율 67.6% → 39.9%. 기존 방식은 평가 행의 65.8%가 학습에도 똑같이 들어 있었습니다.
6. **민감도 분석 5개 조건**(중복 유지, 불량 기준 변경, 구간 조각 처리, 예열 구간 제외, 배치 크기)에서 "구간 배분 몫 > 50%"와 "구간 내 이득 > 0"이 모두 유지되었습니다.

| 검사 이득 분해 | 미관찰 구간 · 연속 배치 이득 |
| --- | --- |
| ![](figures/fig04_gain_sources.png) | ![](figures/fig05_generalization.png) |

| 평가 환경별 ROC-AUC | 검사 전략별 발견율 |
| --- | --- |
| ![](figures/fig02_auc_settings.png) | ![](figures/fig03_strategy_recall.png) |

| 생산구간별 불량률 | 미관찰 구간별 이득 |
| --- | --- |
| ![](figures/fig01b_segment_defect_rate.png) | ![](figures/fig06_unseen_segments.png) |
