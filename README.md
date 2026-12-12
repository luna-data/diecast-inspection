# TabPFN을 포함한 다이캐스팅 불량 검사 모델 비교와 생산구간별 검사 이득 분해 분석

**Segment-Level Decomposition of Inspection Gains Across Die-Casting Defect Prediction Models Including TabPFN**

덕성여자대학교 데이터사이언스학과 · 김홍빈, 강예은, 문지훈(교신저자)  
2026 한국디지털산업학회 추계학술대회 발표 연구

[전체 파일 ZIP 다운로드](https://github.com/luna-data/diecast-inspection/archive/refs/heads/main.zip) · [논문 PDF](visualization/paper.pdf) · [학회 발표자료 PDF](visualization/presentation.pdf) · [인터랙티브 웹 시연](https://glow-bush-71829934.figma.site)

## 1. 연구 배경

- 제한된 검사량으로 다이캐스팅 불량을 얼마나 발견할 수 있는지에 관심을 갖고 KAMP 공정 데이터를 분석함.
- 데이터 탐색에서 연속 중복 기록과 생산구간별 불량률 차이를 확인함.
- 여러 생산구간에서 위험점수가 높은 샷부터 검사하면 불량률이 높은 구간에 검사량이 집중될 수 있음.
- 전체 발견율을 구간 내 불량 선별과 구간 간 검사량 배분의 관점에서 분석하도록 비교 실험을 설계함.
- 분석 결과를 논문과 학회 발표로 발전시키고, 연구 코드·분석 결과·발표자료를 함께 공개함.

## 2. 연구 질문

1. 동일한 위험점수와 총검사량에서 구간별 검사량 배분 방식에 따른 발견율 차이는 얼마인가?
2. LR, XGBoost, TabPFN v2·v3.5에서도 같은 경향이 나타나는가?
3. 미관찰 생산구간과 기존 구간의 근사 배치에서도 검사 이득이 유지되는가?
4. 데이터 구성과 분할 방식에 따라 평가 결과는 얼마나 달라지는가?

## 3. 데이터와 평가 설계

### 데이터 출처 및 준비

- 주 데이터는 [KAMP 포털](https://www.kamp-ai.kr/)의 주조 품질보증 AI 데이터셋임.
- 포털에서 ‘주조 품질보증’을 검색하여 데이터와 관련 안내 자료를 확인함.
- 원본 CSV를 `data/raw/DieCasting_Quality_Raw_Data.csv`에 배치함.
- 상세 입력 방법과 전처리 기준은 [데이터 안내](data/README.md)에 정리함.
- 원본 데이터의 공개·재배포 여부는 제공처의 이용조건에 따라 확인함.

### 데이터 구성

| 항목 | 내용 |
| --- | --- |
| 원본 데이터 | 7,535행 |
| 분석 단위 | 연속 중복 2,918행 제거 후 4,617샷 |
| 불량 정의 | 두 캐비티 중 하나라도 불량 열 값이 양수인 샷 |
| 불량 샷 | 1,073샷, 전체의 23.2% |
| 입력 변수 | 공정·환경 변수 20개와 제품 종류 1개, 총 21개 |
| 생산구간 | 행 순서를 생산 순서로 가정하고 샷 번호 감소 또는 제품 종류 변경으로 추정한 6개 구간 |
| 짧은 구간 처리 | 20샷 미만 조각을 앞 구간에 병합 |

### 평가 환경

| 구분 | 구성 | 확인 목적 |
| --- | --- | --- |
| P1 혼합 평가 | 동일 공정값 그룹을 유지한 5겹 교차검증 × 6시드 | 기존 생산구간을 함께 평가할 때의 검사 성과 |
| P2 미관찰 구간 평가 | 한 구간씩 학습에서 제외하여 총 6회 평가 | 학습에서 보지 못한 구간의 적용 가능성 |
| P3 근사 배치 평가 | P1 평가 샷을 구간 내 행 순서로 20샷씩 구성 | 제한된 배치 안에서의 검사 이득 |

- P1에서는 동일 공정값 그룹이 학습과 평가에 걸치지 않도록 분할함.
- 같은 생산구간의 서로 다른 샷은 P1 학습과 평가에 함께 포함될 수 있음.
- P2에서는 제외 구간 전체의 ROC-AUC와 100샷 배치의 검사 이득을 계산함.
- P3는 평가 샷만 순서대로 묶은 근사 배치이며 완전한 시간순 학습·평가 분할과 구분됨.
- 검사율은 10%와 20%이며, 평가 샷 수와 검사율의 곱을 올림하여 검사 수를 결정함.
- 완성되지 않은 마지막 배치는 제외함.

### 관련 공개 분석 사례

- [다이캐스팅 불량 예측 공개 저장소](https://github.com/JoshuaKim757/defect-prediction-die-casting)
  - 동일 데이터의 구조와 불량 예측 접근을 살펴볼 수 있는 외부 분석 사례임.
  - 본 연구의 전처리·평가 설계와 실행 코드는 본 저장소의 [code/](code/)에 제공함.

## 4. 모델과 검사 전략

### 비교 모델

| 모델 | 역할 |
| --- | --- |
| 로지스틱 회귀(LR) | 선형 기준 모델 |
| XGBoost | 비선형 관계를 학습하는 트리 기반 모델 |
| TabPFN v2·v3.5 | 사전학습된 표형 데이터 모델 |

- 동일한 평가 분할에서 모델별 위험점수를 산출함.
- LR·XGBoost의 설정은 학습 자료 내부 검증의 평균 정밀도(AP)로 선택함.
- TabPFN은 기본 설정을 사용함.

### 검사 전략

| 전략 | 선정 방식 |
| --- | --- |
| A | 전체 무작위 검사의 기대 발견율 |
| B | 전체 평가 샷에서 위험점수가 높은 순으로 선택 |
| Bw | 구간별 평가 샷 수에 비례해 검사량을 배분한 뒤 구간 내 위험도순 선택 |
| Ralloc | 학습 자료의 구간별 불량률 순으로 배분한 뒤 구간 내 무작위 선택한 기대값 |

- B와 Bw는 동일한 모델 위험점수와 총검사량을 사용함.
- B와 Bw의 배분 방식 비교는 P1에서 수행함.
- A와 Ralloc은 개별 샷의 모델 위험점수를 사용하지 않음.
- C·D 다양성 전략과 민감도 분석은 보조 분석으로 코드와 상세 결과에 보관함.

### 성과 지표

- 발견율은 전체 평가 불량 샷 중 검사로 발견한 비율임.
- 아래 수식의 `R_A`, `R_B`, `R_Bw`는 각 전략의 발견율임.

| 지표 | 계산식 |
| --- | --- |
| 전체 추가 이득 | `R_B − R_A` |
| 구간 내 선별 이득 | `R_Bw − R_A` |
| 배분 관련 차이 | `R_B − R_Bw` |
| 배분 관련 비중 | `(R_B − R_Bw) / (R_B − R_A)` |

- 배분 관련 비중은 무작위 대비 전체 추가 이득 중 B와 Bw의 차이가 차지하는 몫임.
- 이 분해는 전략 간 발견율 차이이며 구간 배분의 독립적인 인과효과를 추정한 결과는 아님.

## 5. 주요 결과

아래 표는 **논문에 보고한 검사율 20%의 결과**임.

CPU 재실행에서는 XGBoost의 일부 수치가 보고값과 일치하지 않아 [재현 비교표](visualization/validation/cpu_reproduction_comparison.csv)에 별도로 기록함.

| 모델 | P1 B 발견율 | P1 Bw 발견율 | 배분 관련 비중 | P3 이득 | P2 이득 |
| --- | --- | --- | --- | --- | --- |
| LR | 37.2% | 25.8% | 66.6% | +1.3%p | +1.4%p |
| XGBoost | 39.9% | 27.6% | 61.9% | +2.4%p | −0.7%p |
| TabPFN v2 | 40.6% | 28.8% | 57.5% | +3.5%p | −0.8%p |
| TabPFN v3.5 | 41.4% | 28.6% | 60.0% | +3.6%p | +0.7%p |

### 생산구간별 검사량 배분

- P1에서 네 모델 모두 B의 발견율이 Bw보다 높게 나타남.
- 두 전략의 차이는 무작위 대비 전체 추가 이득의 57.5~66.6%를 차지함.
- 개별 샷의 모델 위험점수 없이 학습 구간별 불량률을 활용한 Ralloc도 34.8%를 발견함.
- 전체 발견율을 해석할 때 구간 내 선별과 구간별 검사량 배분을 함께 고려할 필요가 있음.

![검사율 20%에서 무작위 대비 발견율 이득의 구성](visualization/figures/fig04_gain_sources.png)

### 미관찰 구간과 근사 배치

- P2의 추가 이득은 −0.8~+1.4%p로 모델 전반에 걸친 일관된 추가 이득은 확인되지 않음.
- P3의 평균 추가 이득은 +1.3~+3.6%p임.
- P2와 P3는 학습 구간 포함 여부와 배치 크기가 달라 직접적인 우열 비교에 한계가 있음.

![미관찰 구간과 근사 배치의 무작위 대비 발견율 차이](visualization/figures/fig05_generalization.png)

### 데이터 구성과 분할 방식 비교

- 원본 행 무작위 분할에서 XGBoost의 ROC-AUC는 0.903, B 발견율은 67.6%임.
- 중복 제거 후 그룹 분할 P1에서는 각각 0.749와 39.9%임.
- 원본 행 분할에서 평가 행의 65.8%에 대해 학습 자료에 동일 공정값의 행이 존재함.
- 중복 제거와 분할 기준이 함께 변경되므로 차이 전체를 그룹화 또는 누수의 효과로 단정하지 않음.

전체 수치와 통계는 [상세 결과](visualization/results/results.md), 모델별 요약은 [table1.csv](visualization/results/table1.csv)에 정리함.

### 연구 한계

- 공식 생산 이력 없이 행 순서와 샷 번호·제품 종류를 이용해 생산구간을 추정함.
- 단일 데이터셋의 6개 구간을 분석했으므로 다른 제조 데이터에서 재현성 검증이 필요함.
- 모델 간 수치 차이만으로 통계적 우위를 단정하지 않음.

## 6. 폴더 구성과 논문 연결

| 위치 | 내용 | 논문 연결 |
| --- | --- | --- |
| `data/` | 데이터 출처와 원본 배치 안내 | 2.1 |
| `code/notebooks/00_reproduce_research.ipynb` | 단계별 전체 분석 실행 | 전체 재현 순서 |
| `code/notebooks/01_data_exploration.ipynb` | 중복·라벨·구간·공정 조건 탐색 | 연구 배경, 2.1 |
| `code/src/preprocess.py`, `make_splits.py` | 전처리와 평가 자료 구성 | 2.1 |
| `code/src/s5_scores.py`, `s5_tabpfn.py` | CPU 모델과 TabPFN 위험점수 산출 | 2.2 |
| `code/src/s6_select.py`, `s7_metrics.py` | 검사 대상 선정과 발견율·이득 계산 | 2.2, 3.1·3.2 |
| `code/src/s5b_naive_compare.py` | 원본 행 무작위 분할 비교 | 3.2 |
| `code/src/s8_sensitivity.py` | CPU 모델의 보조 민감도 분석 | 보조 분석 |
| `code/src/s9_figures.py`, `s10_stats.py` | 진단 그림·요약표·부트스트랩 통계 | 결과 분석 |
| `code/notebooks/02_results_visualization.ipynb` | 논문·발표용 개별 그래프 | 3.1·3.2 |
| `code/docs/` | TabPFN 실행 안내 | 재현 안내 |
| `visualization/figures/` | 탐색·실험 그래프 | 시각화 결과 |
| `visualization/results/` | 논문 보고 CSV·통계·요약 결과 | 보고 수치 |
| `visualization/validation/` | CPU 재실행 결과·환경·검사 로그 | 재현 비교 |
| `visualization/paper.pdf` | 최종 논문 PDF | 논문 |
| `visualization/presentation.pdf` | 학회 발표자료 PDF | 학회 발표 |

- 파이프라인 재실행 결과는 저장소 최상위 `outputs/`에 생성함.
- 새로 생성하는 그림은 `visualization/figures/`에 저장함.
- `visualization/results/`는 보관된 보고 결과이므로 재실행 결과와 구분하여 비교함.

## 7. 다운로드와 실행 방법

### 전체 파일 다운로드

- 상단의 **전체 파일 ZIP 다운로드** 또는 GitHub의 **Code → Download ZIP**을 이용함.
- 압축 해제 후 README와 requirements.txt가 있는 저장소 최상위 폴더에서 실행함.
- 원본 CSV와 TabPFN 모델 가중치는 별도로 준비함.

### 기본 환경 설치

```bash
conda create -n casting python=3.11 -y
conda activate casting
python -m pip install -r requirements.txt
```

### 전처리와 CPU 모델 실행

원본 CSV를 `data/raw/DieCasting_Quality_Raw_Data.csv`에 배치한 뒤 실행함.

```bash
python code/src/preprocess.py
python code/src/make_splits.py
python code/src/s5_scores.py
```

### TabPFN 실행

- 네 모델 전체 결과를 생성하려면 TabPFN 예측을 추가로 계산해야 함.
- [TabPFN 실행 안내 폴더](code/docs/)에서 설치와 모델 이용에 필요한 설정을 확인함.
- 기본 requirements.txt에는 TabPFN·PyTorch·모델 가중치가 포함되지 않음.

```bash
python code/src/s5_tabpfn.py --quick
python code/src/s5_tabpfn.py
```

- CPU 모델만 계산하려면 TabPFN 단계를 생략함.
- 후속 결과에는 예측이 완료된 모델만 포함됨.

### 검사 전략·지표·시각화 실행

```bash
python code/src/s6_select.py
python code/src/s7_metrics.py
python code/src/s5b_naive_compare.py
python code/src/s8_sensitivity.py
python code/src/s9_figures.py
python code/src/s10_stats.py
```

- 민감도 분석을 생략하려면 `s8_sensitivity.py` 실행을 건너뜀.
- `s9_figures.py`는 초기 진단 그림과 `outputs/table1.csv`를 생성함.
- 논문·발표용 개별 그래프는 `code/notebooks/02_results_visualization.ipynb`를 위에서 아래로 실행하여 생성함.
- 기본 분할 지문은 `491aa35f2e4b`이며 입력 자료와 라이브러리 버전을 함께 확인함.

### 노트북 실행

- [전체 재현 노트북](code/notebooks/00_reproduce_research.ipynb): 설명을 따라 단계별 실행
- [데이터 탐색 노트북](code/notebooks/01_data_exploration.ipynb): 전처리·평가 설계의 근거 확인
- [결과 시각화 노트북](code/notebooks/02_results_visualization.ipynb): 논문·발표용 그래프 생성
- [코드 안내](code/README.md): 파일별 입력·출력과 실행 순서 확인

## 8. 코드 검사와 재현 범위

### 원본 데이터 없이 가능한 검사

```bash
python -m compileall -q code/src
python -m unittest discover -s code/tests -v
```

- 회귀 검사에서는 구간별 검사 수 배분, 점수 동점 처리, 중단된 예측 파일의 완성 여부 판정을 확인함.
- 노트북 텍스트 셀에는 분석 목적·입력·해석을, 코드 셀에는 계산과 경로 설정에 필요한 주석을 작성함.

### 저장된 검증 기록

- 원본 CSV를 이용한 CPU 모델·평가 파이프라인 재실행 결과를 보관함.
- Python 구문 검사와 회귀 검사 5개를 수행한 기록을 포함함.
- CPU 재실행 단계는 [파이프라인 검사 기록](visualization/validation/pipeline_checks.txt)에 정리함.
- 보고값과 재실행 값의 차이는 [재현 비교표](visualization/validation/cpu_reproduction_comparison.csv)에 정리함.
- XGBoost의 일부 수치는 보고값과 일치하지 않으며 원인 확인이 필요함.
- TabPFN 전체 재학습은 저장된 CPU 검증 범위에 포함되지 않음.
- 기본 requirements.txt만으로 TabPFN 두 버전의 실행 환경과 모델 체크포인트까지 고정되지는 않음.
- TabPFN 실행 시 패키지 버전 등의 정보는 `outputs/tabpfn_log.csv`에 기록함.
- P1 분할·배치는 샷을 공유하므로 부호 검정과 분할 단위 부트스트랩 해석에 의존성을 고려해야 함.
- Linux에서 한글 그림이 깨지면 Noto Sans CJK KR 등 한글 글꼴 설치가 필요함.

## 9. 참고자료

- Park와 Youm, 다이캐스팅 공정 데이터 기반 품질 예측 연구, Scientific Reports, 2023.
- Roberts 등, 구조적 의존성을 고려한 교차검증 연구, Ecography, 2017.
- [KAMP 데이터 제공 포털](https://www.kamp-ai.kr/)
- [동일 데이터의 공개 분석 사례](https://github.com/JoshuaKim757/defect-prediction-die-casting)
- [Prior Labs TabPFN-3.5 기술 보고서](https://priorlabs.ai/technical-reports/tabpfn-3-5)
