# TabPFN을 포함한 다이캐스팅 불량 검사 모델 비교와 생산구간별 검사 이득 분해 분석

**Segment-Level Decomposition of Inspection Gains Across Die-Casting Defect Prediction Models Including TabPFN**

덕성여자대학교 데이터사이언스학과 · 김홍빈, 강예은, 문지훈 교신저자
2026 한국디지털산업학회 추계학술대회 발표 연구

[전체 파일 ZIP 다운로드](https://github.com/luna-data/diecast-inspection/archive/refs/heads/main.zip) · [논문 PDF](visualization/paper.pdf) · [학회 발표자료 PDF](visualization/presentation.pdf) · [인터랙티브 웹 시연](https://glow-bush-71829934.figma.site)

## 1. 문제에서 논문과 학회 발표까지

제한된 검사량으로 다이캐스팅 불량을 얼마나 발견할 수 있는지에 관심을 갖고 KAMP 공정 데이터를 분석하였다.
데이터 탐색에서 연속 중복 기록과 생산구간별 불량률 차이를 확인하였다.
이 차이를 바탕으로 동일한 모델 위험점수와 총검사량에서 구간별 검사량 배분을 바꾸는 비교 실험을 설계하였다.
분석 결과를 논문으로 정리하고 학회에서 발표하였다. 저장소는 데이터 탐색부터 평가, 시각화까지의 코드와 결과, 발표자료를 제공한다.

여러 생산구간에서 위험점수가 높은 샷부터 고르면 불량률이 높은 구간에 검사가 집중될 수 있다.
이때 전체 발견율을 구간 내 불량 샷 선별과 구간 간 검사량 배분이라는 관점에서 살펴볼 필요가 있다.

## 2. 연구 질문

1. 같은 위험점수와 검사량에서 구간별 검사량 배분 방식에 따른 발견율 차이는 얼마인가?
2. LR, XGBoost, TabPFN v2·v3.5에서도 같은 경향이 나타나는가?
3. 학습에서 제외한 생산구간과 기존 구간의 근사 배치에서도 검사 이득이 유지되는가?
4. 원본 행 무작위 분할과 중복 제거 후 그룹 분할에서 평가 결과는 얼마나 달라지는가?

## 3. 데이터와 평가 설계

| 항목 | 구성 |
| --- | --- |
| 데이터 | KAMP 주조 품질보증 데이터 7,535행 |
| 전처리 | 연속 중복 2,918행 제거 후 4,617샷 |
| 불량 정의 | 두 캐비티 중 하나라도 불량 열 값이 양수인 샷. 총 1,073샷, 23.2% |
| 입력 | 공정·환경 변수 20개와 제품 종류 1개, 총 21개 |
| 생산구간 | 기록 순서와 샷 번호 감소·제품 종류 변경을 이용해 추정한 6개 구간 |
| P1 | 동일 공정값 그룹을 유지한 5겹 교차검증 × 6시드. 같은 구간의 다른 샷은 학습에 포함될 수 있음 |
| P2 | 한 구간씩 학습에서 제외한 6회 평가. 제외 구간 전체 AUC와 100샷 배치 이득 계산 |
| P3 | P1 평가 샷을 구간 내 기록 순서로 약 20개씩 묶은 근사 배치. 완전한 시간순 학습·평가 분할과 구분됨 |
| 검사율 | 평가 샷의 10%, 20%. 검사 수는 올림하고 완성되지 않은 마지막 배치는 제외 |

- 데이터 출처는 [KAMP 인공지능 제조 플랫폼](https://www.kamp-ai.kr/)의 주조 품질보증 AI 데이터셋임.
- 데이터 구성과 분석 절차는 [KAMP 주조 품질보증 분석실습 가이드](https://www.kamp-ai.kr/mnt/dataset/97567180.pdf)에서 확인함.
- 원본 CSV는 KAMP에서 확보하여 `data/raw/DieCasting_Quality_Raw_Data.csv`에 저장함.
- 상세 입력 방법은 [data 안내](data/README.md)를 참고함.
- 원본 CSV와 실행 중간 파일은 Git 추적 제외 대상으로 설정함. 모델 가중치는 별도로 확보함.

## 4. 모델과 검사 전략

선형 기준 모델 LR, 비선형 트리 모델 XGBoost, 사전학습 표형 데이터 모델 TabPFN의 두 버전을 비교하였다.
LR·XGBoost 설정은 학습 자료 내부 검증 AP로 선택하고 TabPFN은 기본 설정을 사용하였다.

| 전략 | 선정 방식 |
| --- | --- |
| A | 전체 무작위 검사의 기대 발견율 |
| B | 전체 평가 샷에서 위험점수 상위 샷 선택 |
| Bw | 구간별 평가 샷 수에 비례해 검사량을 먼저 배분한 뒤 구간 내 위험도순 선택 |
| Ralloc | 학습 자료의 구간별 불량률 순으로 배분하고 구간 내 무작위 선택한 기대값 |

발견율은 전체 평가 불량 샷 중 검사로 찾은 비율이다.
B와 Bw는 같은 모델 위험점수와 총검사량을 사용하며, 이 비교는 P1에서 수행한다.

- 전체 추가 이득은 `R_B − R_A`
- 구간 내 선별 이득은 `R_Bw − R_A`
- 배분 관련 차이는 `R_B − R_Bw`
- 배분 관련 비중은 `(R_B − R_Bw) / (R_B − R_A)`

이 분해는 전략 간 발견율 차이이며 구간 배분의 독립적인 인과효과를 추정한 결과로 해석하지 않는다.
C·D 다양성 전략과 민감도 분석은 연구 과정에서 수행한 보조 분석으로 코드와 상세 결과에 함께 보관한다.

## 5. 주요 결과

**아래는 논문에 보고한 결과이다. 이번 원본 데이터 재실행에서는 XGBoost의 일부 수치가 일치하지 않아 [재현 비교표](visualization/validation/cpu_reproduction_comparison.csv)에 별도로 기록하였다.**

검사율 20%의 보고 결과이며, 이 표는 기존 연구 결과를 정리한 것이다.

| 모델 | P1 B 발견율 | P1 Bw 발견율 | 배분 관련 비중 | P3 이득 | P2 이득 |
| --- | --- | --- | --- | --- | --- |
| LR | 37.2% | 25.8% | 66.6% | +1.3%p | +1.4%p |
| XGBoost | 39.9% | 27.6% | 61.9% | +2.4%p | −0.7%p |
| TabPFN v2 | 40.6% | 28.8% | 57.5% | +3.5%p | −0.8%p |
| TabPFN v3.5 | 41.4% | 28.6% | 60.0% | +3.6%p | +0.7%p |

- P1에서 네 모델 모두 B의 발견율이 Bw보다 높았다. 두 방식의 차이는 전체 추가 이득의 57.5~66.6%였다.
- 모델 위험점수 없이 학습 구간별 불량률을 이용한 Ralloc도 34.8%를 발견하였다.
- 미관찰 구간 P2의 이득은 −0.8~+1.4%p로 모델 전반에 걸친 일관된 추가 이득은 확인되지 않았다.
- P2와 P3는 학습 구간 포함 여부와 배치 크기가 달라 직접적인 우열 비교에 한계가 있다.
- 원본 행 무작위 분할에서 XGBoost AUC는 0.903, B 발견율은 67.6%였다. 중복 제거 후 그룹 분할 P1에서는 0.749와 39.9%였다. 데이터 구성과 분할 기준이 함께 변경된 비교이다.
- 원본 행 분할에서 평가 행의 65.8%에 대해 학습 자료에 동일 공정값의 행이 존재하였다.

![검사 이득 구성](visualization/figures/fig04_gain_sources.png)

![미관찰 구간과 근사 배치의 검사 이득](visualization/figures/fig05_generalization.png)

전체 수치와 통계는 [상세 결과](visualization/results/results.md), 모델별 요약은 [table1.csv](visualization/results/table1.csv)에 있다.
공식 생산 이력 없이 단일 데이터셋의 6개 구간을 추정했으므로 추가 데이터에서 재현성 검증이 필요하다.

## 6. 폴더와 논문 연결

| 위치 | 내용 | 논문 연결 |
| --- | --- | --- |
| `data/` | 출처와 원본 배치 안내 | 2.1 데이터 |
| `code/notebooks/00_reproduce_research.ipynb` | 설명을 따라 단계별로 전체 분석 실행 | 전체 재현 순서 |
| `code/notebooks/01_data_exploration.ipynb` | 중복, 라벨, 구간, 공정 조건 탐색 | 연구 배경, 2.1 |
| `code/src/preprocess.py`, `make_splits.py` | 전처리와 P1·P2·P3 구성 | 2.1 |
| `code/src/s5_scores.py`, `s5_tabpfn.py` | CPU 모델과 TabPFN 위험점수 | 2.2 |
| `code/src/s6_select.py`, `s7_metrics.py` | 검사 대상 선정과 발견율·이득 분해 | 2.2, 3.1·3.2 |
| `code/src/s5b_naive_compare.py` | 원본 행 무작위 분할 비교 | 3.2 |
| `code/src/s8_sensitivity.py` | CPU 모델의 보조 민감도 분석 | 보조 분석 |
| `code/src/s9_figures.py`, `s10_stats.py` | 진단 그림, 요약표, 부트스트랩 통계 | 결과 분석 |
| `code/notebooks/02_results_visualization.ipynb` | 발표·논문용 개별 그래프 | 3.1 그림 1, 3.2 그림 2 |
| `code/docs/` | 실행과 TabPFN 설치 상세 안내 | 재현 안내 |
| `visualization/figures/` | 기존 탐색·실험 그래프 | 시각화 결과 |
| `visualization/validation/` | 이번 CPU 재실행·환경·검사 로그 | 기존 보고값과 재현 비교 |
| `visualization/results/` | 기존 CSV·통계·요약 결과 | 보고 수치 |
| `visualization/paper.pdf` | 최종 논문 PDF | 연구 배경·방법·결과 |
| `visualization/presentation.pdf` | 학회 발표자료 PDF | 학회 발표 |

파이프라인 결과는 `outputs/`에 생성되고, 새 그림은 `visualization/figures/`에 저장된다.
`visualization/results/`는 보관된 보고 결과이다. 재실행 결과와 비교할 때 파일 위치를 구분한다.

## 7. 전체 다운로드와 실행

단계별 노트북 실행은 [전체 재현 노트북](code/notebooks/00_reproduce_research.ipynb), 각 코드의 입출력은 [code 안내](code/README.md)를 참고한다.

상단 **전체 파일 ZIP 다운로드** 또는 GitHub의 **Code → Download ZIP**으로 한 번에 내려받은 후 압축을 해제한다.
터미널의 작업 위치를 README와 requirements.txt가 있는 저장소 최상위 폴더로 설정한다.

```bash
conda create -n casting python=3.11 -y
conda activate casting
python -m pip install -r requirements.txt
```

원본 CSV를 `data/raw/DieCasting_Quality_Raw_Data.csv`에 넣고 다음을 실행한다.

```bash
python code/src/preprocess.py
python code/src/make_splits.py
python code/src/s5_scores.py
```

네 모델 전체 결과에는 TabPFN 예측이 추가로 필요하다. [TabPFN 설치 안내](code/docs/TabPFN_가이드.txt)에 따라 PyTorch·TabPFN과 모델 이용에 필요한 설정을 완료한 뒤 실행한다.
기본 requirements.txt는 CPU 분석 환경이며 TabPFN 패키지와 모델 가중치를 포함하지 않는다.

```bash
python code/src/s5_tabpfn.py --quick
python code/src/s5_tabpfn.py
```

CPU 모델만 계산하려면 TabPFN 단계를 건너뛸 수 있다. 이때 재생성되는 표에는 계산이 완료된 모델만 포함된다.

```bash
python code/src/s6_select.py
python code/src/s7_metrics.py
python code/src/s5b_naive_compare.py
python code/src/s8_sensitivity.py
python code/src/s9_figures.py
python code/src/s10_stats.py
```

민감도 분석을 생략할 경우 S8을 건너뛰어도 된다.
`s9_figures.py`는 초기 진단 그림과 `outputs/table1.csv`를 생성한다.
논문·발표용 개별 그래프는 이후 `code/notebooks/02_results_visualization.ipynb`를 위에서 아래로 실행해 생성한다.
기본 분할 지문은 `491aa35f2e4b`이며 라이브러리 버전과 입력 자료가 일치하는지 함께 확인한다.

## 8. 코드 검사와 재현 범위

원본 데이터 없이 다음 검사를 실행할 수 있다.

```bash
python -m compileall -q code/src
python -m unittest discover -s code/tests -v
```

회귀 검사는 구간별 검사 수 배분, 점수 동점 처리, 중단된 예측 파일의 완성 여부 판정을 확인한다.
노트북 텍스트 셀에는 분석 목적·입력·출력 해석을, 코드 셀에는 경로와 계산에 필요한 주석을 담았다.

이번 검토에서는 원본 CSV로 CPU 모델과 평가 파이프라인을 재실행하고 기존 보고 수치와 비교하였다.
Python 구문 검사와 회귀 검사 5개를 수행함. CPU 재실행 단계는 visualization/validation/pipeline_checks.txt에 기록함.
CPU 보고값과 재실행 값은 [재현 비교표](visualization/validation/cpu_reproduction_comparison.csv)에 기록함. TabPFN 전체 재학습에는 별도 모델 환경이 필요함.
Linux에서 한글 그림이 깨지면 Noto Sans CJK KR 등 한글 글꼴을 설치해야 한다.
TabPFN 설치 버전은 기존 실행 로그 `outputs/tabpfn_log.csv`에 기록되며, 기본 requirements.txt만으로 두 버전의 모델 환경까지 고정되지는 않는다.
P1 분할·배치는 샷을 공유하므로 부호 검정과 분할 단위 부트스트랩의 해석에도 의존성을 고려해야 한다.

## 9. 참고자료

- Park와 Youm, 다이캐스팅 공정 데이터 기반 품질 예측 연구, Scientific Reports, 2023.
- Roberts 등, 구조적 의존성을 고려한 교차검증 연구, Ecography, 2017.
- [KAMP 데이터 분석실습 가이드](https://www.kamp-ai.kr/mnt/dataset/97567180.pdf)
- [Prior Labs TabPFN-3.5 기술 보고서](https://priorlabs.ai/technical-reports/tabpfn-3-5)
