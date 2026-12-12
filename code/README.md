# 연구 코드 실행 순서

- 설명을 따라 단계별로 실행하려면 notebooks/00_reproduce_research.ipynb를 사용함.
- 데이터 탐색은 notebooks/01_data_exploration.ipynb, 개별 결과 그래프는 notebooks/02_results_visualization.ipynb에 정리함.
- 전체 알고리즘은 src/의 Python 파일로 제공하며 텍스트 셀에서 입력·목적·출력과 논문 대응 절을 설명함.
- 설치와 CLI 실행은 저장소 루트 README, 추가 안내는 docs/를 참고함.

| 파일 | 입력 | 출력과 역할 |
| --- | --- | --- |
| preprocess.py | data/raw 원본 CSV | outputs/units.csv, 중복·라벨·구간·공정 그룹 |
| make_splits.py | units.csv | splits.csv, batches.csv, 분할 지문 |
| s5_scores.py | units.csv, splits.csv | CPU 모델 평가 샷 위험점수 |
| s5_tabpfn.py | 같은 데이터와 분할 | 별도 설치한 TabPFN 위험점수 |
| s6_select.py | 점수·평가 단위 | selections.csv.gz, 전략별 검사 대상 |
| s7_metrics.py | 선정 결과와 정답 | 발견율, 배분 관련 비중, AUC·AP, 진단 결과 |
| s5b_naive_compare.py | 중복 유지 원본 | 원본 행 무작위 분할 비교 |
| s8_sensitivity.py | 기본 결과와 변형 데이터 | CPU 모델 민감도 비교 |
| s9_figures.py | 선정·지표 | 초기 진단 그림, table1.csv |
| s10_stats.py | 선정·지표·보조 결과 | 부트스트랩 신뢰구간과 결과 문서 |
| config.py | 공통 상수 | 입력 변수, 예산, 시드, 경로 |
| common.py | 공통 자료 | 예측 완성 여부 확인, 통계·집계 함수 |

원본과 실행 결과는 저장소 최상위의 data/와 outputs/를 기준으로 읽음.
P3는 100개 생산 샷 전부를 관측한 배치와 구분되며, P1 평가 샷 약 20개로 구성됨.
검사 전략 A·Ralloc은 기대 발견 수를 계산하고, B·Bw는 모델 점수로 실제 선정한 샷을 평가함.
