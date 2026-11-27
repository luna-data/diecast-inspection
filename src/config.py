"""프로젝트 공통 설정 (경로, 변수 목록, 실험 상수).

모든 스크립트는 이 파일만 바라본다. 값을 바꿀 일이 있으면 여기서 한 번만 바꾼다.
경로는 이 파일 위치를 기준으로 계산하므로, VS Code 터미널이 어느 폴더에 있든
(또는 F5로 실행하든) 같은 파일을 읽고 쓴다.
"""
from pathlib import Path

# ---------------------------------------------------------------- 경로
ROOT = Path(__file__).resolve().parents[1]          # 프로젝트 최상위 폴더
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "DieCasting_Quality_Raw_Data.csv"   # KAMP 원본 파일 이름 그대로
OUT_DIR = ROOT / "outputs"

# ---------------------------------------------------------------- 변수
# 모델 입력으로 쓰는 공정·환경 변수 20개 (값이 하나뿐인 8개 열은 제외)
PROC_VARS = [
    "Velocity_1", "Velocity_2", "Velocity_3", "High_Velocity",
    "Cylinder_Pressure", "Rapid_Rise_Time", "Biscuit_Thickness",
    "Clamping_Force", "Cycle_Time", "Pressure_Rise_Time", "Casting_Pressure",
    "Spray_Time", "Spray_1_Time", "Spray_2_Time", "Melting_Furnace_Temp",
    "Air_Pressure", "Coolant_Temp", "Coolant_Pressure",
    "Factory_Temp", "Factory_Humidity",
]
# 변수 그룹 (런 식별 분석용: 환경 6개 / 기계 14개)
ENV_VARS = ["Melting_Furnace_Temp", "Air_Pressure", "Coolant_Temp",
            "Coolant_Pressure", "Factory_Temp", "Factory_Humidity"]
MACHINE_VARS = [v for v in PROC_VARS if v not in ENV_VARS]

# 원본에 있지만 값이 하나뿐이라 제외하는 열 (전처리에서 실제로 상수인지 다시 확인함)
CONST_VARS_EXPECTED = [
    "Air_Pressure_Min", "Air_Pressure_Max", "Coolant_Temp_Min", "Coolant_Temp_Max",
    "Factory_Temp_Min", "Factory_Temp_Max", "Factory_Humidity_Min", "Factory_Humidity_Max",
]

# 불량 유형 13개 × 캐비티 2개 = 26개 열 (값 0~3)
DEFECT_TYPES = [
    "Short_Shot", "Bubble", "Exfoliation", "Blow_Hole", "Stain", "Dent",
    "Deformation", "Contamination", "Impurity", "Crack", "Scratch",
    "Buring_Mark", "Inclusions",
]
DEFECT_COLS_1 = [f"{t}_1" for t in DEFECT_TYPES]
DEFECT_COLS_2 = [f"{t}_2" for t in DEFECT_TYPES]
DEFECT_COLS = DEFECT_COLS_1 + DEFECT_COLS_2

# 모델 입력 = 제품 종류 + 공정 변수 20개.
# 아래 LEAK_COLS는 절대로 입력에 넣지 않는다 (make_splits.py가 검사함).
FEATURES = ["Product_Type"] + PROC_VARS
LEAK_COLS = (["row_id", "file_row", "id", "Shot", "run", "pos_in_run", "grp",
              "y1", "y2", "y", "max_defect_value"]
             + [f"t_{t}" for t in DEFECT_TYPES] + DEFECT_COLS)

# ---------------------------------------------------------------- 전처리 규칙
MIN_RUN_SIZE = 20       # 이보다 짧은 런 조각은 앞 런에 병합 (또는 --drop-fragment로 제외)
GROUP_ROUND = 6         # 그룹(같은 공정값) 판정 시 소수점 반올림 자리수

# ---------------------------------------------------------------- 평가 설계 (S4)
P1_SEEDS = [0, 1, 2, 3, 4, 5]   # 그룹 분할 반복 시드 6개
P1_FOLDS = 5                     # 5폴드 → 6 × 5 = 30회
BATCH_SHOTS = [50, 100, 200]     # 연속 배치 크기(샷). 본 분석은 100, 나머지는 민감도
MAIN_BATCH_SHOTS = 100
BUDGETS = [0.10, 0.20]           # 검사 예산 (S6에서 사용)
MAIN_BUDGET = 0.20               # 본문 그림·표에 쓰는 예산

# ---------------------------------------------------------------- 점수 계산 (S5)
N_JOBS = 4                       # CPU 코어 사용 수 (노트북이 느려지면 2로)
LR_C_GRID = [0.1, 1, 10]
XGB_DEPTHS = [3, 5, 7]
XGB_LRS = [0.05, 0.1]
XGB_TREES = 300                  # 최대 트리 수 (조기종료로 줄어듦)
XGB_EARLY_STOP = 30              # 검증 성능이 30번 연속 안 오르면 멈춤
CPU_MODELS = ["LR", "XGB", "RunRate", "ProductRate"]   # RunRate = 런 소속 기준선, ProductRate = 제품 기준선
TABPFN_VERSIONS = ["v2", "v3.5"]
MAIN_MODEL = "XGB"               # 그림 2·3과 사례 분석에 쓰는 대표 모델

# ---------------------------------------------------------------- 선정·지표 (S6~S7)
ALPHAS = [2, 3, 5]               # D 전략: 상위 α×k 후보 안에서 다양하게
N_REGIONS = 10                   # 공정 영역 커버리지용 k-means 영역 수
RANDOM_DRAWS = 30                # 무작위(A)의 커버리지 계산용 반복 수 (발견율은 기대값으로 계산)
MIN_TYPE_POSITIVES = 50          # 유형 커버리지에 쓰는 불량 유형의 최소 샷 수

# ---------------------------------------------------------------- 통계·그림 (S9~S10)
N_BOOT = 2000                    # 런 단위 부트스트랩 반복 수
FIG_DIR = ROOT / "figures"

# ---------------------------------------------------------------- 재현 확인용 기대값 (기본 설정일 때)
EXPECTED = {
    "raw_rows": 7535,
    "units": 4617,
    "runs": 6,
    "groups": 4361,
    "run_sizes": [1099, 1157, 397, 600, 729, 635],
    "defects": 1073,
    "p1_fingerprint": "491aa35f2e4b",   # requirements.txt 버전으로 만든 P1 분할의 지문
}
