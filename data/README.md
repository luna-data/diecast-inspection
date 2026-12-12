# 데이터 출처와 입력 방법

## 데이터 출처

- 주 데이터는 KAMP 주조 품질보증 AI 데이터셋임.
- [KAMP 포털](https://www.kamp-ai.kr)에서 회원가입·로그인 후 ‘주조 품질보증’을 검색하여 내려받음.
- 데이터 구성과 분석 절차는 [분석실습 가이드북](https://www.kamp-ai.kr/mnt/dataset/97567180.pdf)에서 확인함.
- 동일 데이터의 공개 분석 사례는 [참고용 GitHub](https://github.com/JoshuaKim757/defect-prediction-die-casting)에서 확인 가능함.
- 원본 데이터의 공개·재배포 여부는 제공처의 이용조건에 따라 확인함.

## 입력 방법

- 원본 CSV를 `data/raw/DieCasting_Quality_Raw_Data.csv`에 배치함.
- 저장소 최상위 폴더에서 다음 명령으로 전처리를 실행함.

```bash
python code/src/preprocess.py
