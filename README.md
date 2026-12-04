# 학생 성적 예측 및 학습 분석 CLI

공개 UCI Student Performance 데이터셋으로 학생의 최종 성적(G3, 0~20)을 예측하는 회귀 프로젝트입니다.

## 기능
1. 입력한 학생 정보로 최종 성적 예측
2. 학습 시간(studytime)을 1~4로 바꿔 시나리오 비교
3. 결석(absences) 횟수에 따른 예측 시나리오 비교

## 실행 방법
Python 3.10 이상 권장. 프로젝트 폴더에서 터미널을 열고:

```bash
python -m pip install -r requirements.txt
python train.py
python app.py
```

첫 실행 시 `train.py`가 UCI 데이터셋을 다운로드하고 모델을 학습합니다. 인터넷 다운로드가 실패하면 아래 수동 방법을 사용하세요.

## 수동 데이터 다운로드
UCI Machine Learning Repository의 Student Performance 데이터셋:
https://archive.ics.uci.edu/dataset/320/student+performance

페이지에서 student.zip을 다운로드해 압축을 풀고, `student-mat.csv` 파일을 `data/` 폴더에 넣은 뒤 `python train.py`를 실행합니다.

## 모델과 평가
`train.py`는 80/20 학습-테스트 분할(random_state=42)에서 Random Forest, Extra Trees, HistGradientBoosting 회귀 모델을 비교합니다. R², MAE, RMSE를 출력하고 R²가 가장 높은 모델을 `models/grade_model.joblib`로 저장합니다. 결과는 `models/metrics.txt`에 기록됩니다.

회귀 모델은 분류의 정확도(accuracy)를 그대로 사용하지 않으므로 R²와 오차 지표를 평가에 사용합니다. 수업 안내문의 '80% 이상' 기준을 R²로 해석할 수 있는지는 담당 교수님의 기준 확인이 필요합니다. 성능 수치는 실행 결과를 보고서에 기재하세요.

## 데이터 및 출처
Cortez, P. et al. (2008). *事Student Performance*. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T

데이터는 포르투갈 중등학교 학생의 수학/포르투갈어 성적 및 관련 정보를 포함합니다. 본 프로젝트는 수학 데이터(`student-mat.csv`)의 G3를 예측합니다.

## 주의
- 예측은 데이터 기반 추정이며 실제 성적을 보장하지 않습니다.
- 학습 시간/결석 시나리오는 다른 입력을 고정한 비교이며 인과관계를 증명하지 않습니다.
- 실제 제출 전 코드 실행, 결과 확인, 본인이 이해한 내용으로 보고서 보완이 필요합니다.
