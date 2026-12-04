"""CLI application: predict student final grade and explore simple scenarios."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "grade_model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        print("모델 파일이 없습니다. 먼저 python train.py 를 실행하세요.")
        raise SystemExit(1)
    return joblib.load(MODEL_PATH)


def get_input():
    """Collect the UCI dataset's feature values in the same columns as training."""
    # Defaults make the program approachable; user may change each value.
    defaults = {
        "school":"GP", "sex":"F", "age":16, "address":"U", "famsize":"GT3",
        "Pstatus":"T", "Medu":2, "Fedu":2, "Mjob":"other", "Fjob":"other",
        "reason":"course", "guardian":"mother", "traveltime":1, "studytime":2,
        "failures":0, "schoolsup":"no", "famsup":"yes", "paid":"no", "activities":"no",
        "nursery":"yes", "higher":"yes", "internet":"yes", "romantic":"no",
        "famrel":4, "freetime":3, "goout":3, "Dalc":1, "Walc":2, "health":4,
        "absences":2, "G1":10, "G2":11,
    }
    print("\n학생 정보를 입력하세요. Enter를 누르면 기본값을 사용합니다.")
    row = {}
    for key, default in defaults.items():
        value = input(f"{key} [{default}]: ").strip()
        if not value:
            value = default
        if isinstance(default, int):
            try: value = int(value)
            except ValueError: print("숫자가 아니어서 기본값 사용"); value = default
        row[key] = value
    return pd.DataFrame([row])


def predict(model, row):
    return float(model.predict(row)[0])


def show_prediction(model):
    row = get_input()
    score = max(0.0, min(20.0, predict(model, row)))
    print(f"\n예측 최종 성적: {score:.1f} / 20")
    print("※ 실제 성적을 보장하는 결과가 아닌 데이터 기반 추정치입니다.")


def study_scenario(model):
    row = get_input()
    current = predict(model, row)
    print("\n학습 시간(studytime)을 1~4로 바꾸어 예측합니다. (1=낮음, 4=매우 높음)")
    for hours in range(1, 5):
        test = row.copy(); test.loc[0, "studytime"] = hours
        score = max(0.0, min(20.0, predict(model, test)))
        print(f"학습 시간 {hours}: 예상 최종 성적 {score:.1f}/20 (기본 입력 대비 {score-current:+.1f})")
    print("※ 학습시간 외 조건을 고정한 모델상 비교이며 인과효과를 의미하지 않습니다.")


def absence_scenario(model):
    row = get_input()
    current_abs = int(row.loc[0, "absences"])
    base = predict(model, row)
    for absences in [0, current_abs, min(30, current_abs + 5)]:
        test = row.copy(); test.loc[0, "absences"] = absences
        score = max(0.0, min(20.0, predict(model, test)))
        print(f"결석 {absences}회일 때 예상 최종 성적: {score:.1f}/20")
    print("※ 결석과 성적의 관찰된 관계를 보여주는 추정이며, 결석만의 인과효과는 아닙니다.")


def main():
    model = load_model()
    while True:
        print("\n=== 학생 성적 예측 & 학습 분석 ===")
        print("1. 최종 성적 예측\n2. 학습 시간 시나리오 비교\n3. 결석 횟수 시나리오 비교\n0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "1": show_prediction(model)
        elif choice == "2": study_scenario(model)
        elif choice == "3": absence_scenario(model)
        elif choice == "0": print("종료합니다."); break
        else: print("1, 2, 3, 0 중에서 선택하세요.")

if __name__ == "__main__": main()
