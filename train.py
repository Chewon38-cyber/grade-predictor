"""Train a student final-grade regression model using UCI Student Performance data."""
from pathlib import Path
import zipfile, urllib.request
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_DIR = ROOT / "models"
ZIP_PATH = DATA / "student.zip"
URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"


def obtain_data():
    DATA.mkdir(exist_ok=True)
    csv_path = DATA / "student-mat.csv"
    if csv_path.exists():
        return csv_path
    print("UCI 데이터셋 다운로드 중...")
    try:
        urllib.request.urlretrieve(URL, ZIP_PATH)
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(DATA)
    except Exception as e:
        raise RuntimeError("데이터 자동 다운로드 실패. README의 수동 다운로드 안내를 확인하세요.") from e
    if not csv_path.exists():
        raise FileNotFoundError("압축파일에서 student-mat.csv를 찾지 못했습니다.")
    return csv_path


def main():
    csv_path = obtain_data()
    df = pd.read_csv(csv_path, sep=";")
    # G1, G2 are earlier period grades; G3 is final grade (0-20).
    y = df["G3"]
    X = df.drop(columns=["G3"])
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = X.select_dtypes(exclude="object").columns.tolist()
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("numeric", "passthrough", numeric),
    ])
    candidates = {
        "RandomForest": RandomForestRegressor(n_estimators=350, min_samples_leaf=1, random_state=42),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=350, min_samples_leaf=1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=42),
    }
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    results = []
    best = None
    best_r2 = float("-inf")
    for name, reg in candidates.items():
        pipe = Pipeline([("preprocess", prep), ("model", reg)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        rmse = mean_squared_error(y_test, pred) ** 0.5
        results.append((name, r2, mae, rmse))
        if r2 > best_r2:
            best, best_r2 = pipe, r2
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_DIR / "grade_model.joblib")
    with open(MODEL_DIR / "metrics.txt", "w", encoding="utf-8") as f:
        f.write("Model evaluation (fixed 80/20 test split, random_state=42)\n")
        for name, r2, mae, rmse in results:
            f.write(f"{name}: R2={r2:.4f}, MAE={mae:.4f}, RMSE={rmse:.4f}\n")
        f.write(f"Selected model: {max(results, key=lambda x: x[1])[0]}\n")
    print("\n모델 비교 결과 (R²가 높을수록 설명력이 좋음)")
    for name, r2, mae, rmse in results:
        print(f"{name:22s} R²={r2:.3f} | MAE={mae:.2f} | RMSE={rmse:.2f}")
    print("\n최고 R² 모델을 models/grade_model.joblib 에 저장했습니다.")
    print("결과는 models/metrics.txt 에 기록했습니다.")

if __name__ == "__main__":
    main()
