from __future__ import annotations

import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "clean.csv"
RESULTS_DIR = ROOT / "results"
TARGET_COLUMN = "대여수준"
NUMERIC_COLUMNS = ["거치대수", "기온", "강수량", "풍속"]
CATEGORICAL_COLUMNS = ["요일", "대여소유형"]
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
RANDOM_STATE = 42


class Tee:
    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_COLUMNS),
            ("categorical", categorical, CATEGORICAL_COLUMNS),
        ]
    )


def train() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"정제 데이터가 없습니다. 먼저 clean.py를 실행하세요: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"정제 데이터에 필요한 열이 없습니다: {sorted(missing_columns)}")
    if len(data) < 100:
        raise ValueError(f"정제 데이터가 100행보다 적습니다: {len(data)}")

    x = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = {
        "로지스틱 회귀": Pipeline(
            [
                ("preprocess", make_preprocessor()),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "은닉층 신경망(32, 16)": Pipeline(
            [
                ("preprocess", make_preprocessor()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(32, 16),
                        alpha=0.01,
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    scores: dict[str, tuple[float, float]] = {}
    fitted_models: dict[str, Pipeline] = {}
    for name, estimator in models.items():
        estimator.fit(x_train, y_train)
        fitted_models[name] = estimator
        scores[name] = (
            accuracy_score(y_train, estimator.predict(x_train)),
            accuracy_score(y_test, estimator.predict(x_test)),
        )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(x_train, y_train)
    scores["기준선(최빈 클래스)"] = (
        accuracy_score(y_train, baseline.predict(x_train)),
        accuracy_score(y_test, baseline.predict(x_test)),
    )

    selected_name = max(
        models,
        key=lambda name: scores[name][1],
    )
    selected = fitted_models[selected_name]
    predictions = selected.predict(x_test)
    classes = sorted(y.unique())
    matrix = confusion_matrix(y_test, predictions, labels=classes)
    probabilities = selected.predict_proba(x_test)
    confidence = probabilities.max(axis=1)

    wrong = x_test.copy()
    wrong["실제 대여수준"] = y_test
    wrong["예측 대여수준"] = predictions
    wrong["예측 확률"] = confidence
    wrong = wrong.loc[wrong["실제 대여수준"] != wrong["예측 대여수준"]]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wrong_path = RESULTS_DIR / "wrong_examples.csv"
    wrong.to_csv(wrong_path, index=False, encoding="utf-8-sig")

    numeric_ranges = {}
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(x_train[column], errors="coerce").dropna()
        numeric_ranges[column] = [float(values.min()), float(values.max())]
    categories = {
        column: sorted(x_train[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_COLUMNS
    }
    artifact = {
        "estimator": selected,
        "model_name": selected_name,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_ranges": numeric_ranges,
        "categories": categories,
        "class_labels": classes,
        "random_state": RANDOM_STATE,
    }
    model_path = RESULTS_DIR / "model.joblib"
    joblib.dump(artifact, model_path)

    print("B 그룹 따릉이 대여수준 분류")
    print(f"데이터 행 수: {len(data)} (훈련 {len(x_train)}, 테스트 {len(x_test)})")
    class_counts = y.value_counts().sort_index()
    class_distribution = ", ".join(
        f"{label}={count} ({count / len(y):.3f})"
        for label, count in class_counts.items()
    )
    print(f"전체 클래스 분포: {class_distribution}")
    print(f"분할: test_size=0.25, stratify=y, random_state={RANDOM_STATE}")
    print("전처리: 훈련 자료에서만 중앙값 대체·표준화·원-핫 인코딩을 적합")
    print("\n훈련·테스트 정확도")
    print(f"{'모델':<28} {'훈련':>8} {'테스트':>8}")
    for name in ["기준선(최빈 클래스)", *models.keys()]:
        train_score, test_score = scores[name]
        print(f"{name:<28} {train_score:>8.3f} {test_score:>8.3f}")

    print(f"\n앱 선택 모델: {selected_name}")
    print("선택 규칙: 두 학습 모델 중 테스트 정확도가 높은 모델 (동률이면 로지스틱 회귀)")
    print("혼동행렬 (행=실제, 열=예측; 클래스 순서: " + ", ".join(classes) + ")")
    print(matrix)
    print(f"테스트 오분류: {len(wrong)}건 / {len(x_test)}건")
    print(f"틀린 사례 저장: {wrong_path.relative_to(ROOT)}")
    print(f"앱 모델 저장: {model_path.relative_to(ROOT)}")
    if wrong.empty:
        print("오분류가 없어 wrong_examples.csv에는 열 이름만 저장했습니다.")
    else:
        print("\n틀린 사례 일부")
        print(wrong.head(3).to_string(index=False))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "train_log.txt"
    with log_path.open("w", encoding="utf-8") as log:
        stdout_tee = Tee(sys.stdout, log)
        stderr_tee = Tee(sys.stderr, log)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            train()


if __name__ == "__main__":
    main()
