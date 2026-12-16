from __future__ import annotations

import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "raw" / "따릉이_B.csv"
CLEAN_PATH = ROOT / "data" / "clean.csv"

EXPECTED_COLUMNS = [
    "날짜",
    "요일",
    "대여소번호",
    "대여소유형",
    "거치대수",
    "기온",
    "강수량",
    "풍속",
    "담당자연락처",
    "대여건수",
    "대여수준",
]
FEATURE_COLUMNS = ["요일", "대여소유형", "거치대수", "기온", "강수량", "풍속"]
TARGET_COLUMN = "대여수준"
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]
WEEKDAY_ALIASES = {
    "월": 0, "월요일": 0, "Mon": 0, "Monday": 0,
    "화": 1, "화요일": 1, "Tue": 1, "Tuesday": 1,
    "수": 2, "수요일": 2, "Wed": 2, "Wednesday": 2,
    "목": 3, "목요일": 3, "Thu": 3, "Thursday": 3,
    "금": 4, "금요일": 4, "Fri": 4, "Friday": 4,
    "토": 5, "토요일": 5, "Sat": 5, "Saturday": 5,
    "일": 6, "일요일": 6, "Sun": 6, "Sunday": 6,
}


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


def clean() -> None:
    if not RAW_PATH.is_file():
        raise FileNotFoundError(f"원본 파일이 없습니다: {RAW_PATH}")

    raw = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
    if list(raw.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"예상한 B 그룹 CSV 열과 다릅니다: {list(raw.columns)}")

    input_rows = len(raw)
    exact_duplicates = int(raw.duplicated().sum())
    frame = raw.drop_duplicates().copy()

    dates = pd.to_datetime(frame["날짜"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"날짜를 해석할 수 없는 행이 {int(dates.isna().sum())}개 있습니다.")

    weekday_alias = frame["요일"].astype("string").str.strip().map(WEEKDAY_ALIASES)
    actual_weekday = dates.dt.day_of_week
    weekday_mismatches = int(
        (weekday_alias.notna() & weekday_alias.astype("Int64").ne(actual_weekday)).sum()
    )
    weekday_unrecognized = int(weekday_alias.isna().sum())
    expected_weekday = dates.dt.day_of_week.map(dict(enumerate(WEEKDAYS)))
    weekday_format_changes = int(
        frame["요일"].astype("string").str.strip().ne(expected_weekday).sum()
    )
    frame["요일"] = expected_weekday

    station_day = ["날짜", "대여소번호"]
    conflicting_target = (
        frame.groupby(station_day, dropna=False)["대여수준"]
        .transform("nunique")
        .gt(1)
    )
    conflict_rows = int(conflicting_target.sum())
    frame = frame.loc[~conflicting_target].copy()
    repeated_station_days = int(frame.duplicated(station_day).sum())
    frame = frame.drop_duplicates(subset=station_day, keep="first").copy()

    labels = set(frame[TARGET_COLUMN].dropna().astype(str))
    if labels != {"많음", "적음"}:
        raise ValueError(f"대여수준에 예상하지 못한 값이 있습니다: {sorted(labels)}")

    temperature_suffixes = int(
        frame["기온"].astype("string").str.contains("도", regex=False, na=False).sum()
    )
    invalid_counts: dict[str, int] = {}
    for column in ["거치대수", "기온", "강수량", "풍속"]:
        values = frame[column].astype("string").str.strip()
        if column == "기온":
            values = values.str.replace("도", "", regex=False).str.strip()
        numeric = pd.to_numeric(values, errors="coerce")
        if column == "거치대수":
            invalid = numeric.lt(0)
        elif column == "기온":
            invalid = numeric.lt(-30) | numeric.gt(50)
        elif column == "강수량":
            invalid = numeric.lt(0) | numeric.gt(500)
        else:
            invalid = numeric.lt(0) | numeric.gt(60)
        invalid_count = int(invalid.fillna(False).sum())
        invalid_counts[column] = invalid_count
        numeric = numeric.mask(invalid)
        frame[column] = numeric
        if invalid_count:
            print(f"{column}: 물리 범위 밖 값 {invalid_count}개를 결측 처리")

    missing_rainfall = int(frame["강수량"].isna().sum())
    invalid_racks = invalid_counts["거치대수"]
    invalid_temperatures = int(frame["기온"].isna().sum())

    clean = frame[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")

    print(f"원본 행 수: {input_rows}")
    print(f"완전 중복 제거: {exact_duplicates}행")
    print(f"대여소·날짜가 같은 정답 충돌: {conflict_rows}행 제거")
    print(f"대여소·날짜 중복: {repeated_station_days}행 제거 (동일 정답은 첫 행 유지)")
    print(f"요일 형식 정규화: {weekday_format_changes}행")
    print(f"날짜와 요일 불일치: {weekday_mismatches}행")
    print(f"요일을 해석할 수 없는 행: {weekday_unrecognized}행")
    print(f"기온 '도' 접미사 제거: {temperature_suffixes}행")
    print(f"기온 결측·범위 밖: {invalid_temperatures}행")
    print(f"거치대 수 범위 밖: {invalid_racks}행")
    print(f"강수량 결측: {missing_rainfall}행")
    print(f"모델 입력에 불필요한 날짜·대여소번호·연락처·대여건수 열 제외")
    print(f"정제 데이터: {CLEAN_PATH.relative_to(ROOT)} ({len(clean)}행)")
    print("남은 결측값은 train.py의 훈련 데이터 전용 파이프라인에서 대체합니다.")


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "clean_log.txt"
    with log_path.open("w", encoding="utf-8") as log:
        stdout_tee = Tee(sys.stdout, log)
        stderr_tee = Tee(sys.stderr, log)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            clean()


if __name__ == "__main__":
    main()
