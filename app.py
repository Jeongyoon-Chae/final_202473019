from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "model.joblib"
APP_TITLE = "따릉이 대여수준 예측"
APP_LIMITS = [
    "서울시 실제 대여 기록이 아니라, 수업용으로 만든 가상 데이터로 학습했다.",
    "요일·대여소 유형·거치대 수·날씨만 사용한다. 행사·공휴일·실시간 대여량은 반영하지 않는다.",
    "테스트 정확도는 미래 대여를 보장하지 않는다. 학습 범위를 벗어난 입력에는 경고가 표시된다.",
]
PHYSICAL_LIMITS = {
    "거치대수": (1.0, 100.0),
    "기온": (-30.0, 50.0),
    "강수량": (0.0, 500.0),
    "풍속": (0.0, 60.0),
}


@st.cache_resource
def load_artifact() -> dict:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("results/model.joblib이 없습니다. 먼저 clean.py와 train.py를 실행하세요.")
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title=APP_TITLE, page_icon="🚲")
st.title(APP_TITLE)
st.write("하루 조건을 입력하면 대여수준을 분류합니다. 이 결과는 실제 수요나 대여 가능 여부를 보장하지 않습니다.")

artifact = load_artifact()
numeric_ranges = artifact["numeric_ranges"]
categories = artifact["categories"]

with st.form("prediction"):
    weekday = st.selectbox("요일", categories["요일"])
    station_type = st.selectbox("대여소 유형", categories["대여소유형"])
    col1, col2 = st.columns(2)
    with col1:
        racks = st.number_input("거치대 수", min_value=1, max_value=100, value=20, step=1)
        temperature = st.number_input(
            "기온 (°C)", min_value=-30.0, max_value=50.0, value=15.0, step=0.5
        )
    with col2:
        rainfall = st.number_input(
            "강수량 (mm)", min_value=0.0, max_value=500.0, value=0.0, step=0.5
        )
        wind = st.number_input(
            "풍속 (m/s)", min_value=0.0, max_value=60.0, value=2.0, step=0.5
        )
    submitted = st.form_submit_button("예측하기")

if submitted:
    inputs = {
        "요일": weekday,
        "대여소유형": station_type,
        "거치대수": float(racks),
        "기온": float(temperature),
        "강수량": float(rainfall),
        "풍속": float(wind),
    }
    invalid = [
        f"{name}은(는) {lower:g}~{upper:g} 범위로 입력하세요."
        for name, (lower, upper) in PHYSICAL_LIMITS.items()
        if not lower <= inputs[name] <= upper
    ]
    if invalid:
        for message in invalid:
            st.error(message)
        st.stop()

    out_of_range = []
    for name, (lower, upper) in numeric_ranges.items():
        if not lower <= inputs[name] <= upper:
            out_of_range.append(f"{name} 학습 범위: {lower:g}~{upper:g}")
    if weekday not in categories["요일"] or station_type not in categories["대여소유형"]:
        out_of_range.append("학습에 없던 범주")

    if out_of_range:
        st.warning("학습 데이터 범위를 벗어난 입력입니다. 예측을 신뢰하기 어렵습니다: " + ", ".join(out_of_range))

    row = pd.DataFrame([inputs], columns=artifact["feature_columns"])
    estimator = artifact["estimator"]
    prediction = estimator.predict(row)[0]
    probabilities = estimator.predict_proba(row)[0]
    class_index = list(estimator.classes_).index(prediction)
    st.subheader(f"예측 결과: {prediction}")
    st.metric("예측 클래스 점수", f"{probabilities[class_index]:.1%}")
    st.caption("점수는 모델의 출력이며, 실제 대여가 맞을 확률로 보정되었다는 뜻은 아닙니다.")
    st.dataframe(pd.DataFrame([inputs]), hide_index=True, use_container_width=True)

with st.expander("모델의 한계"):
    for limit in APP_LIMITS:
        st.write(f"- {limit}")
