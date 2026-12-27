"""Streamlit UI: an HTTP client for the FastAPI prediction service."""

import json
import os
import urllib.error
import urllib.request

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 5

# Feature name -> sample value (first row of the dataset).
SAMPLE = {
    "mean radius": 17.99,
    "mean texture": 10.38,
    "mean area": 1001.0,
    "mean concave points": 0.1471,
    "radius error": 1.095,
    "area error": 153.4,
    "compactness error": 0.04904,
    "worst radius": 25.38,
    "worst texture": 17.33,
    "worst perimeter": 184.6,
    "worst area": 2019.0,
    "worst smoothness": 0.1622,
    "worst concavity": 0.7119,
    "worst concave points": 0.2654,
    "worst symmetry": 0.4601,
}


def request_prediction(values: dict[str, float]) -> dict:
    """POST the values to /predict and return the decoded JSON."""
    request = urllib.request.Request(
        f"{API_URL}/predict",
        data=json.dumps(values).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)


def load_sample() -> None:
    st.session_state.update(SAMPLE)


st.title("Breast Cancer Classifier")
st.write("Enter the 15 measurements, then press Predict.")
st.caption("Educational project only, not medical advice.")
st.button("Use sample values", on_click=load_sample)

with st.form("inputs"):
    columns = st.columns(3)
    values = {
        name: columns[index % 3].number_input(
            name, min_value=0.0, step=0.001, format="%.5f", key=name
        )
        for index, name in enumerate(SAMPLE)
    }
    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        result = request_prediction(values)
        st.success(f"Class {result['predicted_class']}: {result['class_label']}")
    except urllib.error.HTTPError as error:
        if error.code == 422:
            fields = ", ".join(
                str(item["loc"][-1]) for item in json.load(error)["detail"]
            )
            st.error(f"Invalid values, please check: {fields}")
        elif error.code == 503:
            st.error("The model is not available. Train it and restart the API.")
        else:
            st.error(f"The API returned an error ({error.code}).")
    except TimeoutError:
        st.error("The API took too long to respond. Try again.")
    except urllib.error.URLError:
        st.error(f"Cannot connect to the API at {API_URL}. Is it running?")
