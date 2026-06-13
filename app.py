import sys
print(sys.executable)

import pickle
import streamlit as st
from streamlit_option_menu import option_menu
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_model(filename):
    path = os.path.join(BASE_DIR, filename)
    with open(path, "rb") as f:
        return pickle.load(f)

# Load models
diabetes_model = load_model("trained_model.sav")
diabetes_scaler = load_model("scaler.sav")
heart_model = load_model("heart_model.sav")
parkinson_model = load_model("parkinsons_model.sav")

# Sidebar
with st.sidebar:
    selected = option_menu(
        "Multiple Disease Prediction System",
        ["Diabetes Prediction", "Heart Disease Prediction", "Parkinson Disease Prediction"],
        icons=["activity", "heart", "person"],
        default_index=0
    )

# Diabetes
if selected == "Diabetes Prediction":
    st.title("Diabetes Prediction using ML")

    Pregnancies = st.text_input("Number of Pregnancies")
    Glucose = st.text_input("Glucose Level")
    BloodPressure = st.text_input("Blood Pressure value")
    SkinThickness = st.text_input("Skin Thickness value")
    Insulin = st.text_input("Insulin Level")
    BMI = st.text_input("BMI value")
    DiabetesPedigreeFunction = st.text_input("Diabetes Pedigree Function value")
    Age = st.text_input("Age")

    if st.button("Diabetes Test Result"):
        input_data = [[float(Pregnancies or 0), float(Glucose or 0),
                       float(BloodPressure or 0), float(SkinThickness or 0),
                       float(Insulin or 0), float(BMI or 0),
                       float(DiabetesPedigreeFunction or 0), float(Age or 0)]]

        input_data = diabetes_scaler.transform(input_data)
        prediction = diabetes_model.predict(input_data)

        st.success("Diabetic" if prediction[0] == 1 else "Not Diabetic")

# Heart
if selected == "Heart Disease Prediction":
    st.title("Heart Disease Prediction using ML")

    age = st.text_input("Age")
    sex = st.text_input("Sex")
    cp = st.text_input("Chest Pain type")
    trestbps = st.text_input("Resting Blood Pressure")
    chol = st.text_input("Serum Cholesterol")
    fbs = st.text_input("Fasting Blood Sugar")
    restecg = st.text_input("Rest ECG")
    thalach = st.text_input("Max Heart Rate")
    exang = st.text_input("Exercise angina")
    oldpeak = st.text_input("ST depression")
    slope = st.text_input("Slope")
    ca = st.text_input("Major vessels")
    thal = st.text_input("Thal")

    if st.button("Heart Test Result"):
        input_data = [[float(age or 0), float(sex or 0), float(cp or 0),
                       float(trestbps or 0), float(chol or 0),
                       float(fbs or 0), float(restecg or 0),
                       float(thalach or 0), float(exang or 0),
                       float(oldpeak or 0), float(slope or 0),
                       float(ca or 0), float(thal or 0)]]

        prediction = heart_model.predict(input_data)
        st.success("Heart Disease" if prediction[0] == 1 else "No Heart Disease")

# Parkinson
if selected == "Parkinson Disease Prediction":
    st.title("Parkinson Disease Prediction using ML")

    fo = st.text_input("Fo")
    fhi = st.text_input("Fhi")
    flo = st.text_input("Flo")
    jitter = st.text_input("Jitter")
    shimmer = st.text_input("Shimmer")
    nhr = st.text_input("NHR")
    hnr = st.text_input("HNR")
    rpde = st.text_input("RPDE")
    dfa = st.text_input("DFA")
    spread1 = st.text_input("spread1")
    spread2 = st.text_input("spread2")
    d2 = st.text_input("D2")

    if st.button("Parkinson Test Result"):
        input_data = [[float(fo or 0), float(fhi or 0), float(flo or 0),
                       float(jitter or 0), float(shimmer or 0),
                       float(nhr or 0), float(hnr or 0),
                       float(rpde or 0), float(dfa or 0),
                       float(spread1 or 0), float(spread2 or 0),
                       float(d2 or 0)]]

        prediction = parkinson_model.predict(input_data)
        st.success("Parkinson's Detected" if prediction[0] == 1 else "No Parkinson's")