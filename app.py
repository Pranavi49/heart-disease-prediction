import streamlit as st
import numpy as np
import pickle

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# Load scaler
scaler = pickle.load(open("scaler.pkl", "rb"))

# Title
st.title("Heart Disease Prediction System")

st.write("Enter patient details below:")

# User Inputs
age = st.number_input("Age", min_value=1, max_value=100)

sex = st.selectbox("Sex", [0, 1])

cp = st.number_input(
    "Chest Pain Type (0-3)",
    min_value=0,
    max_value=3
)

trestbps = st.number_input("Resting Blood Pressure")

chol = st.number_input("Cholesterol Level")

fbs = st.selectbox(
    "Fasting Blood Sugar > 120",
    [0, 1]
)

restecg = st.number_input(
    "Rest ECG (0-2)",
    min_value=0,
    max_value=2
)

thalach = st.number_input("Maximum Heart Rate")

exang = st.selectbox(
    "Exercise Induced Angina",
    [0, 1]
)

oldpeak = st.number_input(
    "Oldpeak",
    format="%.2f"
)

slope = st.number_input(
    "Slope (0-2)",
    min_value=0,
    max_value=2
)

ca = st.number_input(
    "Number of Major Vessels",
    min_value=0,
    max_value=4
)

thal = st.number_input(
    "Thal (0-3)",
    min_value=0,
    max_value=3
)

# Prediction Button
if st.button("Predict"):

    input_data = np.array([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]])

    # Scale input data
    input_data_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_data_scaled)

    # Output
    if prediction[0] == 1:
        st.error("High Risk of Heart Disease")
    else:
        st.success("Low Risk of Heart Disease")