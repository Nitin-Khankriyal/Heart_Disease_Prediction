import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
with open("style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )


# -----------------------------
# Load Model
# -----------------------------
model_data = joblib.load("heart_disease_model.pkl")

model = model_data["model"]
scaler = model_data["scaler"]
columns = model_data["columns"]

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("❤️ Heart Disease Prediction")

st.sidebar.markdown("---")

st.sidebar.subheader("🤖 Machine Learning Model")
st.sidebar.success("Logistic Regression")

st.sidebar.markdown("---")

st.sidebar.subheader("📊 Model Performance")

# Replace these with your actual values
st.sidebar.metric("Accuracy", "88.04%")
st.sidebar.metric("Precision", "87.03%")
st.sidebar.metric("Recall", "92.15%")
st.sidebar.metric("F1 Score", "89.52%")

st.sidebar.markdown("---")

st.sidebar.subheader("📌 About")

st.sidebar.write("""
This application predicts whether a patient is likely to have heart disease
using a Machine Learning model trained on the Heart Disease Dataset.
""")

st.sidebar.markdown("---")

st.sidebar.info(
    "⚠️ This application is for educational purposes only and should not be used as medical advice."
)

st.sidebar.markdown("---")

st.sidebar.write("👨‍💻 Developed by")
st.sidebar.success("Nitin Khankriyal")

# -----------------------------
# Title
# -----------------------------
st.title("❤️ Heart Disease Prediction System")

st.write(
    "Enter the patient's medical information below and click **Predict Heart Disease**."
)

st.markdown("---")

# -----------------------------
# Input Section
# -----------------------------

col1, col2 = st.columns(2)

# -----------------------------
# Left Column
# -----------------------------

with col1:

    age = st.slider(
        "Age",
        min_value=20,
        max_value=100,
        value=40
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    resting_bp = st.slider(
        "Resting Blood Pressure",
        min_value=80,
        max_value=220,
        value=120
    )

    cholesterol = st.slider(
        "Cholesterol",
        min_value=0,
        max_value=700,
        value=200
    )

    fasting_bs = st.radio(
        "Fasting Blood Sugar",
        ["No", "Yes"]
    )

# -----------------------------
# Right Column
# -----------------------------

with col2:

    max_hr = st.slider(
        "Maximum Heart Rate",
        min_value=60,
        max_value=220,
        value=150
    )

    exercise_angina = st.radio(
        "Exercise Induced Angina",
        ["No", "Yes"]
    )

    oldpeak = st.slider(
        "Oldpeak",
        min_value=0.0,
        max_value=6.5,
        value=1.0,
        step=0.1
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        [
            "ASY",
            "ATA",
            "NAP",
            "TA"
        ]
    )

    resting_ecg = st.selectbox(
        "Resting ECG",
        [
            "Normal",
            "LVH",
            "ST"
        ]
    )

    st_slope = st.selectbox(
        "ST Slope",
        [
            "Up",
            "Flat",
            "Down"
        ]
    )

st.markdown("<br>", unsafe_allow_html=True)

predict = st.button(
    "🔍 Predict Heart Disease",
    use_container_width=True
)
# -----------------------------------
# Prediction
# -----------------------------------

if predict:

    # Store original inputs for display
    sex_input = sex
    fasting_bs_input = fasting_bs
    exercise_angina_input = exercise_angina

    # -------------------------------
    # Convert Binary Features
    # -------------------------------

    sex = 1 if sex == "Male" else 0
    fasting_bs = 1 if fasting_bs == "Yes" else 0
    exercise_angina = 1 if exercise_angina == "Yes" else 0

    # -------------------------------
    # One-Hot Encoding
    # -------------------------------

    chestpain_asy = 0
    chestpain_ata = 0
    chestpain_nap = 0

    if chest_pain == "ASY":
        chestpain_asy = 1
    elif chest_pain == "ATA":
        chestpain_ata = 1
    elif chest_pain == "NAP":
        chestpain_nap = 1
    # TA remains all zeros

    ecg_lvh = 0
    ecg_normal = 0
    ecg_st = 0

    if resting_ecg == "LVH":
        ecg_lvh = 1
    elif resting_ecg == "Normal":
        ecg_normal = 1
    elif resting_ecg == "ST":
        ecg_st = 1

    slope_down = 0
    slope_flat = 0
    slope_up = 0

    if st_slope == "Down":
        slope_down = 1
    elif st_slope == "Flat":
        slope_flat = 1
    elif st_slope == "Up":
        slope_up = 1

    # -------------------------------
    # Create DataFrame
    # -------------------------------

    input_df = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ChestPainType_ASY": chestpain_asy,
        "ChestPainType_ATA": chestpain_ata,
        "ChestPainType_NAP": chestpain_nap,
        "RestingECG_LVH": ecg_lvh,
        "RestingECG_Normal": ecg_normal,
        "RestingECG_ST": ecg_st,
        "ST_Slope_Down": slope_down,
        "ST_Slope_Flat": slope_flat,
        "ST_Slope_Up": slope_up
    }])

    # Arrange columns in training order
    input_df = input_df[columns]

    # Scale only numerical columns
    numerical_cols = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "MaxHR",
    "Oldpeak"
    ]

    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

    # Prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    confidence = max(probability) * 100

    # -----------------------------------
    # Prediction Result
    # -----------------------------------

    st.markdown("---")
    st.subheader("❤️ Prediction Result")

    if prediction == 1:

        st.error("🔴 High Risk of Heart Disease")

        st.write("""
Based on the patient's clinical information, the model predicts a **high likelihood of heart disease**.
""")

    else:

        st.success("🟢 Low Risk of Heart Disease")

        st.write("""
Based on the patient's clinical information, the model predicts a **low likelihood of heart disease**.
""")

    # Confidence

    st.metric(
        "Prediction Confidence",
        f"{confidence:.2f}%"
    )

    st.progress(confidence / 100)

    # Probability

    st.markdown("### 📊 Prediction Probability")

    col3, col4 = st.columns(2)

    with col3:
        st.metric(
            "No Heart Disease",
            f"{probability[0]*100:.2f}%"
        )

    with col4:
        st.metric(
            "Heart Disease",
            f"{probability[1]*100:.2f}%"
        )

    # -----------------------------------
    # Patient Summary
    # -----------------------------------

    with st.expander("📋 View Patient Information"):

        summary = pd.DataFrame({

            "Feature":[
                "Age",
                "Sex",
                "Resting Blood Pressure",
                "Cholesterol",
                "Fasting Blood Sugar",
                "Maximum Heart Rate",
                "Exercise Angina",
                "Oldpeak",
                "Chest Pain Type",
                "Resting ECG",
                "ST Slope"
            ],

            "Value":[
                age,
                sex_input,
                resting_bp,
                cholesterol,
                fasting_bs_input,
                max_hr,
                exercise_angina_input,
                oldpeak,
                chest_pain,
                resting_ecg,
                st_slope
            ]

        })

        st.table(summary)

    # -----------------------------------
    # Disclaimer
    # -----------------------------------

    st.info("""
⚠️ **Disclaimer**

This prediction is generated using a Machine Learning model and is intended **only for educational purposes**.

It should **not** be considered a medical diagnosis.

Please consult a qualified healthcare professional for medical advice.
""")

    st.markdown("---")

    st.markdown(
        """
        <div style='text-align:center;font-size:18px'>
        ❤️ <b>Developed by Nitin Khankriyal</b><br>
        Machine Learning | Data Science | Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )
