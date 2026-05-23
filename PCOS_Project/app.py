import streamlit as st
import pandas as pd
import numpy as np
from src.preprocessing import load_and_preprocess
from src.train_model import train

st.title("PCOS Prediction System")

# Load data and train model
X, y = load_and_preprocess("data/PCOS_data.csv")
model, acc = train(X, y)

st.success(f"Model Accuracy: {acc:.2f}")

st.header("Enter Patient Details")

# -------------------------------
# USER INPUTS (IMPORTANT FEATURES)
# -------------------------------
age = st.number_input("Age (yrs)", 15, 50)
weight = st.number_input("Weight (Kg)", 30.0, 120.0)
height = st.number_input("Height (Cm)", 120.0, 200.0)
bmi = st.number_input("BMI", 10.0, 50.0)

cycle = st.selectbox("Cycle Regular?", [0, 1])  # 0 = No, 1 = Yes
cycle_length = st.number_input("Cycle Length (days)", 1, 60)

weight_gain = st.selectbox("Weight Gain", [0, 1])
hair_growth = st.selectbox("Hair Growth", [0, 1])
skin_darkening = st.selectbox("Skin Darkening", [0, 1])
pimples = st.selectbox("Pimples", [0, 1])

fast_food = st.selectbox("Fast Food Consumption", [0, 1])
exercise = st.selectbox("Regular Exercise", [0, 1])

# Extra features (not in dataset but useful for demo)
stress = st.selectbox("Stress Level", ["Low", "Medium", "High"])
sleep = st.number_input("Sleep Hours", 0, 12)

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("Predict"):

    # Create empty row with correct columns
    sample_df = pd.DataFrame([np.zeros(len(X.columns))], columns=X.columns)

    # Fill known features safely
    if 'Age (yrs)' in sample_df.columns:
        sample_df['Age (yrs)'] = age

    if 'Weight (Kg)' in sample_df.columns:
        sample_df['Weight (Kg)'] = weight

    if 'Height (Cm)' in sample_df.columns:
        sample_df['Height (Cm)'] = height

    if 'BMI' in sample_df.columns:
        sample_df['BMI'] = bmi

    if 'Cycle(R/I)' in sample_df.columns:
        sample_df['Cycle(R/I)'] = cycle

    if 'Cycle length(days)' in sample_df.columns:
        sample_df['Cycle length(days)'] = cycle_length

    if 'Weight gain(Y/N)' in sample_df.columns:
        sample_df['Weight gain(Y/N)'] = weight_gain

    if 'hair growth(Y/N)' in sample_df.columns:
        sample_df['hair growth(Y/N)'] = hair_growth

    if 'Skin darkening (Y/N)' in sample_df.columns:
        sample_df['Skin darkening (Y/N)'] = skin_darkening

    if 'Pimples(Y/N)' in sample_df.columns:
        sample_df['Pimples(Y/N)'] = pimples

    if 'Fast food (Y/N)' in sample_df.columns:
        sample_df['Fast food (Y/N)'] = fast_food

    if 'Reg.Exercise(Y/N)' in sample_df.columns:
        sample_df['Reg.Exercise(Y/N)'] = exercise

    # Prediction
    result = model.predict(sample_df)

    # Output
    if result[0] == 1:
        st.error("⚠️ High Risk of PCOS")
    else:
        st.success("✅ Low Risk of PCOS")

    st.info("Note: This is a predictive model and not a medical diagnosis.")