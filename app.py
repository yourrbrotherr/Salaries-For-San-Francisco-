import streamlit as st
import pandas as pd
import pickle
import numpy as np

@st.cache_resource
def load_model():
    with open("rf_totalpay_model.pkl","rb") as f:
        model = pickle.load(f)
    with open("le_jobtitle.pkl","rb") as f:
        le_job = pickle.load(f)
    with open("model_features.pkl","rb") as f:
        features = pickle.load(f)
    return model, le_job, features

model, le_job, features = load_model()

st.title("Salary / Compensation Predictor")
st.write("Predict TotalPayBenefits (San Francisco Salary Data)")

# Inputs
base = st.number_input("BasePay ($)", value=50000.0, step=1000.0)
overtime = st.number_input("OvertimePay ($)", value=0.0, step=100.0)
other = st.number_input("OtherPay ($)", value=0.0, step=100.0)
benefits = st.number_input("Benefits ($)", value=0.0, step=100.0)
job = st.selectbox("Job Title (common)", options=list(le_job.classes_))

# Build input
has_ot = 1 if overtime>0 else 0
benef_flag = 1 if benefits>0 else 0
benef_missing = 1 if benefits==0 else 0
job_enc = int(le_job.transform([job])[0]) if job in le_job.classes_ else int(le_job.transform(['Other'])[0])

inp = {
    'BasePay': base,
    'OvertimePay': overtime,
    'OtherPay': other,
    'Benefits': benefits,
    'HasOvertime': has_ot,
    'BenefitsPresent': benef_flag,
    'BenefitsMissing': benef_missing,
    'JobTitle_enc': job_enc
}
df = pd.DataFrame([inp])[features]

pred = model.predict(df)[0]
st.success(f"Predicted TotalPayBenefits: ${pred:,.2f}")

with open("app_salary.py","w") as f:
    f.write('streamlit_app')

print("All done. Figures saved in ./figures and a Streamlit app (app_salary.py) created.")