import joblib
import pandas as pd
import streamlit as st

model = joblib.load("attrition_model.pkl")
columns = joblib.load("model_columns.pkl")
encoders = joblib.load("model_encoders.pkl")
defaults = joblib.load("model_defaults.pkl")

st.title("توقع ترك الموظف للعمل")

values = {}
left, right = st.columns(2)
for i, col in enumerate(columns):
    box = left if i % 2 == 0 else right
    if col in encoders:
        choice = box.selectbox(col, encoders[col].classes_)
        values[col] = encoders[col].transform([choice])[0]
    else:
        values[col] = box.number_input(col, min_value=0, value=int(defaults[col]))

if st.button("توقع"):
    proba = model.predict_proba(pd.DataFrame([values])[columns])[0, 1]
    if proba >= 0.3:
        st.error(f"معرض يمشي، درجة الخطر {proba:.0%}")
    else:
        st.success(f"غالبا هيكمل، درجة الخطر {proba:.0%}")
