"""
Employee Performance Prediction — Streamlit Web Application
Author: Deepali
Run: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(page_title="Employee Performance Predictor", layout="wide")

@st.cache_resource
def load_artifacts():
    with open('models.pkl', 'rb') as f:
        data = pickle.load(f)
    with open('metrics.json') as f:
        metrics = json.load(f)
    df = pd.read_csv('employee_data.csv')
    return data, metrics, df

data, metrics, df = load_artifacts()
models, scaler, le_dept, le_edu, features = (
    data['models'], data['scaler'], data['le_dept'], data['le_edu'], data['features']
)

st.title("Employee Performance Prediction")
st.markdown("Predict employee productivity scores using Machine Learning · Linear Regression · KNN · SVR")

tab1, tab2, tab3 = st.tabs(["📊 EDA", "🤖 Model Metrics", "🎯 Predict"])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Size", f"{len(df):,}")
    col2.metric("Features", "11")
    col3.metric("Avg Productivity", f"{df['Productivity_Score'].mean():.1f}")
    col4.metric("Best R²", "0.909")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Productivity Distribution")
        fig, ax = plt.subplots()
        ax.hist(df['Productivity_Score'], bins=30, color='#533AB7', edgecolor='white', alpha=0.85)
        ax.set_xlabel("Productivity Score"); ax.set_ylabel("Count")
        st.pyplot(fig); plt.close()

    with col2:
        st.subheader("Avg Score by Department")
        dept_avg = df.groupby('Department')['Productivity_Score'].mean().sort_values()
        fig, ax = plt.subplots()
        dept_avg.plot(kind='barh', ax=ax, color='#1D9E75')
        ax.set_xlabel("Avg Productivity Score")
        st.pyplot(fig); plt.close()

    st.subheader("Feature Correlations")
    le_d = le_dept; le_e = le_edu
    dfc = df.copy()
    dfc['Dept_Enc'] = le_d.transform(dfc['Department'])
    dfc['Edu_Enc']  = le_e.transform(dfc['Education_Level'])
    corr = dfc[features + ['Productivity_Score']].corr()['Productivity_Score'].drop('Productivity_Score').sort_values()
    fig, ax = plt.subplots(figsize=(8,4))
    colors = ['#D85A30' if v < 0 else '#533AB7' for v in corr]
    corr.plot(kind='barh', ax=ax, color=colors)
    ax.axvline(0, color='gray', lw=0.5)
    ax.set_xlabel("Pearson Correlation")
    st.pyplot(fig); plt.close()

with tab2:
    st.subheader("Model Performance Comparison")
    mdf = pd.DataFrame(metrics).T
    st.dataframe(mdf.style.highlight_max(axis=0, subset=['R2'], color='#EEEDFE')
                           .highlight_min(axis=0, subset=['RMSE','MAE'], color='#E1F5EE'), use_container_width=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, metric_name in enumerate(['R2', 'RMSE', 'MAE']):
        vals = [metrics[m][metric_name] for m in metrics]
        bars = axes[i].bar(list(metrics.keys()), vals, color=['#533AB7','#1D9E75','#D85A30'])
        axes[i].set_title(metric_name); axes[i].set_xticklabels(list(metrics.keys()), rotation=15, ha='right', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

with tab3:
    st.subheader("Predict Employee Productivity")
    model_choice = st.selectbox("Select Model", list(models.keys()))

    col1, col2, col3 = st.columns(3)
    with col1:
        age       = st.slider("Age", 22, 58, 32)
        exp       = st.slider("Experience (years)", 0, 35, 8)
        train_h   = st.slider("Training hours", 0, 100, 40)
        sat       = st.slider("Job satisfaction (1–10)", 1.0, 10.0, 7.5, 0.1)
    with col2:
        proj      = st.slider("Projects completed", 1, 20, 10)
        ot        = st.selectbox("Overtime", [0, 1], format_func=lambda x: "Yes" if x else "No")
        sal_band  = st.slider("Salary band (1–5)", 1, 5, 3)
        team_size = st.slider("Team size", 3, 20, 8)
    with col3:
        absent    = st.slider("Absent days", 0, 30, 5)
        dept      = st.selectbox("Department", ['Engineering','Finance','HR','Marketing','Operations','Sales'])
        edu       = st.selectbox("Education", ['Bachelor','Diploma','Master','PhD'])

    if st.button("Predict", type="primary"):
        dept_enc = int(le_dept.transform([dept])[0])
        edu_enc  = int(le_edu.transform([edu])[0])
        X = np.array([[age, exp, train_h, sat, proj, ot, sal_band, team_size, absent, dept_enc, edu_enc]])
        X_scaled = scaler.transform(X)
        pred = float(models[model_choice].predict(X_scaled)[0])
        pred = round(pred, 2)
        st.success(f"**Predicted Productivity Score: {pred} / 100**")
        label = "Below average" if pred < 40 else "Average" if pred < 60 else "Above average" if pred < 75 else "High performer"
        st.info(f"Classification: {label}")
        st.progress(int(min(pred, 100)))
