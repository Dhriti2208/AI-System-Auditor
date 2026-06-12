import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import shap

# Page config
st.set_page_config(page_title="AI System Auditor", page_icon="🤖", layout="wide")

# Custom CSS
# Custom CSS
st.markdown("""
    <style>
    .stMetric { 
        background-color: #f3e8ff; 
        padding: 15px; 
        border-radius: 10px; 
        border-left: 4px solid #7c3aed;
        color: #1a1a1a;
    }
    .stMetric label { color: #7c3aed !important; font-weight: bold; }
    .stMetric div { color: #1a1a1a !important; }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 style='text-align:center; color:#a855f7;'>🤖 AI System Auditor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Intelligent Framework for Monitoring and Evaluating AI Systems</p>", unsafe_allow_html=True)
st.divider()

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("data/train.csv")
    return df

df = load_data()

# Train model
@st.cache_data
def train_model():
    df = pd.read_csv("data/train.csv").dropna()
    le = LabelEncoder()
    categorical_cols = ['Gender', 'Married', 'Dependents', 'Education',
                       'Self_Employed', 'Property_Area', 'Loan_Status']
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])
    X = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
    y = df['Loan_Status']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test

model, X_test, y_test = train_model()
accuracy = accuracy_score(y_test, model.predict(X_test))

# ── Section 1: Data Overview ──────────────────────────────
st.header("📊 1. Data Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records", df.shape[0])
col2.metric("Total Features", df.shape[1])
col3.metric("Model Accuracy", f"{accuracy:.2%}")
col4.metric("Target Column", "Loan_Status")

st.dataframe(df.head(), use_container_width=True)
st.divider()

# ── Section 2: Data Quality ───────────────────────────────
st.header("⚠️ 2. Data Quality Issues")
missing = df.isnull().sum()
missing = missing[missing > 0].reset_index()
missing.columns = ['Feature', 'Missing Count']

col1, col2 = st.columns(2)
with col1:
    fig_missing = px.bar(missing, x='Feature', y='Missing Count',
                         color='Missing Count', title="Missing Values per Feature",
                         color_continuous_scale='reds')
    st.plotly_chart(fig_missing, use_container_width=True)

with col2:
    fig_pie_missing = px.pie(missing, names='Feature', values='Missing Count',
                              title="Missing Values Distribution",
                              color_discrete_sequence=px.colors.sequential.RdBu)
    st.plotly_chart(fig_pie_missing, use_container_width=True)

st.divider()

# ── Section 3: Bias Detection ─────────────────────────────
st.header("⚖️ 3. Bias Detection")
col1, col2 = st.columns(2)

with col1:
    gender_bias = df.groupby('Gender')['Loan_Status'].value_counts(normalize=True).unstack().reset_index()
    fig_gender = px.bar(gender_bias, x='Gender', y=['N', 'Y'],
                        title="Loan Approval Rate by Gender",
                        barmode='group',
                        color_discrete_map={'Y': '#06b6d4', 'N': '#f97316'})
    st.plotly_chart(fig_gender, use_container_width=True)

with col2:
    loan_counts = df['Loan_Status'].value_counts().reset_index()
    loan_counts.columns = ['Status', 'Count']
    fig_donut = px.pie(loan_counts, names='Status', values='Count',
                       title="Overall Loan Approval Distribution",
                       hole=0.5,
                       color_discrete_map={'Y': '#06b6d4', 'N': '#f97316'})
    st.plotly_chart(fig_donut, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    edu_bias = df.groupby('Education')['Loan_Status'].value_counts(normalize=True).unstack().reset_index()
    fig_edu = px.bar(edu_bias, x='Education', y=['N', 'Y'],
                     title="Loan Approval Rate by Education",
                     barmode='group',
                     color_discrete_map={'Y': '#06b6d4', 'N': '#f97316'})
    st.plotly_chart(fig_edu, use_container_width=True)

with col2:
    property_bias = df.groupby('Property_Area')['Loan_Status'].value_counts().unstack().reset_index()
    fig_property = px.bar(property_bias, x='Property_Area', y=['N', 'Y'],
                          title="Loan Approval by Property Area",
                          barmode='stack',
                          color_discrete_map={'Y': '#06b6d4', 'N': '#f97316'})
    st.plotly_chart(fig_property, use_container_width=True)

st.divider()

# ── Section 4: Model Performance ─────────────────────────
st.header("🤖 4. Model Performance")

col1, col2 = st.columns(2)
with col1:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=accuracy * 100,
        title={'text': "Model Accuracy (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#7c3aed"},
            'steps': [
                {'range': [0, 60], 'color': '#ef4444'},
                {'range': [60, 80], 'color': '#f59e0b'},
                {'range': [80, 100], 'color': '#22c55e'}
            ]
        }
    ))
    st.plotly_chart(fig_gauge, use_container_width=True)

with col2:
    pred_counts = pd.DataFrame({
        'Prediction': ['Correct', 'Incorrect'],
        'Count': [int(accuracy * len(y_test)), int((1-accuracy) * len(y_test))]
    })
    fig_pred = px.pie(pred_counts, names='Prediction', values='Count',
                      title="Correct vs Incorrect Predictions",
                      hole=0.4,
                      color_discrete_map={'Y': '#06b6d4', 'N': '#f97316'})
    st.plotly_chart(fig_pred, use_container_width=True)

st.divider()

# ── Section 5: Explainability ─────────────────────────────
st.header("🔍 5. Model Explainability (SHAP)")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
feature_importance = pd.DataFrame({
    'Feature': X_test.columns,
    'Importance': abs(shap_values[:, :, 1]).mean(axis=0)
}).sort_values('Importance', ascending=False)

col1, col2 = st.columns(2)
with col1:
    fig_shap = px.bar(feature_importance, x='Importance', y='Feature',
                      orientation='h', title="Feature Importance (SHAP)",
                      color='Importance', color_continuous_scale='purples')
    st.plotly_chart(fig_shap, use_container_width=True)

with col2:
    fig_shap_pie = px.pie(feature_importance, names='Feature', values='Importance',
                           title="Feature Importance Distribution",
                           color_discrete_sequence=px.colors.sequential.Purples_r)
    st.plotly_chart(fig_shap_pie, use_container_width=True)

st.divider()

# ── Section 6: Risk Score ─────────────────────────────────
st.header("🚨 6. Overall Risk Score")

risk_score = 0
risk_score += 1 if accuracy >= 0.80 else 2 if accuracy >= 0.70 else 3
total_missing = df.isnull().sum().sum()
risk_score += 1 if total_missing <= 50 else 2 if total_missing <= 100 else 3
gender_approval = df.groupby('Gender')['Loan_Status'].value_counts(normalize=True).unstack()
bias_gap = abs(gender_approval.loc['Male', 'Y'] - gender_approval.loc['Female', 'Y'])
risk_score += 1 if bias_gap <= 0.05 else 2 if bias_gap <= 0.10 else 3

col1, col2 = st.columns(2)
with col1:
    if risk_score <= 4:
        st.success(f"🟢 LOW RISK — Score: {risk_score}/9")
        st.write("This AI model is performing well with minimal issues.")
    elif risk_score <= 6:
        st.warning(f"🟡 MEDIUM RISK — Score: {risk_score}/9")
        st.write("This AI model has some issues that need attention.")
    else:
        st.error(f"🔴 HIGH RISK — Score: {risk_score}/9")
        st.write("This AI model has serious issues and needs immediate review.")

with col2:
    risk_data = pd.DataFrame({
        'Factor': ['Model Accuracy', 'Data Quality', 'Bias'],
        'Risk Points': [
            1 if accuracy >= 0.80 else 2 if accuracy >= 0.70 else 3,
            1 if total_missing <= 50 else 2 if total_missing <= 100 else 3,
            1 if bias_gap <= 0.05 else 2 if bias_gap <= 0.10 else 3
        ]
    })
    fig_risk = px.pie(risk_data, names='Factor', values='Risk Points',
                      title="Risk Distribution by Factor",
                      color_discrete_sequence=['#06b6d4', '#f97316', '#ec4899'])
    st.plotly_chart(fig_risk, use_container_width=True)

st.divider()

# ── Section 7: Suggestions ────────────────────────────────
st.header("💡 7. Recommendations & Solutions")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 📊 Data Quality")
    missing_cols = df.isnull().sum()
    missing_cols = missing_cols[missing_cols > 0].sort_values(ascending=False)
    
    if len(missing_cols) > 0:
        st.error(f"🔴 {len(missing_cols)} columns have missing data!")
        for col_name, count in missing_cols.items():
            pct = (count / len(df)) * 100
            if pct > 20:
                st.markdown(f"**⚠️ {col_name}** — {count} missing ({pct:.1f}%) → CRITICAL: Consider dropping or imputing this column")
            elif pct > 10:
                st.markdown(f"**🟡 {col_name}** — {count} missing ({pct:.1f}%) → Fill with median/mode")
            else:
                st.markdown(f"**🟢 {col_name}** — {count} missing ({pct:.1f}%) → Safe to fill with median/mode")
    else:
        st.success("🟢 No missing values found! Data quality is excellent.")

with col2:
    st.markdown("### ⚖️ Bias & Fairness")
    
    gender_approval = df.groupby('Gender')['Loan_Status'].value_counts(normalize=True).unstack()
    bias_gap = abs(gender_approval.loc['Male', 'Y'] - gender_approval.loc['Female', 'Y'])
    
    edu_approval = df.groupby('Education')['Loan_Status'].value_counts(normalize=True).unstack()
    edu_gap = abs(edu_approval.loc['Graduate', 'Y'] - edu_approval.loc['Not Graduate', 'Y'])

    if bias_gap > 0.10:
        st.error(f"🔴 High gender bias detected!")
        st.markdown(f"**Gap:** Males approved at {gender_approval.loc['Male','Y']:.1%} vs Females at {gender_approval.loc['Female','Y']:.1%} — **{bias_gap:.1%} difference!**")
        st.markdown("→ Apply fairness-aware resampling on gender")
        st.markdown("→ Use bias correction algorithms")
    elif bias_gap > 0.05:
        st.warning(f"🟡 Slight gender bias detected — {bias_gap:.1%} gap")
        st.markdown(f"Males approved at {gender_approval.loc['Male','Y']:.1%} vs Females at {gender_approval.loc['Female','Y']:.1%}")
        st.markdown("→ Monitor this gap regularly")
        st.markdown("→ Consider balanced training data")
    else:
        st.success(f"🟢 Gender bias is minimal — only {bias_gap:.1%} gap")

    st.markdown("---")

    if edu_gap > 0.10:
        st.error(f"🔴 High education bias detected — {edu_gap:.1%} gap!")
        st.markdown(f"Graduates approved at {edu_approval.loc['Graduate','Y']:.1%} vs Non-Graduates at {edu_approval.loc['Not Graduate','Y']:.1%}")
        st.markdown("→ Review if education should be a deciding factor")
    elif edu_gap > 0.05:
        st.warning(f"🟡 Slight education bias — {edu_gap:.1%} gap")
        st.markdown(f"Graduates approved at {edu_approval.loc['Graduate','Y']:.1%} vs Non-Graduates at {edu_approval.loc['Not Graduate','Y']:.1%}")
        st.markdown("→ Monitor education-based decisions")
    else:
        st.success(f"🟢 Education bias is minimal — {edu_gap:.1%} gap")

with col3:
    st.markdown("### 🤖 Model Performance")
    
    top_feature = feature_importance.iloc[0]['Feature']
    top_importance = feature_importance.iloc[0]['Importance']
    
    if accuracy >= 0.85:
        st.success(f"🟢 Excellent accuracy: {accuracy:.2%}")
        st.markdown("→ Model is performing very well")
    elif accuracy >= 0.80:
        st.success(f"🟢 Good accuracy: {accuracy:.2%}")
        st.markdown("→ Model is reliable for production")
    elif accuracy >= 0.70:
        st.warning(f"🟡 Moderate accuracy: {accuracy:.2%}")
        st.markdown("→ Try hyperparameter tuning")
        st.markdown("→ Consider trying XGBoost or LightGBM")
    else:
        st.error(f"🔴 Low accuracy: {accuracy:.2%}")
        st.markdown("→ Model needs significant improvement")
        st.markdown("→ Review training data quality")
        st.markdown("→ Try different algorithms")

    st.markdown("---")
    st.markdown(f"**🔑 Top Decision Factor: {top_feature}**")
    st.markdown(f"This feature has {top_importance:.4f} importance score — it influences model decisions the most.")
    
    if top_feature == 'Credit_History':
        st.info("ℹ️ Credit History dominates decisions — ensure this data is always accurate and complete!")

# General Recommendations - Full width
st.markdown("### 📅 General Recommendations")
rec1, rec2, rec3 = st.columns(3)
with rec1:
    st.info("🔄 Retrain model every 3-6 months to avoid degradation")
with rec2:
    st.info("📉 Monitor for data drift regularly in production")
with rec3:
    st.info("📋 Keep audit logs for compliance and accountability")

st.divider()
st.success("✅ Audit Complete! Your AI System has been fully evaluated.")