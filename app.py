import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import shap
import pickle
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from datetime import datetime

# ── Page Config ───────────────────────────────────────────
st.set_page_config(page_title="AI System Auditor", page_icon="🤖", layout="wide")

st.markdown("""
    <style>
    .stMetric { 
        background-color: #f3e8ff; 
        padding: 15px; 
        border-radius: 10px; 
        border-left: 4px solid #7c3aed;
    }
    .stMetric label { color: #7c3aed !important; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center; color:#a855f7;'>🤖 AI System Auditor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Upload your dataset and model — get a full AI audit instantly</p>", unsafe_allow_html=True)
st.divider()

# ── Helper: encode dataframe ──────────────────────────────
def encode_df(df, drop_cols=[]):
    df_clean = df.copy()
    if drop_cols:
        df_clean = df_clean.drop(drop_cols, axis=1, errors='ignore')
    df_clean = df_clean.dropna()
    for col in df_clean.columns:
        df_clean[col] = pd.Categorical(df_clean[col]).codes
    return df_clean

# ── Helper: load model ────────────────────────────────────
def load_model(model_file):
    filename = model_file.name
    bytes_data = model_file.read()
    if filename.endswith('.pkl'):
        return pickle.loads(bytes_data)
    elif filename.endswith('.h5'):
        with open("temp_model.h5", "wb") as f:
            f.write(bytes_data)
        from tensorflow.keras.models import load_model as keras_load
        return keras_load("temp_model.h5")
    elif filename.endswith('.pt'):
        import torch
        return torch.load(io.BytesIO(bytes_data))
    else:
        return None

# ── Helper: generate PDF ──────────────────────────────────
def generate_pdf(accuracy, missing_cols, bias_results, top_feature, risk_score):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    c.setFont("Helvetica-Bold", 22)
    c.drawString(50, height - 50, "AI System Audit Report")
    c.setFont("Helvetica", 11)
    c.drawString(50, height - 75, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, height - 115, "Overall Risk Score")
    c.setFont("Helvetica", 11)
    c.drawString(50, height - 135, f"Score: {risk_score}/6 — {'LOW RISK' if risk_score <= 3 else 'MEDIUM RISK' if risk_score <= 5 else 'HIGH RISK'}")

    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, height - 175, "Model Performance")
    c.setFont("Helvetica", 11)
    if accuracy is not None:
        c.drawString(50, height - 195, f"Accuracy: {accuracy:.2%}")
    else:
        c.drawString(50, height - 195, "Model not evaluated.")

    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, height - 235, "Data Quality Issues")
    c.setFont("Helvetica", 11)
    y = height - 255
    if missing_cols:
        for col_name, count in missing_cols.items():
            c.drawString(50, y, f"  • {col_name}: {count} missing values")
            y -= 18
    else:
        c.drawString(50, y, "  No missing values found.")
        y -= 18

    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, y - 10, "Bias Detection")
    c.setFont("Helvetica", 11)
    y = y - 30
    if bias_results:
        for item in bias_results:
            c.drawString(50, y, f"  • {item}")
            y -= 18
    else:
        c.drawString(50, y, "  No bias columns selected.")
        y -= 18

    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, y - 10, "Top Decision Factor")
    c.setFont("Helvetica", 11)
    y = y - 30
    if top_feature:
        c.drawString(50, y, f"  {top_feature} is the most influential feature.")
    else:
        c.drawString(50, y, "  Explainability not available.")

    c.save()
    buffer.seek(0)
    return buffer

# ── STEP 1: Upload Data ───────────────────────────────────
st.header("📁 Step 1: Upload Your Dataset")

col1, col2 = st.columns(2)
with col1:
    train_file = st.file_uploader("Upload Training CSV", type=['csv'])
with col2:
    test_file = st.file_uploader("Upload Test CSV (optional)", type=['csv'])

df_train = None
df_test = None

if train_file:
    df_train = pd.read_csv(train_file)
    st.success(f"✅ Training data loaded — {df_train.shape[0]} rows, {df_train.shape[1]} columns")

if test_file:
    df_test = pd.read_csv(test_file)
    st.success(f"✅ Test data loaded — {df_test.shape[0]} rows, {df_test.shape[1]} columns")

if df_train is not None:
    st.divider()

    # ── STEP 2: Configure ─────────────────────────────────
    st.header("⚙️ Step 2: Configure Audit")

    col1, col2 = st.columns(2)
    with col1:
        target_col = st.selectbox("Select Target Column", df_train.columns)
        sensitive_cols = st.multiselect(
            "Select Columns to Check for Bias",
            [c for c in df_train.columns if c != target_col]
        )

    with col2:
        st.markdown("#### 🤖 Upload Your Trained Model (optional)")
        model_file = st.file_uploader("Upload model (.pkl, .h5, .pt)",
                                       type=['pkl', 'h5', 'pt'])
        if model_file is None:
            st.info("ℹ️ No model uploaded. Please upload a model to evaluate.")

    run_audit = st.button("🚀 Run Full Audit", type="primary")

    if run_audit:
        st.divider()
        accuracy = None
        model = None
        feature_importance = None
        top_feature = None
        bias_results = []

        # ── Section 1: Data Overview ──────────────────────
        st.header("📊 1. Data Overview")
        df = df_train.copy()
        c1, c2, c3 = st.columns(3)
        c1.metric("Training Records", df.shape[0])
        c2.metric("Total Features", df.shape[1])
        c3.metric("Target Column", target_col)
        if df_test is not None:
            st.metric("Test Records", df_test.shape[0])
        st.dataframe(df.head(), use_container_width=True)
        st.divider()

        # ── Section 2: Data Quality ───────────────────────
        st.header("⚠️ 2. Data Quality Issues")
        missing = df.isnull().sum()
        missing = missing[missing > 0].reset_index()
        missing.columns = ['Feature', 'Missing Count']

        if len(missing) > 0:
            col1, col2 = st.columns(2)
            with col1:
                fig_missing = px.bar(missing, x='Feature', y='Missing Count',
                                    color='Missing Count',
                                    title="Missing Values per Feature",
                                    color_continuous_scale='reds')
                st.plotly_chart(fig_missing, use_container_width=True)
            with col2:
                fig_pie = px.pie(missing, names='Feature', values='Missing Count',
                                title="Missing Values Distribution",
                                color_discrete_sequence=px.colors.qualitative.Set3)
                st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.success("✅ No missing values found!")
        st.divider()

        # ── Section 3: Bias Detection ─────────────────────
        st.header("⚖️ 3. Bias Detection")
        UNIQUE_COLORS = px.colors.qualitative.Alphabet

        if sensitive_cols:
            for sens_col in sensitive_cols:
                try:
                    unique_vals = df[sens_col].nunique()
                    colors = UNIQUE_COLORS[:unique_vals]
                    bias_data = df.groupby(sens_col)[target_col].value_counts(normalize=True).unstack().reset_index()
                    target_vals = [c for c in bias_data.columns if c != sens_col]
                    fig_bias = px.bar(bias_data, x=sens_col, y=target_vals,
                                     title=f"Distribution by {sens_col}",
                                     barmode='group',
                                     color_discrete_sequence=colors)
                    st.plotly_chart(fig_bias, use_container_width=True)

                    vals = df.groupby(sens_col)[target_col].value_counts(normalize=True).unstack()
                    max_vals = vals.max(axis=1)
                    gap = max_vals.max() - max_vals.min()
                    if gap > 0.10:
                        bias_results.append(f"{sens_col}: HIGH bias — {gap:.1%} gap")
                    elif gap > 0.05:
                        bias_results.append(f"{sens_col}: Slight bias — {gap:.1%} gap")
                    else:
                        bias_results.append(f"{sens_col}: Minimal bias — {gap:.1%} gap")
                except Exception as e:
                    st.warning(f"Could not compute bias for {sens_col}: {e}")
        else:
            st.info("ℹ️ No sensitive columns selected for bias check.")
        st.divider()

        # ── Section 4: Model ──────────────────────────────
        st.header("🤖 4. Model Performance")

        try:
            df_encoded = encode_df(df)
            id_cols = [c for c in df_encoded.columns if 'id' in c.lower()]
            X = df_encoded.drop([target_col] + id_cols, axis=1, errors='ignore')
            y = df_encoded[target_col]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42)
        except Exception as e:
            st.error(f"Data encoding failed: {e}")
            X_test = None
            y_test = None

        if model_file is not None and X_test is not None:
            with st.spinner("Loading your model..."):
                try:
                    model = load_model(model_file)
                    if hasattr(model, 'feature_names_in_'):
                        model_features = list(model.feature_names_in_)
                        for col in model_features:
                            if col not in X_test.columns:
                                X_test[col] = 0
                        X_test = X_test[model_features]
                        y_test = y_test.iloc[:len(X_test)]
                    y_pred = model.predict(X_test)
                    accuracy = accuracy_score(y_test, y_pred)
                    st.success(f"✅ Model loaded! Accuracy: {accuracy:.2%}")
                except Exception as e:
                    st.error(f"Failed to load model: {e}")
        elif X_test is None:
            st.error("❌ Data processing failed. Check your dataset.")
        else:
            st.info("ℹ️ No model uploaded.")

        # ── Section 5: Explainability ─────────────────────
        st.header("🔍 5. Model Explainability (SHAP)")
        if model is not None:
            with st.spinner("Computing SHAP values..."):
                try:
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_test)

                    if isinstance(shap_values, list):
                        importance_vals = np.mean(
                            [abs(sv).mean(axis=0) for sv in shap_values], axis=0)
                    elif len(shap_values.shape) == 3:
                        importance_vals = abs(shap_values).mean(axis=(0, 2))
                    else:
                        importance_vals = abs(shap_values).mean(axis=0)

                    feature_importance = pd.DataFrame({
                        'Feature': X_test.columns,
                        'Importance': importance_vals
                    }).sort_values('Importance', ascending=False)

                    top_feature = feature_importance.iloc[0]['Feature']

                    col1, col2 = st.columns(2)
                    with col1:
                        fig_shap = px.bar(feature_importance,
                                         x='Importance', y='Feature',
                                         orientation='h',
                                         title="Feature Importance (SHAP)",
                                         color='Importance',
                                         color_continuous_scale='purples')
                        st.plotly_chart(fig_shap, use_container_width=True)
                    with col2:
                        fig_shap_pie = px.pie(feature_importance,
                                             names='Feature', values='Importance',
                                             title="Feature Importance Distribution",
                                             color_discrete_sequence=px.colors.qualitative.Alphabet)
                        st.plotly_chart(fig_shap_pie, use_container_width=True)
                except Exception as e:
                    st.warning(f"SHAP not available for this model type: {e}")
        else:
            st.info("ℹ️ No model available for explainability.")
        st.divider()

        # ── Section 6: Risk Score ─────────────────────────
        st.header("🚨 6. Overall Risk Score")
        risk_score = 0
        total_missing = df.isnull().sum().sum()

        if accuracy is not None and accuracy > 0:
            risk_score += 1 if accuracy >= 0.80 else 2 if accuracy >= 0.70 else 3
        else:
            risk_score += 2
        risk_score += 1 if total_missing <= 50 else 2 if total_missing <= 100 else 3

        col1, col2 = st.columns(2)
        with col1:
            if risk_score <= 3:
                st.success(f"🟢 LOW RISK — Score: {risk_score}/6")
                st.write("This AI model is performing well!")
            elif risk_score <= 5:
                st.warning(f"🟡 MEDIUM RISK — Score: {risk_score}/6")
                st.write("Some issues need attention.")
            else:
                st.error(f"🔴 HIGH RISK — Score: {risk_score}/6")
                st.write("Serious issues detected!")
        with col2:
            risk_data = pd.DataFrame({
                'Factor': ['Model Accuracy', 'Data Quality'],
                'Risk Points': [
                    (1 if accuracy >= 0.80 else 2 if accuracy >= 0.70 else 3)
                    if accuracy is not None and accuracy > 0 else 2,
                    1 if total_missing <= 50 else 2 if total_missing <= 100 else 3
                ]
            })
            fig_risk = px.pie(risk_data, names='Factor', values='Risk Points',
                             title="Risk Distribution",
                             color_discrete_sequence=['#06b6d4', '#f97316'])
            st.plotly_chart(fig_risk, use_container_width=True)
        st.divider()

        # ── Section 7: Recommendations ───────────────────
        st.header("💡 7. Recommendations & Solutions")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### 📊 Data Quality")
            missing_cols_series = df.isnull().sum()
            missing_cols_series = missing_cols_series[
                missing_cols_series > 0].sort_values(ascending=False)
            if len(missing_cols_series) > 0:
                st.error(f"🔴 {len(missing_cols_series)} columns have missing data!")
                for col_name, count in missing_cols_series.items():
                    pct = (count / len(df)) * 100
                    if pct > 20:
                        st.markdown(f"**⚠️ {col_name}** — {count} missing ({pct:.1f}%) → CRITICAL!")
                    elif pct > 10:
                        st.markdown(f"**🟡 {col_name}** — {count} missing ({pct:.1f}%) → Fill with median/mode")
                    else:
                        st.markdown(f"**🟢 {col_name}** — {count} missing ({pct:.1f}%) → Safe to fill")
            else:
                st.success("🟢 Data quality is excellent!")

        with col2:
            st.markdown("### ⚖️ Bias & Fairness")
            if bias_results:
                for result in bias_results:
                    if "HIGH" in result:
                        st.error(f"🔴 {result}")
                        st.markdown("→ Apply fairness-aware resampling")
                        st.markdown("→ Use bias correction algorithms")
                    elif "Slight" in result:
                        st.warning(f"🟡 {result}")
                        st.markdown("→ Monitor this regularly")
                    else:
                        st.success(f"🟢 {result}")
            else:
                st.info("ℹ️ No bias columns selected.")

        with col3:
            st.markdown("### 🤖 Model Performance")
            if accuracy is not None and accuracy > 0:
                if accuracy >= 0.85:
                    st.success(f"🟢 Excellent: {accuracy:.2%}")
                    st.markdown("→ Model is production ready!")
                elif accuracy >= 0.80:
                    st.success(f"🟢 Good: {accuracy:.2%}")
                    st.markdown("→ Model is reliable")
                elif accuracy >= 0.70:
                    st.warning(f"🟡 Moderate: {accuracy:.2%}")
                    st.markdown("→ Try hyperparameter tuning")
                    st.markdown("→ Try XGBoost or LightGBM")
                else:
                    st.error(f"🔴 Low: {accuracy:.2%}")
                    st.markdown("→ Model needs improvement")
                if top_feature:
                    st.markdown(f"**🔑 Top Factor: {top_feature}**")
                    st.markdown("→ Ensure this feature is always accurate")
            else:
                st.info("ℹ️ No model evaluated.")

        st.divider()
        st.markdown("### 📅 General Recommendations")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.info("🔄 Retrain model every 3-6 months")
        with r2:
            st.info("📉 Monitor for data drift regularly")
        with r3:
            st.info("📋 Keep audit logs for compliance")
        st.divider()

        # ── Section 8: Download Report ────────────────────
        st.header("📄 8. Download Audit Report")
        missing_dict = df.isnull().sum()
        missing_dict = missing_dict[missing_dict > 0].to_dict()
        pdf_buffer = generate_pdf(
            accuracy, missing_dict, bias_results, top_feature, risk_score)
        st.download_button(
            label="📥 Download Full Audit Report (PDF)",
            data=pdf_buffer,
            file_name=f"audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf"
        )
        st.success("✅ Audit Complete! Your AI System has been fully evaluated.")