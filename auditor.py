import pandas as pd
import numpy as np

def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f"✅ Data loaded successfully!")
    print(f"📊 Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\n📋 Columns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    return df

def check_missing_values(df):
    print("\n🔍 Checking for Missing Values...")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        print("✅ No missing values found!")
    else:
        print("⚠️ Missing values found:")
        print(missing)
    return missing

def check_bias(df):
    print("\n🔍 Checking for Bias...")
    
    # Gender bias
    print("\n📊 Loan Approval Rate by Gender:")
    gender_bias = df.groupby('Gender')['Loan_Status'].value_counts(normalize=True).unstack()
    print(gender_bias)
    
    # Education bias
    print("\n📊 Loan Approval Rate by Education:")
    edu_bias = df.groupby('Education')['Loan_Status'].value_counts(normalize=True).unstack()
    print(edu_bias)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

def train_model(df):
    print("\n🤖 Training Model...")
    
    # Drop missing values for now
    df = df.dropna()
    
    # Encode categorical columns
    le = LabelEncoder()
    categorical_cols = ['Gender', 'Married', 'Dependents', 'Education', 
                       'Self_Employed', 'Property_Area', 'Loan_Status']
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])
    
    # Split features and target
    X = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
    y = df['Loan_Status']
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Model trained successfully!")
    print(f"📊 Accuracy: {accuracy:.2%}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))
    
    return model, X_test, y_test

import shap

def explain_model(model, X_test):
    print("\n🔍 Checking Model Explainability...")
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    print("\n📊 Top features influencing predictions:")
    feature_importance = pd.DataFrame({
        'Feature': X_test.columns,
        'Importance': abs(shap_values[:, :, 1]).mean(axis=0)
    }).sort_values('Importance', ascending=False)
    
    print(feature_importance)
    return feature_importance

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from datetime import datetime

def generate_report(missing, feature_importance, accuracy):
    print("\n📄 Generating Audit Report...")
    
    filename = f"reports/audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    
    # Title
    c.setFont("Helvetica-Bold", 24)
    c.drawString(50, height - 50, "AI System Audit Report")
    
    # Date
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Model Performance
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 130, "1. Model Performance")
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 155, f"Model Accuracy: {accuracy:.2%}")
    
    # Missing Values
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 205, "2. Data Quality Issues")
    c.setFont("Helvetica", 12)
    y = height - 230
    for col, count in missing.items():
        c.drawString(50, y, f"  • {col}: {count} missing values")
        y -= 20
    
    # Feature Importance
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y - 20, "3. Top Features Influencing Decisions")
    c.setFont("Helvetica", 12)
    y = y - 45
    for _, row in feature_importance.iterrows():
        c.drawString(50, y, f"  • {row['Feature']}: {row['Importance']:.4f}")
        y -= 20
    
    # Bias Section
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y - 20, "4. Bias Detection")
    c.setFont("Helvetica", 12)
    c.drawString(50, y - 45, "  • Gender and Education bias analysis completed")
    c.drawString(50, y - 65, "  • Check terminal output for detailed breakdown")
    
    c.save()
    print(f"✅ Audit report saved: {filename}")

# Load the real dataset
df = load_data("data/train.csv")

# Check missing values
missing = check_missing_values(df)

# Check bias
check_bias(df)

# Train model
model, X_test, y_test = train_model(df)

# Explain model
feature_importance = explain_model(model, X_test)

# Generate report
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, model.predict(X_test))
generate_report(missing, feature_importance, accuracy)