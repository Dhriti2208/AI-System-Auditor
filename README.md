# AI System Auditor

An intelligent ML auditing framework for detecting bias, data quality issues, and model performance degradation using SHAP explainability.

## Features

* Bias and fairness detection
* SHAP-based explainability
* Dynamic risk scoring
* Automated PDF audit report generation
* Supports `.pkl`, `.h5`, and `.pt` model formats
* Interactive Streamlit dashboard

## Tech Stack

* Python
* Streamlit
* Scikit-learn
* SHAP
* Plotly
* ReportLab

## Project Structure

* `app.py` – Main Streamlit application
* `auditor.py` – Core auditing engine
* `dashboard.py` – Demo dashboard
* `data/` – Datasets used for evaluation
* `models/` – Pre-trained model files
* `AI_System_Auditor_Complete_Report.pdf` – Detailed project report

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Author

Dhriti Jain
