# StockPulse AI

AI retail and supply chain copilot (SMIT capstone project).

## Features
- Data cleaning and feature engineering (Pandas)
- Demand forecasting (Random Forest, MAE 5.4)
- Vendor delay risk (Logistic Regression, ROC AUC 0.63)
- Hypothesis testing and product clustering
- Fruit quality check (MobileNetV2, test accuracy 98.9%)
- RAG search on vendor contracts (FAISS)
- 4 CrewAI agents with Gemini
- Human approval, then email through n8n and Gmail
- Streamlit dashboard, PDF report, FastAPI, MLflow
- Docker build and test with GitHub Actions

## Run
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    streamlit run src\dashboard.py
    python src\agents.py
    python src\approve.py

Create a .env file with GEMINI_API_KEY and N8N_WEBHOOK_URL.

## Limitations
- Sales, inventory, delivery and contract data are synthetic.
- The delay risk model is weak on this data.
- The fruit model covers apples, bananas and oranges only.
