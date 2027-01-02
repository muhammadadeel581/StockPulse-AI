# StockPulse AI

AI retail and supply chain copilot (SMIT Final Project).

**Live demo:** https://fhdvmpsappdhmjaqvy8tto2.streamlit.app

## Features
- Data cleaning and feature engineering (Pandas)
- Demand forecasting (Random Forest, MAE 5.4) and low stock alerts
- Vendor delay risk (Logistic Regression, ROC AUC 0.63)
- Hypothesis testing and product clustering
- Fruit quality check (MobileNetV2, test accuracy 98.9%)
- Contract search with RAG (MiniLM and FAISS)
- 4 CrewAI agents with Gemini
- Human approval, then email through n8n and Gmail
- Dead and slow stock detection
- Ramzan and Eid planner
- New product detection
- Damage and returns with estimated loss
- Vendor late delivery rules and reliability score
- Order logging
- PySpark sales summary (Colab)
- Streamlit dashboard, PDF report, FastAPI, MLflow
- Docker build and test with GitHub Actions

## Project structure
- `src/` - Python code
- `data/` - CSV files and vendor contracts
- `models/` - trained models
- `notebooks/` - CNN and PySpark notebooks
- `n8n/` - workflow file
- `docs/` - presentation and [flowchart](docs/flowchart.md)

## Run the dashboard
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    streamlit run src/dashboard.py

## Agents and approval
    pip install crewai python-dotenv sentence-transformers requests
    python src/agents.py
    python src/approve.py

Create a `.env` file with `GEMINI_API_KEY` and `N8N_WEBHOOK_URL`.

## Limitations
- Sales, inventory, delivery and contract data are synthetic.
- Ramzan items and damage records are sample data.
- Festival boost values are assumptions.
- The delay risk model is weak on this data.
- The fruit model covers apples, bananas and oranges only.
- Photo tools that use Gemini can be wrong, so results need checking.


## Latest dashboard features

- Expiry alert with suggested discount
- Best sellers and revenue (last 30 days)
- Supermarket categories with low stock alert (sample catalog)
- CSV download for low stock list and purchase orders
- AI chatbot on stock, sales and vendor data (Gemini, with backup models)
- Shelf item scan from a photo (Gemini)
- Vendor bill scanner with bill total (Gemini, LangChain parser)
- Fruit counter from a photo, in dozens, bunches or pieces (Gemini)
