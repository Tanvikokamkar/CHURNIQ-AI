# CHURNIQ AI
## Intelligent Customer Churn Prediction & Analytics Platform

CHURNIQ AI is an end-to-end machine-learning portfolio project that estimates customer churn likelihood using telecommunications customer, service, contract, and billing attributes. It includes model comparison, hyperparameter tuning, SHAP explainability, and an interactive Streamlit dashboard.

> **Project status:** Working local Streamlit prototype. Results are experimental and should not be treated as production guarantees.

## Highlights
- 7,043 customer records and 21 original columns
- 30 engineered model features after one-hot encoding
- Logistic Regression, Decision Tree, and Random Forest comparison
- Tuned Random Forest selected using 5-fold cross-validation and ROC-AUC
- SHAP-based global feature-importance analysis
- Streamlit dashboard: Overview, Predict Customer, Model Intelligence, About Project

## Evaluation
| Metric | Tuned Random Forest |
|---|---:|
| Test accuracy | 76.01% |
| Churn precision | 53.25% |
| Churn recall | 78.88% |
| Churn F1-score | 63.58% |
| Test ROC-AUC | 0.8424 |
| Best 5-fold CV ROC-AUC | 0.8452 |

Confusion matrix (actual rows, predicted columns): `[[776, 259], [79, 295]]`.

The tuned model improves churn recall and ROC-AUC compared with the original Random Forest, while reducing accuracy and precision. This is a trade-off, not an unconditional improvement.

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, SHAP, Matplotlib, Joblib, Streamlit.

## Run Locally
1. Create and activate a Python virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Ensure `app.py`, `customer_churn_model_optimized.pkl`, and `model_features_optimized.pkl` are in the project root.
4. Start the dashboard: `python -m streamlit run app.py`

## Repository Structure
```text
CHURNIQ-AI/
├── app.py
├── customer_churn_model_optimized.pkl
├── model_features_optimized.pkl
├── CHURNIQ_SHAP_Importance.png
├── requirements.txt
├── README.md
├── .gitignore
└── docs/
    └── CHURNIQ_AI_Technical_Report.pdf
```

## Responsible Use & Limitations
This project is an educational and portfolio prototype. It uses a historical public dataset and a single held-out test split. Model scores may not generalize to current customers or other providers. Predicted probabilities are estimates, not guarantees. Validate on newer independent data, assess probability calibration, fairness, privacy, drift, and business impact before any real deployment.

## Dataset
The project was developed using the Telco Customer Churn dataset. Before redistributing the dataset, check its license and terms. If redistribution is not permitted, omit the data file and document how to obtain it.

## Documentation
See [`docs/CHURNIQ_AI_Technical_Report.pdf`](docs/CHURNIQ_AI_Technical_Report.pdf) for the detailed technical report.
