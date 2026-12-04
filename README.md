# CHURNIQ AI – Customer Churn Prediction System

An AI-powered customer churn prediction platform built using Machine Learning, Explainable AI (SHAP), and Streamlit.

## Project Overview

CHURNIQ AI predicts whether a telecommunications customer is likely to discontinue their service. It helps demonstrate how machine learning can support customer-retention analysis through predictive modelling and explainable insights.

## Key Features

- Customer churn prediction
- Interactive Streamlit dashboard
- Random Forest model optimization
- Machine learning model comparison
- SHAP-based feature importance
- Model evaluation and performance analysis
- Customer-level prediction interface

## Model Performance

The optimized Random Forest model achieved the following test results:

| Metric | Score |
|---|---:|
| Accuracy | 76.01% |
| Precision | 53.25% |
| Recall | 78.88% |
| F1-Score | 63.58% |
| ROC-AUC | 84.24% |

**Cross-validation ROC-AUC:** 84.52%

The optimized model prioritizes identifying more potential churn customers, with a trade-off in precision and accuracy.

## Explainable AI – SHAP

SHAP (SHapley Additive exPlanations) is used to understand which customer features influence model predictions.

The analysis identified important features such as:
- Customer tenure
- Internet service type
- Contract type
- Total charges
- Payment method

See `CHURNIQ_SHAP_Importance.png` for the feature-importance visualization.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Joblib
- Streamlit

## Project Structure

```text
CHURNIQ-AI/
│
├── app.py
├── customer_churn_model_optimized.pkl
├── model_features_optimized.pkl
├── CHURNIQ_SHAP_Importance.png
├── CHURNIQ_AI_Technical_Report.pdf
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Execution

1. Clone the repository:

```bash
git clone https://github.com/Tanvikokamkar/CHURNIQ-AI.git
```

2. Open the project folder:

```bash
cd CHURNIQ-AI
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Launch the dashboard:

```bash
python -m streamlit run app.py
```

5. Open the local URL displayed in the terminal.

## Model Development Workflow

1. Data cleaning and preprocessing
2. Feature engineering
3. Train-test splitting
4. Model comparison
5. Hyperparameter tuning using GridSearchCV
6. Model evaluation
7. SHAP explainability
8. Streamlit dashboard development

## Limitations

- Predictions are estimates, not guarantees of customer behaviour.
- Model performance depends on the dataset and its representativeness.
- Further validation on new customer data is required before real-world deployment.

## Future Enhancements

- Real-time customer churn monitoring
- Cloud deployment
- Advanced model experimentation
- Customer retention recommendation system
- Interactive analytics and reporting

## Author

**Tanvi Kokamkar**

Machine Learning | Artificial Intelligence | Python

---

*CHURNIQ AI – Turning customer data into predictive insights.*
## 📸 Dashboard Screenshots

### 1. Project Overview
![Project Overview](dashboard_overview%201.png)

### 2. Customer Prediction
![Customer Prediction](Predict%20Customer.png)

### 3. Model Intelligence
![Model Intelligence](Model%20Intelligence.png)

### 4. SHAP Feature Importance
![SHAP Feature Importance](CHURNIQ_SHAP_Importance.png)
