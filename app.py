
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CHURNIQ AI | Intelligence Platform",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_assets():
    model = joblib.load("customer_churn_model.pkl")
    features = joblib.load("model_features.pkl")
    return model, features

try:
    model, features = load_assets()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    background:
    radial-gradient(circle at 80% 0%, #20204a 0%, transparent 30%),
    #090d18;
    color: #e8ecf8;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #101526;
    border-right: 1px solid #252d45;
}

[data-testid="stSidebar"] * {
    color: #dce4f7;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -1px;
}

h1 {
    color: #f4f6ff !important;
    font-weight: 700 !important;
}

h2, h3 {
    color: #d9e2ff !important;
}

p, label {
    color: #aebbd3;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #171f35, #11182a);
    border: 1px solid #293653;
    padding: 20px;
    border-radius: 16px;
}

div[data-testid="stMetricLabel"] {
    color: #9eacc8;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
    font-family: 'Space Grotesk', sans-serif;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #5265ed, #9861ed);
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 45px;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    border: 1px solid #a7a5ff;
    color: white;
    box-shadow: 0 0 22px #6659ee55;
}

div[data-testid="stForm"] {
    background: #121a2d;
    border: 1px solid #293653;
    border-radius: 16px;
    padding: 22px;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #171f35;
    border-color: #34415e;
    border-radius: 9px;
}

hr {
    border-color: #293653;
}

.hero {
    background: linear-gradient(110deg, #18254b, #272052, #172344);
    border: 1px solid #394779;
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 24px;
}

.hero-label {
    color: #9daeff;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
}

.hero-title {
    color: white;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 38px;
    font-weight: 700;
    margin-top: 10px;
}

.hero-description {
    color: #bdc9e8;
    font-size: 15px;
    margin-top: 8px;
}

.section-label {
    color: #8e9fca;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.panel {
    background: linear-gradient(145deg, #171f35, #101729);
    border: 1px solid #293653;
    padding: 22px;
    border-radius: 16px;
    margin-bottom: 18px;
}

.result-card {
    background: linear-gradient(120deg, #18294b, #24204b);
    border: 1px solid #5968a7;
    border-radius: 18px;
    padding: 25px;
}

.small-muted {
    color: #94a3c5;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("""
<div style="padding:12px 4px 25px 4px;">
    <div style="font-size:12px;color:#8b9fff;letter-spacing:3px;">
        INTELLIGENCE PLATFORM
    </div>
    <div style="font-size:29px;font-weight:700;color:white;">
        CHURNIQ <span style="color:#8d79ff;">AI.</span>
    </div>
    <div style="font-size:12px;color:#8794b2;">
        Customer Intelligence System
    </div>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Overview",
        "Predict Customer",
        "Model Intelligence",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("MACHINE LEARNING PROJECT")
st.sidebar.caption("Random Forest Classifier")
st.sidebar.caption("Version 1.0")

# ==========================================
# CHART STYLE
# ==========================================

def style_chart(ax):
    ax.set_facecolor("#171f35")
    ax.tick_params(colors="#b5c2df")
    ax.xaxis.label.set_color("#b5c2df")
    ax.yaxis.label.set_color("#b5c2df")
    for spine in ax.spines.values():
        spine.set_color("#34415e")

# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">◈ CUSTOMER INTELLIGENCE / OVERVIEW</div>
        <div class="hero-title">Understand. Predict. Retain.</div>
        <div class="hero-description">
            Machine learning insights for understanding customer churn
            and supporting data-driven retention decisions.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">BUSINESS SNAPSHOT</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", "7,043")
    c2.metric("Retained Customers", "5,174", "73.46%")
    c3.metric("Churned Customers", "1,869", "26.54%")
    c4.metric("Model Accuracy", "77.43%")

    st.divider()

    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("### Customer Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#171f35")
        ax.set_facecolor("#171f35")

        ax.pie(
            [5174, 1869],
            labels=["Retained", "Churned"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#6579f5", "#ad76f5"],
            textprops={"color": "white", "fontsize": 11},
            wedgeprops={"width": 0.40, "edgecolor": "#171f35"}
        )

        ax.set_title(
            "Churn Composition",
            color="white",
            fontsize=14,
            pad=15
        )

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("### Churn Insights")

        st.markdown("""
        <div class="panel">
            <div class="small-muted">OBSERVATION 01</div>
            <h3>26.54% Churn Rate</h3>
            A little over one in four customers in this dataset
            have discontinued the service.
            <hr>
            <div class="small-muted">OBSERVATION 02</div>
            <h3>73.46% Retention</h3>
            Most customers remain with the company.
            <hr>
            <div class="small-muted">OBSERVATION 03</div>
            <h3>Retention Opportunity</h3>
            Predictive analysis can help identify customers
            who may need additional attention.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Model at a Glance")

    a, b, c = st.columns(3)
    a.info("**Algorithm**\n\nRandom Forest")
    b.info("**Training split**\n\n80% training / 20% testing")
    c.info("**Input features**\n\n30 encoded features")

# ==========================================
# PREDICT CUSTOMER
# ==========================================

elif page == "Predict Customer":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">◈ PREDICTIVE ANALYTICS</div>
        <div class="hero-title">Customer Risk Assessment</div>
        <div class="hero-description">
            Enter customer attributes to generate a machine learning prediction.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("customer_form"):

        st.markdown("### 01 — Customer Profile")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
            Partner = st.selectbox("Partner", ["Yes", "No"])

        with col2:
            Dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.number_input(
                "Tenure (months)", 0, 72, 12
            )
            PhoneService = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

        with col3:
            MultipleLines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )
            PaperlessBilling = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )
            Contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

        st.divider()
        st.markdown("### 02 — Service Configuration")

        col1, col2 = st.columns(2)

        with col1:
            InternetService = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )
            OnlineSecurity = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )
            OnlineBackup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )
            DeviceProtection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            TechSupport = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )
            StreamingTV = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )
            StreamingMovies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )
            PaymentMethod = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        st.divider()
        st.markdown("### 03 — Billing Information")

        col1, col2 = st.columns(2)

        with col1:
            MonthlyCharges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

        with col2:
            TotalCharges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "GENERATE PREDICTION  →",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": SeniorCitizen,
            "Partner": Partner,
            "Dependents": Dependents,
            "tenure": tenure,
            "PhoneService": PhoneService,
            "MultipleLines": MultipleLines,
            "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity,
            "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection,
            "TechSupport": TechSupport,
            "StreamingTV": StreamingTV,
            "StreamingMovies": StreamingMovies,
            "Contract": Contract,
            "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges
        }])

        encoded = pd.get_dummies(
            customer,
            drop_first=True,
            dtype=int
        )

        encoded = encoded.reindex(
            columns=features,
            fill_value=0
        )

        prediction = model.predict(encoded.to_numpy())[0]
        probabilities = model.predict_proba(encoded.to_numpy())[0]

        stay = float(probabilities[0] * 100)
        churn = float(probabilities[1] * 100)

        st.divider()
        st.markdown("### Prediction Output")

        if prediction == 1:
            st.error("HIGHER CHURN LIKELIHOOD — The model predicts churn.")
        else:
            st.success("LOWER CHURN LIKELIHOOD — The model predicts retention.")

        c1, c2 = st.columns(2)

        c1.metric("Retention Probability", f"{stay:.2f}%")
        c2.metric("Churn Probability", f"{churn:.2f}%")

        st.markdown("### Probability Analysis")

        probability_df = pd.DataFrame({
            "Outcome": ["Stay", "Churn"],
            "Probability (%)": [stay, churn]
        })

        st.bar_chart(
            probability_df,
            x="Outcome",
            y="Probability (%)"
        )

        st.caption(
            "Probabilities are model estimates and should not be "
            "interpreted as guarantees or calibrated risk scores."
        )

# ==========================================
# MODEL INTELLIGENCE
# ==========================================

elif page == "Model Intelligence":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">◈ MODEL MONITORING</div>
        <div class="hero-title">Model Intelligence</div>
        <div class="hero-description">
            Evaluation metrics and feature importance from the trained model.
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", "77.43%")
    c2.metric("Precision — Churn", "57%")
    c3.metric("Recall — Churn", "64%")
    c4.metric("F1-score — Churn", "60%")

    st.caption("Metrics are from the existing 20% test set.")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("### Confusion Matrix")

        cm = np.array([
            [851, 184],
            [134, 240]
        ])

        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#171f35")
        ax.set_facecolor("#171f35")

        ax.imshow(cm, cmap="Purples")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Stay", "Churn"], color="white")
        ax.set_yticklabels(["Stay", "Churn"], color="white")
        ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("Actual", color="white")
        ax.set_title("Test Set Classification", color="white")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=15,
                    fontweight="bold"
                )

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("### Class-wise Performance")

        report = pd.DataFrame({
            "Metric": ["Precision", "Recall", "F1-score"],
            "Stay": [0.86, 0.82, 0.84],
            "Churn": [0.57, 0.64, 0.60]
        }).set_index("Metric")

        st.dataframe(
            report.style.format("{:.2f}"),
            use_container_width=True
        )

    st.divider()

    st.markdown("### Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    ).head(10)

    st.bar_chart(
        importance.set_index("Feature"),
        horizontal=True
    )

    st.caption(
        "Feature importance indicates contribution to the model's "
        "splitting decisions; it does not establish causation."
    )

# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">◈ PROJECT DOCUMENTATION</div>
        <div class="hero-title">The Intelligence Behind CHURNIQ</div>
        <div class="hero-description">
            A machine learning classification project for telecom
            customer churn prediction.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Objective")

    st.write("""
    The objective is to develop a predictive machine learning system
    that estimates whether a telecom customer is likely to discontinue
    the service based on customer demographics, service subscriptions
    and billing information.
    """)

    st.markdown("### Technology Stack")

    c1, c2, c3 = st.columns(3)

    c1.info("**Python**\n\nCore programming language")
    c2.info("**Pandas & NumPy**\n\nData processing")
    c3.info("**Scikit-learn**\n\nMachine learning")

    c1, c2, c3 = st.columns(3)

    c1.info("**Matplotlib**\n\nData visualization")
    c2.info("**Streamlit**\n\nInteractive dashboard")
    c3.info("**Joblib**\n\nModel persistence")

    st.markdown("### Machine Learning Workflow")

    st.markdown("""
    1. Dataset collection and exploration
    2. Data cleaning and preprocessing
    3. Exploratory Data Analysis
    4. Categorical feature encoding
    5. Stratified train-test split
    6. Random Forest model training
    7. Model evaluation
    8. Model deployment using Streamlit
    """)

    st.markdown("### Model Specifications")

    st.write("**Algorithm:** Random Forest Classifier")
    st.write("**Estimators:** 200 decision trees")
    st.write("**Class balancing:** Balanced class weights")
    st.write("**Training split:** 80%")
    st.write("**Testing split:** 20%")
    st.write("**Dataset records:** 7,043")
    st.write("**Encoded features:** 30")

    st.divider()

    st.markdown("""
    <div class="panel">
        <h3>CHURNIQ AI</h3>
        <p>Academic Machine Learning Project</p>
        <p class="small-muted">
        Customer analytics • Predictive modeling • Decision support
        </p>
    </div>
    """, unsafe_allow_html=True)
