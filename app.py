import streamlit as st
import pandas as pd
import pickle as pkl

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    section[data-testid="stSidebar"] {
        background-color: #0e1117;
        border-right: 1px solid #262730;
    }
    div.stButton > button {
        background-color: #6c5ce7;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.6em 2em;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #5a4bd1;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    with open("model1.pkl", "rb") as f:
        model = pkl.load(f)
    with open("sc.pkl", "rb") as f:
        scaler = pkl.load(f)
    return model, scaler

model, scaler = load_artifacts()

FEATURE_COLUMNS = [
    'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 'gender_Male',
    'InternetService_Fiber optic', 'InternetService_No', 'Contract_One year',
    'Contract_Two year', 'PaymentMethod_Credit card (automatic)',
    'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check',
    'Partner_Yes', 'Dependents_Yes', 'PhoneService_Yes',
    'MultipleLines_No phone service', 'MultipleLines_Yes',
    'OnlineSecurity_No internet service', 'OnlineSecurity_Yes',
    'OnlineBackup_No internet service', 'OnlineBackup_Yes',
    'DeviceProtection_No internet service', 'DeviceProtection_Yes',
    'TechSupport_No internet service', 'TechSupport_Yes',
    'StreamingTV_No internet service', 'StreamingTV_Yes',
    'StreamingMovies_No internet service', 'StreamingMovies_Yes',
    'PaperlessBilling_Yes'
]

st.sidebar.title("Customer Information")

senior_citizen = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 21)
monthly_charges = st.sidebar.number_input("Monthly Charges", min_value=0.0, max_value=500.0, value=69.99, step=0.01)
total_charges = st.sidebar.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=1000.00, step=0.01)
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
payment_method = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
partner = st.sidebar.selectbox("Partner", ["No", "Yes"])
dependents = st.sidebar.selectbox("Dependents", ["No", "Yes"])
phone_service = st.sidebar.selectbox("Phone Service", ["No", "Yes"])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
online_security = st.sidebar.selectbox("Online Security", ["No internet service", "No", "Yes"])
online_backup = st.sidebar.selectbox("Online Backup", ["No internet service", "No", "Yes"])
device_protection = st.sidebar.selectbox("Device Protection", ["No internet service", "No", "Yes"])
tech_support = st.sidebar.selectbox("Tech Support", ["No internet service", "No", "Yes"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["No", "Yes"])

st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to churn based on their subscription details.")

predict_btn = st.button("Predict Churn")

if predict_btn:
    row = {col: 0 for col in FEATURE_COLUMNS}

    row["SeniorCitizen"] = 1 if senior_citizen == "Yes" else 0
    row["tenure"] = tenure
    row["MonthlyCharges"] = monthly_charges
    row["TotalCharges"] = total_charges

    if gender == "Male":
        row["gender_Male"] = 1

    if internet_service == "Fiber optic":
        row["InternetService_Fiber optic"] = 1
    elif internet_service == "No":
        row["InternetService_No"] = 1

    if contract == "One year":
        row["Contract_One year"] = 1
    elif contract == "Two year":
        row["Contract_Two year"] = 1

    if payment_method == "Credit card (automatic)":
        row["PaymentMethod_Credit card (automatic)"] = 1
    elif payment_method == "Electronic check":
        row["PaymentMethod_Electronic check"] = 1
    elif payment_method == "Mailed check":
        row["PaymentMethod_Mailed check"] = 1

    if partner == "Yes":
        row["Partner_Yes"] = 1
    if dependents == "Yes":
        row["Dependents_Yes"] = 1
    if phone_service == "Yes":
        row["PhoneService_Yes"] = 1

    if multiple_lines == "No phone service":
        row["MultipleLines_No phone service"] = 1
    elif multiple_lines == "Yes":
        row["MultipleLines_Yes"] = 1

    if online_security == "No internet service":
        row["OnlineSecurity_No internet service"] = 1
    elif online_security == "Yes":
        row["OnlineSecurity_Yes"] = 1

    if online_backup == "No internet service":
        row["OnlineBackup_No internet service"] = 1
    elif online_backup == "Yes":
        row["OnlineBackup_Yes"] = 1

    if device_protection == "No internet service":
        row["DeviceProtection_No internet service"] = 1
    elif device_protection == "Yes":
        row["DeviceProtection_Yes"] = 1

    if tech_support == "No internet service":
        row["TechSupport_No internet service"] = 1
    elif tech_support == "Yes":
        row["TechSupport_Yes"] = 1

    if streaming_tv == "No internet service":
        row["StreamingTV_No internet service"] = 1
    elif streaming_tv == "Yes":
        row["StreamingTV_Yes"] = 1

    if streaming_movies == "No internet service":
        row["StreamingMovies_No internet service"] = 1
    elif streaming_movies == "Yes":
        row["StreamingMovies_Yes"] = 1

    if paperless_billing == "Yes":
        row["PaperlessBilling_Yes"] = 1

    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ This customer is **likely to churn**. (Probability: {probability:.2%})")
    else:
        st.success(f"✅ This customer is **not likely to churn**. (Probability: {probability:.2%})")