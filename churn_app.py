import streamlit as st
import pickle
import pandas as pd


model = pickle.load(open('rf_tuned.pkl', 'rb'))
encoders = pickle.load(open('encoders.pkl', 'rb'))

st.title("Customer Churn Prediction")

st.sidebar.header("📈 Model Performance")

st.sidebar.metric("Accuracy", "77.9%")
st.sidebar.metric("Recall", "67%")
st.sidebar.metric("F1 Score", "62%")
st.sidebar.metric("ROC-AUC", "84%")

# Customer Information

gender = st.selectbox(
    "Gender",
    encoders['gender'].classes_
)

senior_citizen = st.selectbox(
    "Senior Citizen",
    [0, 1]
)

partner = st.selectbox(
    "Partner",
    encoders['Partner'].classes_
)

dependents = st.selectbox(
    "Dependents",
    encoders['Dependents'].classes_
)

tenure = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=100,
    value=12
)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=50.0
)

total_charges = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=500.0
)
phone_service = st.selectbox(
    "Phone Service",
    encoders['PhoneService'].classes_
)

multiple_lines = st.selectbox(
    "Multiple Lines",
    encoders['MultipleLines'].classes_
)

internet_service = st.selectbox(
    "Internet Service",
    encoders['InternetService'].classes_
)

online_security = st.selectbox(
    "Online Security",
    encoders['OnlineSecurity'].classes_
)

online_backup = st.selectbox(
    "Online Backup",
    encoders['OnlineBackup'].classes_
)

device_protection = st.selectbox(
    "Device Protection",
    encoders['DeviceProtection'].classes_
)

tech_support = st.selectbox(
    "Tech Support",
    encoders['TechSupport'].classes_
)

streaming_tv = st.selectbox(
    "Streaming TV",
    encoders['StreamingTV'].classes_
)

streaming_movies = st.selectbox(
    "Streaming Movies",
    encoders['StreamingMovies'].classes_
)

contract = st.selectbox(
    "Contract",
    encoders['Contract'].classes_
)

paperless_billing = st.selectbox(
    "Paperless Billing",
    encoders['PaperlessBilling'].classes_
)

payment_method = st.selectbox(
    "Payment Method",
    encoders['PaymentMethod'].classes_
)
if st.button("Predict Churn"):

    input_data = pd.DataFrame({
        'gender':[gender],
        'SeniorCitizen':[senior_citizen],
        'Partner':[partner],
        'Dependents':[dependents],
        'tenure':[tenure],
        'PhoneService':[phone_service],
        'MultipleLines':[multiple_lines],
        'InternetService':[internet_service],
        'OnlineSecurity':[online_security],
        'OnlineBackup':[online_backup],
        'DeviceProtection':[device_protection],
        'TechSupport':[tech_support],
        'StreamingTV':[streaming_tv],
        'StreamingMovies':[streaming_movies],
        'Contract':[contract],
        'PaperlessBilling':[paperless_billing],
        'PaymentMethod':[payment_method],
        'MonthlyCharges':[monthly_charges],
        'TotalCharges':[total_charges]
    })

    # Encoding
    for col in encoders:
        input_data[col] = encoders[col].transform(input_data[col])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"Customer is likely to CHURN 😔\n\nProbability: {probability:.2%}")
    else:
        st.success(f"Customer is likely to STAY 😊\n\nProbability of Churn: {probability:.2%}")