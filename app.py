
import streamlit as st
import pandas as pd
import joblib

# ==================================
# PAGE CONFIGURATION
# ==================================

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# ==================================
# LOAD DATA AND MODEL
# ==================================

df = pd.read_csv("data/cleaned_churn.csv")

saved_data = joblib.load("models/churn_model.pkl")

model = saved_data["model"]
features = saved_data["features"]

# ==================================
# DASHBOARD TITLE
# ==================================

st.title("📊 Customer Churn Analytics Dashboard")

st.write(
    "Analyze customer behavior and predict customer churn using Machine Learning."
)

st.divider()

# ==================================
# SIDEBAR
# ==================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Overview", "Customer Analytics", "Churn Prediction"]
)

# ==================================
# OVERVIEW PAGE
# ==================================

if page == "Overview":

    st.header("Business Overview")

    total_customers = len(df)

    churned_customers = len(df[df["Churn"] == "Yes"])

    retained_customers = len(df[df["Churn"] == "No"])

    churn_rate = (churned_customers / total_customers) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", total_customers)
    col2.metric("Churned Customers", churned_customers)
    col3.metric("Retained Customers", retained_customers)
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    st.subheader("Customer Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    st.bar_chart(churn_counts)

# ==================================
# CUSTOMER ANALYTICS PAGE
# ==================================

elif page == "Customer Analytics":

    st.header("Customer Analytics")

    st.subheader("Churn by Contract")

    contract_data = pd.crosstab(
        df["Contract"],
        df["Churn"]
    )

    st.bar_chart(contract_data)

    st.subheader("Churn by Internet Service")

    internet_data = pd.crosstab(
        df["InternetService"],
        df["Churn"]
    )

    st.bar_chart(internet_data)

# ==================================
# CHURN PREDICTION PAGE
# ==================================

elif page == "Churn Prediction":

    st.header("Predict Customer Churn")

    st.write(
        "Enter customer information to predict the possibility of churn."
    )

    st.divider()

    with st.form("customer_form"):

        st.subheader("Customer Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )

            partner = st.selectbox(
                "Has Partner?", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?", ["Yes", "No"]
            )

            tenure = st.slider(
                "Tenure (Months)", 0, 72, 12
            )

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

        with col2:

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        st.divider()

        st.subheader("Billing Information")

        col3, col4 = st.columns(2)

        with col3:

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

        with col4:

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=500.0
            )

        submit = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    # ==================================
    # MAKE PREDICTION
    # ==================================

    if submit:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        # Use original training categories to ensure
        # one-hot encoding matches the trained model.

        training_data = df.drop(
            columns=["customerID", "Churn"]
        )

        combined_data = pd.concat(
            [training_data, customer],
            ignore_index=True
        )

        encoded_data = pd.get_dummies(
            combined_data,
            drop_first=True,
            dtype=int
        )

        # Select the newly entered customer
        customer_encoded = encoded_data.iloc[[-1]]

        # Match model training columns and order
        customer_encoded = customer_encoded.reindex(
            columns=features,
            fill_value=0
        )

        # Predict
        prediction = model.predict(customer_encoded)[0]

        probability = model.predict_proba(
            customer_encoded
        )[0][1]

        # Display results
        st.divider()

        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with result_col2:

            st.metric(
                "Prediction",
                "Likely to Leave" if prediction == 1 else "Likely to Stay"
            )

        if prediction == 1:

            st.error(
                "High Risk: The model predicts that this customer may leave."
            )

        else:

            st.success(
                "Low Risk: The model predicts that this customer may stay."
            )

        st.caption(
            "Predictions are estimates based on the trained model, "
            "not guarantees of future customer behavior."
        )
