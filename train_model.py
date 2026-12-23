
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.metrics import roc_curve, roc_auc_score
# Load dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display first 5 rows
print(df.head())

# Check dataset shape
print("Dataset Shape:", df.shape)

# Check dataset information
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check column names
print("\nColumn Names:")
print(df.columns)

# Check data types
print("\nData Types:")
print(df.dtypes)

# Check duplicate records
print("\nDuplicates:", df.duplicated().sum())

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Check missing values before cleaning
print("\nMissing before cleaning:")
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

# Remove duplicate records
df = df.drop_duplicates()

# Check missing values after cleaning
print("\nMissing after cleaning:")
print(df.isnull().sum())

print("\nFinal Dataset Shape:", df.shape)

# Save cleaned dataset
df.to_csv("data/cleaned_churn.csv", index=False)

print("\nCleaned dataset saved successfully!")

# ==================================
# EXPLORATORY DATA ANALYSIS (EDA)
# ==================================

# 1. Churn Distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Calculate churn percentage
print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Churn distribution graph
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig("churn_distribution.png")
plt.close()

print("\nChurn distribution graph saved!")

# ==================================
# 2. Churn Based on Contract Type
# ==================================

print("\nChurn by Contract Type:")
print(pd.crosstab(df["Contract"], df["Churn"]))

plt.figure(figsize=(9, 5))

sns.countplot(data=df, x="Contract", hue="Churn")

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.savefig("contract_churn.png")
plt.close()

print("\nContract churn graph saved!")

# ==================================
# 3. Monthly Charges vs Churn
# ==================================

print("\nAverage Monthly Charges by Churn:")
print(df.groupby("Churn")["MonthlyCharges"].mean())

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="Churn", y="MonthlyCharges")

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.savefig("monthly_charges_churn.png")
plt.close()

print("\nMonthly charges graph saved!")

# ==================================
# 4. Customer Tenure vs Churn
# ==================================

print("\nAverage Tenure by Churn:")
print(df.groupby("Churn")["tenure"].mean())

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="Churn", y="tenure")

plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")

plt.savefig("tenure_churn.png")
plt.close()

print("\nTenure churn graph saved!")

# ==================================
# 5. Internet Service vs Churn
# ==================================

print("\nChurn by Internet Service:")

print(pd.crosstab(df["InternetService"], df["Churn"]))

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="InternetService", hue="Churn")

plt.title("Customer Churn by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.savefig("internet_churn.png")
plt.close()

print("\nInternet service churn graph saved!")

# ==================================
# 6. Payment Method vs Churn
# ==================================

print("\nChurn by Payment Method:")

print(pd.crosstab(df["PaymentMethod"], df["Churn"]))

# Calculate churn percentage
payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Payment Method:")
print(payment_churn)

# Create graph
plt.figure(figsize=(11, 6))

sns.countplot(data=df, x="PaymentMethod", hue="Churn")

plt.title("Customer Churn by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("payment_churn.png")
plt.close()

print("\nPayment method graph saved!")

# ==================================
# 7. Senior Citizen vs Churn
# ==================================

print("\nChurn by Senior Citizen:")

print(pd.crosstab(df["SeniorCitizen"], df["Churn"]))

# Calculate churn percentage
senior_churn = pd.crosstab(
    df["SeniorCitizen"],
    df["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Senior Citizen:")
print(senior_churn)

# Create graph
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="SeniorCitizen", hue="Churn")

plt.title("Customer Churn by Senior Citizen")
plt.xlabel("Senior Citizen (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")

plt.savefig("senior_churn.png")
plt.close()

print("\nSenior citizen graph saved!")

# ==================================
# STEP 3: DATA PREPROCESSING
# ==================================

# Load cleaned dataset
df = pd.read_csv("data/cleaned_churn.csv")

# Remove unnecessary customer ID
df = df.drop("customerID", axis=1)

print("\nCustomer ID removed!")

# Display remaining columns
print("\nRemaining Columns:")
print(df.columns)

print("\nDataset Shape:")
print(df.shape)

# ==================================
# STEP 3.2: CATEGORICAL ENCODING
# ==================================

# Separate input features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Identify categorical columns
categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns

print("\nCategorical Columns:")
print(categorical_columns)

# Encode target column
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

print("\nEncoded Target Values:")
print(pd.Series(y).value_counts())

# Apply One Hot Encoding
X = pd.get_dummies(
    X,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)

print("\nEncoded Dataset:")
print(X.head())

print("\nFinal X Shape:", X.shape)
print("Final y Shape:", y.shape)

# ==================================
# STEP 3.3: TRAIN TEST SPLIT
# ==================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Check dataset sizes
print("\nTraining and Testing Data:")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# ==================================
# STEP 4: LOGISTIC REGRESSION MODEL
# ==================================

# Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed successfully!")

# Make predictions
y_pred = model.predict(X_test)

print("\nFirst 10 Predictions:")
print(y_pred[:10])

print("\nActual Values:")
print(y_test[:10])

# ==================================
# STEP 4.3: MODEL EVALUATION
# ==================================

# Calculate evaluation metrics

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

# Display results
print("\nMODEL PERFORMANCE")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Confusion Matrix Graph
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Left"],
    yticklabels=["Stayed", "Left"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")
plt.close()

print("\nConfusion matrix graph saved!")

# ==================================
# STEP 4.4: ROC CURVE AND ROC-AUC
# ==================================

# Get probability of customer leaving
y_probability = model.predict_proba(X_test)[:, 1]

# Calculate ROC values
fpr, tpr, thresholds = roc_curve(y_test, y_probability)

# Calculate AUC score
auc_score = roc_auc_score(y_test, y_probability)

print("\nROC-AUC Score:", auc_score)

# Plot ROC Curve
plt.figure(figsize=(8, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {auc_score:.2f})"
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.savefig("roc_curve.png")
plt.close()

print("\nROC Curve saved successfully!")

# ==================================
# STEP 4.5: FEATURE IMPORTANCE
# ==================================

# Get feature names and model coefficients
feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": abs(model.coef_[0])
})

# Sort features by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# Display top 10 features
print("\nTop 10 Important Features:")
print(feature_importance.head(10))

# Create feature importance graph
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Features Influencing Customer Churn")
plt.xlabel("Absolute Coefficient")
plt.ylabel("Features")

plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

print("\nFeature importance graph saved!")

# ==================================
# STEP 5: SAVE TRAINED MODEL
# ==================================

# Save model and feature columns
joblib.dump(
    {
        "model": model,
        "features": list(X.columns)
    },
    "models/churn_model.pkl"
)

print("\nModel saved successfully!")
print("File: models/churn_model.pkl")
