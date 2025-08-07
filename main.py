import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import re

# Download VADER lexicon (only needs to be done once)
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

# Synthetic Data Generation
data = {
    'customerID': ['7590-VHVEG', '5575-GNVDE', '3668-QPYBK', '7795-CFOCW', '9237-HQITU', '9305-CDSKC', '1452-KIOVK', '6713-OKOMC', '7892-POOKP', '6380-ARCEQ'],
    'gender': ['Female', 'Male', 'Male', 'Male', 'Female', 'Female', 'Male', 'Female', 'Female', 'Male'],
    'SeniorCitizen': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    'Partner': ['Yes', 'No', 'No', 'No', 'No', 'No', 'No', 'No', 'Yes', 'No'],
    'Dependents': ['No', 'No', 'No', 'No', 'No', 'No', 'Yes', 'No', 'No', 'No'],
    'tenure': [1, 34, 2, 45, 2, 8, 22, 10, 28, 62],
    'PhoneService': ['No', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'Yes'],
    'MultipleLines': ['No phone service', 'No', 'No', 'No phone service', 'No', 'Yes', 'Yes', 'No phone service', 'Yes', 'No'],
    'InternetService': ['DSL', 'DSL', 'DSL', 'DSL', 'Fiber optic', 'Fiber optic', 'DSL', 'DSL', 'Fiber optic', 'DSL'],
    'OnlineSecurity': ['No', 'Yes', 'Yes', 'Yes', 'No', 'No', 'No', 'Yes', 'No', 'Yes'],
    'OnlineBackup': ['Yes', 'No', 'Yes', 'No', 'No', 'No', 'Yes', 'No', 'No', 'Yes'],
    'DeviceProtection': ['No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'No'],
    'TechSupport': ['No', 'No', 'No', 'Yes', 'No', 'No', 'No', 'No', 'Yes', 'No'],
    'StreamingTV': ['No', 'No', 'No', 'No', 'No', 'Yes', 'No', 'No', 'Yes', 'No'],
    'StreamingMovies': ['No', 'No', 'No', 'No', 'No', 'Yes', 'No', 'No', 'Yes', 'No'],
    'Contract': ['Month-to-month', 'One year', 'Month-to-month', 'One year', 'Month-to-month', 'Month-to-month', 'Month-to-month', 'Month-to-month', 'Month-to-month', 'Two year'],
    'PaperlessBilling': ['Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No'],
    'PaymentMethod': ['Electronic check', 'Mailed check', 'Mailed check', 'Bank transfer (automatic)', 'Electronic check', 'Electronic check', 'Credit card (automatic)', 'Mailed check', 'Electronic check', 'Bank transfer (automatic)'],
    'MonthlyCharges': [29.85, 56.95, 53.85, 42.30, 70.70, 99.65, 89.10, 29.75, 104.80, 56.15],
    'TotalCharges': [29.85, 1889.5, 108.15, 1840.75, 151.65, 820.5, 1844.75, 301.9, 3046.05, 3487.95],
    'Churn': ['No', 'No', 'Yes', 'No', 'Yes', 'Yes', 'No', 'No', 'Yes', 'No'],
    'customer_feedback': [
        "The service was great, no complaints!",
        "The internet was slow and the customer service was unhelpful.",
        "Billing issues and poor connection.",
        "Everything is working perfectly.",
        "Constantly dropping calls and no support.",
        "Happy with the speed and reliability.",
        "Occasional outages but overall good.",
        "Terrible experience, would not recommend.",
        "Love the streaming quality, but pricing is high.",
        "No issues at all, very satisfied."
    ]
}

df = pd.DataFrame(data)

# Preprocessing
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df['SeniorCitizen'] = df['SeniorCitizen'].astype(str)

# Sentiment Analysis
analyzer = SentimentIntensityAnalyzer()

def get_sentiment_score(text):
    try:
        text = str(text) # Ensure text is a string
        scores = analyzer.polarity_scores(text)
        return scores['compound']
    except:
        return 0.0

df['sentiment_score'] = df['customer_feedback'].apply(get_sentiment_score)

# Feature Engineering (simple one-hot encoding for demonstration)
df = pd.get_dummies(df, columns=['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'SeniorCitizen'], drop_first=True)

# Target Variable
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Model Training
X = df.drop(['customerID', 'Churn', 'customer_feedback'], axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))