import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load dataset
df = pd.read_csv(r"C:\Users\ic\Desktop\machine learning project\Mobiles Dataset (2025).csv", encoding='latin1')

# Convert string columns to numeric
numeric_cols = ['Mobile Weight', 'RAM', 'Front Camera', 'Back Camera', 'Battery Capacity', 'Screen Size']
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Remove rows where target is missing
df = df.dropna(subset=['Launched Price (Pakistan)'])

# Fill remaining NaN values with median for numeric columns
numeric_features = df.select_dtypes(include=['float64', 'int64']).columns
for col in numeric_features:
    df[col] = df[col].fillna(df[col].median())

# Convert categorical columns into numbers
df = pd.get_dummies(df, columns=[
    'Company Name', 'Model Name', 'Processor'
])

# Convert target to numeric (remove 'PKR' and commas)
df['Launched Price (Pakistan)'] = df['Launched Price (Pakistan)'].astype(str).str.replace('PKR', '').str.replace(',', '').str.strip()
df['Launched Price (Pakistan)'] = pd.to_numeric(df['Launched Price (Pakistan)'], errors='coerce')

# Remove any rows where conversion failed
df = df.dropna(subset=['Launched Price (Pakistan)'])

# Define target
y = df['Launched Price (Pakistan)']

# Define features
X = df.drop([
    'Launched Price (Pakistan)',
    'Launched Price (India)',
    'Launched Price (China)',
    'Launched Price (USA)',
    'Launched Price (Dubai)'
], axis=1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("MSE:", mean_squared_error(y_test, y_pred))

print(f"R²:{r2_score(y_test, y_pred):.4f}")

# Save model
joblib.dump(model, "xgboost_model.pkl")

print("Model trained and saved!")