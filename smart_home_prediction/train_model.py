import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv('data.csv')

# Features (MATCH YOUR MODEL)
X = df[['Square_Feet', 'BHK', 'Location_Encoded', 'AQI',
        'Commute_Time', 'Crime_Rate', 'Flood_Risk', 'Education_Index']]

# Target
y = df['Price']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# R2 Score
r2 = r2_score(y_test, y_pred)

print("✅ R2 Score:", r2)


import pickle

with open('ml_models/new_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model Saved Successfully")


from sklearn.metrics import mean_squared_error
import numpy as np

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("✅ RMSE:", rmse)


# Training score
train_score = model.score(X_train, y_train)

# Testing score
test_score = model.score(X_test, y_test)

print("Train R2:", train_score)
print("Test R2:", test_score)