from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

print("loading datasets")
data = fetch_california_housing()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print(f"total records : {X.shape[0]}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# training a model
model = RandomForestRegressor(n_estimators=100, random_state=42)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: ${mae * 100000:,.2f}")
print(f"R² Score: {r2:.4f}")

# NOTE: filename had a trailing space in the original script ("house_model.joblib ")
# which caused main.py's joblib.load("house_model.joblib") to fail with
# FileNotFoundError. Fixed here.
joblib.dump(model, "house_model.joblib")
joblib.dump(list(X.columns), "house_features.joblib")

print("Saved house_model.joblib and house_features.joblib")
