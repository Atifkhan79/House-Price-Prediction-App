from sklearn.datasets import fetch_california_housing
import pandas as pd

# Load dataset
data = fetch_california_housing()

# Create DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add target column
df["Price"] = data.target

# Display information
print("Shape:", df.shape)
print(df.head())
print(df.describe())
