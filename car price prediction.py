import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv('CarPrice_Assignment.csv')

# Basic info
print(df.info())
print(df.describe())

# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Split 'CarName' into company name
df['CarCompany'] = df['CarName'].apply(lambda x: x.split(' ')[0])
df['CarCompany'] = df['CarCompany'].str.lower()

# Remove duplicates
df.drop_duplicates(inplace=True)

# Drop unnecessary columns
df.drop(['car_ID', 'CarName'], axis=1, inplace=True)

# Encode categorical features
df = pd.get_dummies(df, drop_first=True)

# Define features and target
X = df.drop('price', axis=1)
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Evaluation
print("\nModel Evaluation:")
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# Plot actual vs predicted
plt.figure(figsize=(8,5))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.show()
