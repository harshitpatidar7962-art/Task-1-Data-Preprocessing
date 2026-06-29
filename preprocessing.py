import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# ----------------------------
# Explore Dataset
# ----------------------------
print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# ----------------------------
# Handle Missing Values
# ----------------------------

# Fill Age with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin because it has many missing values
df.drop("Cabin", axis=1, inplace=True)

# ----------------------------
# Encode Categorical Variables
# ----------------------------

encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])
df["Embarked"] = encoder.fit_transform(df["Embarked"])

# ----------------------------
# Standardize Numerical Features
# ----------------------------

scaler = StandardScaler()

df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

# ----------------------------
# Visualize Outliers Before Removal
# ----------------------------

plt.figure(figsize=(8,5))
sns.boxplot(data=df[["Age", "Fare"]])
plt.title("Boxplot Before Removing Outliers")
plt.show()

# ----------------------------
# Remove Outliers using IQR
# ----------------------------

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Fare"] >= lower) & (df["Fare"] <= upper)]

# ----------------------------
# Visualize After Removing Outliers
# ----------------------------

plt.figure(figsize=(8,5))
sns.boxplot(data=df["Fare"])
plt.title("Boxplot After Removing Outliers")
plt.show()

# ----------------------------
# Save Cleaned Dataset
# ----------------------------

df.to_csv("cleaned_titanic.csv", index=False)

print("\nData preprocessing completed successfully!")