# Name: Bayan Al-Sanai
# University: Al-Saeeda University
# Major: Information Technology
# Age: 19
# Project: Diabetes Prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Lists, Dict, Tuple, Set
symptoms = ["High Glucose", "Tired", "Thirsty"]
print("Symptoms:", symptoms)
symptoms.append("Blurred Vision")
print("After append:", symptoms)
symptoms.remove("Tired")
print("After remove:", symptoms)

patient = {"Name": "Ahmed", "Age": 45, "Glucose": 140, "BMI": 32.5}
print("Patient:", patient)
print("Glucose:", patient["Glucose"])
patient["Age"] = 46
patient.pop("BMI")
print("After pop:", patient)

normal_range = (70, 180)
print("Normal Range:", normal_range)

features = {"Glucose", "BMI", "Age", "Glucose"}
print("Features Set:", features)
features.add("Insulin")
print("After add:", features)

temp = [1, 2, 3]
del temp[0]
print("After del:", temp)

# Load data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome"]
data = pd.read_csv(url, names=columns)

print(data.head())
print(data.shape)
print(data.describe())

# Charts
plt.figure(figsize=(8, 5))
sns.countplot(x="Outcome", data=data)
plt.title("Diabetic vs Non-Diabetic")
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(data.corr(), annot=True, cmap="Blues")
plt.title("Correlation Heatmap")
plt.show()

# Split data
X = data.drop("Outcome", axis=1)
y = data["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(acc * 100, 2), "%")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# Feature Importance
importances = model.feature_importances_
plt.bar(X.columns, importances)
plt.title("Feature Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Prediction examples
test1 = [[2, 140, 80, 25, 100, 32.5, 0.6, 45]]
result1 = model.predict(test1)
print("Test 1 Result:", result1)

test2 = [[1, 90, 70, 20, 80, 22.0, 0.2, 25]]
result2 = model.predict(test2)
print("Test 2 Result:", result2)

# User input
print("Try it yourself:")
p = float(input("Enter Pregnancies: "))
g = float(input("Enter Glucose: "))
bp = float(input("Enter Blood Pressure: "))
st = float(input("Enter Skin Thickness: "))
ins = float(input("Enter Insulin: "))
bmi = float(input("Enter BMI: "))
dpf = float(input("Enter Diabetes Pedigree: "))
age = float(input("Enter Age: "))

new_patient = [[p, g, bp, st, ins, bmi, dpf, age]]
result = model.predict(new_patient)
if result[0] == 1:
    print("Result: Diabetic")
else:
    print("Result: Non-Diabetic")
