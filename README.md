# Implementation-of-Decision-Tree-Classifier-Model-for-Predicting-Employee-Churn

## AIM:
To write a program to implement the Decision Tree Classifier Model for Predicting Employee Churn.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required Python libraries such as Pandas and Scikit-learn.
2. Load the Employee.csv dataset using Pandas.
3. Select the relevant employee attributes as input features and left as the target variable.
4. Split the dataset into training and testing data.
5. Create a Decision Tree Classifier model.
6. Train the Decision Tree model using the training dataset.
7. Predict the employee churn status for the testing dataset.
8. Calculate the accuracy of the Decision Tree Classifier.
9. Display the confusion matrix and classification report.
10. Predict the churn status of a new employee using the trained model.

## Program:
```
/*
Program to implement the Decision Tree Classifier Model for Predicting Employee Churn.
Developed by: JEEVAN IRUDHAYAM L
RegisterNumber: 212225103001  
*/
```
```

import pandas as pd
from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Upload dataset
uploaded = files.upload()

# Load dataset
data = pd.read_csv(next(iter(uploaded)))

# Display dataset
print("First five records:")
print(data.head())

# Select input features
X = data[[
    "satisfaction_level",
    "last_evaluation",
    "number_project",
    "average_montly_hours",
    "time_spend_company",
    "Work_accident",
    "promotion_last_5years"
]]

# Select target variable
y = data["left"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Decision Tree Classifier
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict values
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nActual Churn Status:")
print(y_test.values[:20])

print("\nPredicted Churn Status:")
print(y_pred[:20])

print("\nAccuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# New employee prediction
new_employee = pd.DataFrame({
    "satisfaction_level": [0.35],
    "last_evaluation": [0.80],
    "number_project": [5],
    "average_montly_hours": [250],
    "time_spend_company": [5],
    "Work_accident": [0],
    "promotion_last_5years": [0]
})

prediction = model.predict(new_employee)

print("\nNew Employee Prediction:")

if prediction[0] == 1:
    print("Employee will leave")
else:
    print("Employee will stay")

```

## Output:
<img width="792" height="661" alt="image" src="https://github.com/user-attachments/assets/1a894d1c-90c2-490a-886e-95b8b7a2d812" />
<img width="617" height="257" alt="image" src="https://github.com/user-attachments/assets/0189cec6-d1c7-49fe-8986-957183f4f74e" />


## Result:
Thus the program to implement the  Decision Tree Classifier Model for Predicting Employee Churn is written and verified using python programming.
