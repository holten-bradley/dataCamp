########## Classification fine tuning
# Import confusion matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd, numpy as np

# Load the dataset
diabetes_df = pd.read_csv("diabetes_clean.csv")

X = diabetes_df.drop("diabetes", axis=1).values
y = diabetes_df["diabetes"].values

knn = KNeighborsClassifier(n_neighbors=6)

X_train, y_train, X_test, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Fit the model to the training data
knn.fit(X_train, y_train)

# Predict the labels of the test data: y_pred
y_pred = knn.predict(X_test)

# Generate the confusion matrix and classification report
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))