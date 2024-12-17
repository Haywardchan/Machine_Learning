import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load the MNIST dataset
digits = load_digits()
X = digits.data
y = digits.target
print("X shape", X.shape)
print("y shape", y.shape)

# Modify the labels to create a binary target: 'odd' or 'even'
y_binary = np.where(y % 2 == 0, 0, 1)  # 0 for even, 1 for odd

# Preprocess the data: normalize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("X_scaled shape", X_scaled.shape)
# Split the dataset into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y_binary, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
print("X_train shape", X_train.shape)
print("X_val shape", X_val.shape)
print("X_test shape", X_test.shape)
print("y_train shape", y_train.shape)
print("y_val shape", y_val.shape)
print("y_test shape", y_test.shape)
# Train and validate classifiers
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Support Vector Machine": SVC(),
    "k-Nearest Neighbors": KNeighborsClassifier()
}

best_model = None
best_accuracy = 0

for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_val_pred)
    print(f"{model_name} Validation Accuracy: {accuracy:.4f}")
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model_name
        best_classifier = model

print(f"Best performing model: {best_model} with accuracy: {best_accuracy:.4f}")

# Test the best model on the test set
y_test_pred = best_classifier.predict(X_test)
test_accuracy = accuracy_score(y_test, y_test_pred)
print(f"Test Accuracy of {best_model}: {test_accuracy:.4f}")
