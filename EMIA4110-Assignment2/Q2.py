import pandas as pd
import numpy as np

# Read the data
df_question3 = pd.read_excel('Data Assignment2.xlsx', sheet_name='question3_Polynomial Reg')
print(df_question3.head())

# Prepare the data
X = df_question3.iloc[:, :-1].values  # Assuming the last column is the target
y = df_question3.iloc[:, -1].values

# Split the data into training and validation sets
X_train, X_val = X[:15], X[15:]
y_train, y_val = y[:15], y[15:]

# Function to create polynomial features
def polynomial_features(X, degree):
    return np.column_stack([X**i for i in range(degree + 1)])

# Initialize variables to track the best model
best_degree = 0
min_ssr = float('inf')

# Fit polynomial regression models of increasing degree
for degree in range(1, 10):  # Testing degrees 1 to 10
    # Create polynomial features
    X_train_poly = polynomial_features(X_train, degree)
    X_val_poly = polynomial_features(X_val, degree)
    
    # Calculate coefficients using the closed-form solution
    coefficients = np.linalg.inv(X_train_poly.T @ X_train_poly) @ X_train_poly.T @ y_train
    
    # Predict on validation set
    y_val_pred = X_val_poly @ coefficients
    
    # Calculate the sum of squared residuals (SSR)
    ssr = np.sum((y_val - y_val_pred) ** 2)
    # Update the best model if the current SSR is lower
    if ssr < min_ssr:
        min_ssr = ssr
        best_degree = degree
    # break when the increased degree does not bring a better model
    else: 
        break

print(f'Best degree: {best_degree} with SSR: {min_ssr}')

# Predict the resulting strain for the given applied stress
applied_stress = 76.5  # MPa

# Create polynomial features of best degree
X_train_poly = polynomial_features(X_train, best_degree)
X_val_poly = polynomial_features(X_val, best_degree)

# Calculate coefficients using the closed-form solution
coefficients = np.linalg.inv(X_train_poly.T @ X_train_poly) @ X_train_poly.T @ y_train
polynomial_equation = " + ".join([f"{coefficients[i]:.4f}*x^{i}" for i in range(len(coefficients))])
print(f'Polynomial Regression Equation for best degree {best_degree}: y = {polynomial_equation}')
best_X_poly = polynomial_features(np.array([[applied_stress]]), best_degree)
resulting_strain = best_X_poly @ coefficients

print(f'Resulting Strain for Applied Stress {applied_stress} MPa is {resulting_strain[0]:.4f}')

