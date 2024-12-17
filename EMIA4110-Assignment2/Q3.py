import numpy as np
from Q2 import polynomial_features, X_train, y_train, X_val, y_val, best_degree

# Set the regularization parameter
lambda_reg = 0.01

# Create polynomial features of best degree
X_train_poly = polynomial_features(X_train, best_degree)

# Calculate coefficients using the closed-form solution with Ridge regression
I = np.eye(X_train_poly.shape[1])  # Identity matrix
coefficients_ridge = np.linalg.inv(X_train_poly.T @ X_train_poly + lambda_reg * I) @ X_train_poly.T @ y_train

# Predict on validation set using Ridge regression
X_val_poly = polynomial_features(X_val, best_degree)
y_val_pred_ridge = X_val_poly @ coefficients_ridge

# Calculate the sum of squared residuals (SSR) for Ridge regression
ssr_ridge = np.sum((y_val - y_val_pred_ridge) ** 2)
print("Ridge Regression Coefficients:", coefficients_ridge)
ridge_polynomial_equation = " + ".join([f"{coefficients_ridge[i]:.4f}*x^{i}" for i in range(len(coefficients_ridge))])
print(f'Ridge Regression Equation for best degree {best_degree}: y = {ridge_polynomial_equation}')

print(f'Ridge Regression - Best degree: {best_degree} with SSR: {ssr_ridge}')

