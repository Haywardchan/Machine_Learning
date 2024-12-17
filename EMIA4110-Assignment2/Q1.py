import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Data: Study hours (X) and Test scores (Y)
df = pd.read_excel('Data Assignment2.xlsx')
print(df)
X = df['Hours Studied(X)'].values  # Assuming 'X' is the column name for study hours
Y = df['Test Score(Y)'].values  # Assuming 'Y' is the column name for test scores

print("X (Hours Studied):")
print(X)
print("\nY (Test Scores):")
print(Y)

# Calculate the means
mean_X = np.mean(X)
mean_Y = np.mean(Y)

# Calculate the slope (beta_1)
numerator = np.sum((X - mean_X) * (Y - mean_Y))
denominator = np.sum((X - mean_X)**2)
slope = numerator / denominator

# Calculate the intercept (beta_0)
intercept = mean_Y - slope * mean_X

# Print the equation of the line
print(f"Linear Regression Equation: Y = {slope:.2f}X + {intercept:.2f}")

# Calculate R-squared
Y_pred = slope * X + intercept
SSR = np.sum((Y_pred - mean_Y)**2)
SST = np.sum((Y - mean_Y)**2)
r_squared = SSR / SST
print(f"R-squared: {r_squared:.4f}")

# Predict the score for a student who studies for 7 hours
study_hours = 7
predicted_score = slope * study_hours + intercept
print(f"Predicted score for 7 hours of study: {predicted_score:.2f}")

