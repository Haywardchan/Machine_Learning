
import numpy as np

# Define the activation function and its derivative
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# XOR input and output
X = np.array([[1, 0],
              [0, 1],
              [0, 0],
              [1, 1]])

y = np.array([[1],
              [1],
              [0],
              [0]])

# Initialize neural network hyperparameters
input_nodes = 2
hidden_nodes = 2
output_nodes = 1
learning_rate = 0.5
iterations = 10000

import matplotlib.pyplot as plt

# Initialize weights and biases
np.random.seed(0)
weights_input_hidden = 2*np.random.rand(input_nodes, hidden_nodes)-1
weights_hidden_output = 2*np.random.rand(hidden_nodes, output_nodes)-1
bias_hidden = 2*np.random.rand(hidden_nodes, 1)-1
bias_output = 2*np.random.rand(output_nodes, 1)-1

# Add this line after initializing weights and biases
loss_values = []

# Train the neural network
for i in range(iterations):
    # Forward propagation
    hidden_layer = sigmoid(np.dot(X, weights_input_hidden) + bias_hidden.T)
    output_layer = sigmoid(np.dot(hidden_layer, weights_hidden_output) + bias_output.T)

    # Calculate output layer error
    output_error = y - output_layer
    output_delta = output_error * sigmoid_derivative(output_layer)

    # Calculate hidden layer error
    hidden_error = np.dot(output_delta, weights_hidden_output.T)
    hidden_delta = hidden_error * sigmoid_derivative(hidden_layer)

    # Update weights and biases
    weights_hidden_output += np.dot(hidden_layer.T, output_delta) * learning_rate
    weights_input_hidden += np.dot(X.T, hidden_delta) * learning_rate
    bias_output += np.sum(output_delta, axis=0, keepdims=True).T * learning_rate 
    bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True).T * learning_rate

    # Add this line after updating weights and biases in the neural network training loop
    loss_values.append(np.mean(np.square(output_error)))

# Calculate convergent loss (average of last 100 iterations)
convergent_loss = np.mean(loss_values[-100:])
print(f"Convergent loss: {convergent_loss}")

# Test the neural network
print("Test results:")
test_result = sigmoid(np.dot(sigmoid(np.dot(X, weights_input_hidden) + bias_hidden.T), weights_hidden_output) + bias_output.T)
print(np.round(test_result))

# Add the following content after testing the neural network
plt.figure()
plt.plot(range(1, iterations + 1), loss_values)
plt.xlabel('Epochs')
plt.ylabel('Loss Value')
plt.title('Loss Value vs. Epochs')
plt.show()

# Print the test results of the neural network
print("Print test results:")
test_result = sigmoid(np.dot(sigmoid(np.dot(X, weights_input_hidden) + bias_hidden.T), weights_hidden_output) + bias_output.T)
rounded_test_result = np.round(test_result)

for i in range(X.shape[0]):
    print(f"For input {X[i]} output is {rounded_test_result[i][0]}")