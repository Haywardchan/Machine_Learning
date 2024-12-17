import numpy as np
import matplotlib.pyplot as plt

# Enhanced activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x)**2

# XOR input and output with slight noise for better generalization
X = np.array([[1, 0],
              [0, 1],
              [0, 0],
              [1, 1]])
X = X + np.random.normal(0, 0.01, X.shape)

y = np.array([[1],
              [1],
              [0],
              [0]])

# Improved neural network parameters
input_nodes = 2
hidden_nodes = 8  # Increased number of hidden nodes
output_nodes = 1
learning_rate = 0.1  # Reduced learning rate for stability
iterations = 15000  # Increased iterations
batch_size = 2  # Mini-batch training
l2_lambda = 0.001  # L2 regularization parameter

# Xavier/Glorot initialization for better initial weights
weights_input_hidden = np.random.randn(input_nodes, hidden_nodes) * np.sqrt(2.0/(input_nodes + hidden_nodes))
weights_hidden_output = np.random.randn(hidden_nodes, output_nodes) * np.sqrt(2.0/(hidden_nodes + output_nodes))
bias_hidden = np.zeros((hidden_nodes, 1))
bias_output = np.zeros((output_nodes, 1))

loss_values = []
momentum_w1 = np.zeros_like(weights_input_hidden)
momentum_w2 = np.zeros_like(weights_hidden_output)
momentum_b1 = np.zeros_like(bias_hidden)
momentum_b2 = np.zeros_like(bias_output)
momentum = 0.9

# Training with improvements
for i in range(iterations):
    # Mini-batch sampling
    indices = np.random.permutation(len(X))[:batch_size]
    batch_X = X[indices]
    batch_y = y[indices]
    
    # Forward propagation with tanh in hidden layer
    hidden_layer = tanh(np.dot(batch_X, weights_input_hidden) + bias_hidden.T)
    output_layer = sigmoid(np.dot(hidden_layer, weights_hidden_output) + bias_output.T)
    
    # Cross entropy loss with L2 regularization
    loss = -np.mean(batch_y * np.log(output_layer + 1e-7) + (1-batch_y) * np.log(1-output_layer + 1e-7))
    loss += l2_lambda * (np.sum(weights_input_hidden**2) + np.sum(weights_hidden_output**2))
    loss_values.append(loss)
    
    # Backward propagation
    output_error = output_layer - batch_y
    output_delta = output_error * sigmoid_derivative(output_layer)
    
    hidden_error = np.dot(output_delta, weights_hidden_output.T)
    hidden_delta = hidden_error * tanh_derivative(hidden_layer)
    
    # Gradient calculation with L2 regularization
    dw2 = np.dot(hidden_layer.T, output_delta) + l2_lambda * weights_hidden_output
    dw1 = np.dot(batch_X.T, hidden_delta) + l2_lambda * weights_input_hidden
    db2 = np.sum(output_delta, axis=0, keepdims=True).T
    db1 = np.sum(hidden_delta, axis=0, keepdims=True).T
    
    # Update with momentum
    momentum_w2 = momentum * momentum_w2 - learning_rate * dw2
    momentum_w1 = momentum * momentum_w1 - learning_rate * dw1
    momentum_b2 = momentum * momentum_b2 - learning_rate * db2
    momentum_b1 = momentum * momentum_b1 - learning_rate * db1
    
    weights_hidden_output += momentum_w2
    weights_input_hidden += momentum_w1
    bias_output += momentum_b2
    bias_hidden += momentum_b1
    
    # Learning rate decay
    if i % 5000 == 0:
        learning_rate *= 0.9

# Plot learning curve
plt.figure(figsize=(10, 6))
plt.plot(loss_values)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Training Loss Over Time')
plt.yscale('log')
plt.grid(True)
plt.show()

# Test the network
print("\nTest results:")
test_hidden = tanh(np.dot(X, weights_input_hidden) + bias_hidden.T)
test_output = sigmoid(np.dot(test_hidden, weights_hidden_output) + bias_output.T)
rounded_output = np.round(test_output)

for i in range(len(X)):
    print(f"Input: {X[i]}, Predicted: {rounded_output[i][0]}, Actual: {y[i][0]}")

print(f"\nFinal loss: {loss_values[-1]}")

