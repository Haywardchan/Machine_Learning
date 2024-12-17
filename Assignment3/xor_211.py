import numpy as np
import matplotlib.pyplot as plt

# Define the activation functions and their derivatives
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

# XOR input and output
X = np.array([[1, 0],
              [0, 1],
              [0, 0],
              [1, 1]])

y = np.array([[1],
              [1],
              [0],
              [0]])

# Function to train and evaluate model
def train_and_evaluate(X, y, hidden_nodes, learning_rate, iterations):
    input_nodes = 2
    output_nodes = 1
    
    # Initialize weights and biases
    np.random.seed(0)
    weights_input_hidden = 2*np.random.rand(input_nodes, hidden_nodes)-1
    weights_hidden_output = 2*np.random.rand(hidden_nodes, output_nodes)-1
    bias_hidden = 2*np.random.rand(hidden_nodes, 1)-1
    bias_output = 2*np.random.rand(output_nodes, 1)-1
    
    loss_values = []
    
    # Train the neural network
    for i in range(iterations):
        # Forward propagation with ReLU in hidden layer
        hidden_input = np.dot(X, weights_input_hidden) + bias_hidden.T
        hidden_layer = relu(hidden_input)
        output_layer = sigmoid(np.dot(hidden_layer, weights_hidden_output) + bias_output.T)
        
        # Calculate output layer error
        output_error = y - output_layer
        output_delta = output_error * sigmoid_derivative(output_layer)
        
        # Calculate hidden layer error
        hidden_error = np.dot(output_delta, weights_hidden_output.T)
        hidden_delta = hidden_error * relu_derivative(hidden_input)
        
        # Update weights and biases
        weights_hidden_output += np.dot(hidden_layer.T, output_delta) * learning_rate
        weights_input_hidden += np.dot(X.T, hidden_delta) * learning_rate
        bias_output += np.sum(output_delta, axis=0, keepdims=True).T * learning_rate
        bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True).T * learning_rate
        
        loss_values.append(np.mean(np.square(output_error)))
    
    return np.mean(loss_values[-100:]), loss_values  # Return average of last 100 loss values and all loss values

# Grid search parameters
hidden_nodes_options = [i for i in range(10, 200, 5)]
learning_rate_options = [0.01, 0.1, 0.5, 1.0, 10]
iterations = 10000

best_score = float('inf')
best_params = None
best_loss_values = None

# Evaluate different architectures
for hidden_nodes in hidden_nodes_options:
    for lr in learning_rate_options:
        score, loss_values = train_and_evaluate(X, y, hidden_nodes, lr, iterations)
        if score < best_score:
            best_score = score
            best_params = {'hidden_nodes': hidden_nodes, 'learning_rate': lr}
            best_loss_values = loss_values

print(f"Best parameters found:")
print(f"Hidden nodes: {best_params['hidden_nodes']}")
print(f"Learning rate: {best_params['learning_rate']}")
print(f"Best score: {best_score}")

# Train final model with best parameters
input_nodes = 2
hidden_nodes = best_params['hidden_nodes']
output_nodes = 1
learning_rate = best_params['learning_rate']

np.random.seed(0)
weights_input_hidden = 2*np.random.rand(input_nodes, hidden_nodes)-1
weights_hidden_output = 2*np.random.rand(hidden_nodes, output_nodes)-1
bias_hidden = 2*np.random.rand(hidden_nodes, 1)-1
bias_output = 2*np.random.rand(output_nodes, 1)-1

# Plot learning curve using best parameters
plt.figure()
plt.plot(range(1, iterations + 1), best_loss_values)
plt.xlabel('Epochs')
plt.ylabel('Loss Value')
plt.title(f'Loss Value vs. Epochs with ReLU hidden layer\nArchitecture: {input_nodes}:{hidden_nodes}:{output_nodes}, Learning rate: {learning_rate}')
plt.show()

# Test and print results
print("\nFinal test results:")
hidden_layer = relu(np.dot(X, weights_input_hidden) + bias_hidden.T)
test_result = sigmoid(np.dot(hidden_layer, weights_hidden_output) + bias_output.T)
rounded_test_result = np.round(test_result)

for i in range(X.shape[0]):
    print(f"For input {X[i]} output is {rounded_test_result[i][0]}")