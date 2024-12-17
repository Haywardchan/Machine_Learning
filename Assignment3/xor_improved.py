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

# Try different hyperparameter combinations
hidden_nodes_options = [2, 4, 8]
learning_rates = [0.5, 0.1, 0.01]
best_loss = float('inf')
best_params = {}
best_weights = None
best_loss_values = None

for hidden_nodes in hidden_nodes_options:
    for learning_rate in learning_rates:
        # Initialize neural network hyperparameters
        input_nodes = 2
        output_nodes = 1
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

            # Calculate cross entropy loss
            epsilon = 1e-15
            output_layer = np.clip(output_layer, epsilon, 1 - epsilon)
            cross_entropy_loss = -np.mean(y * np.log(output_layer) + (1 - y) * np.log(1 - output_layer))

            # Calculate output layer error
            output_error = output_layer - y
            output_delta = output_error

            # Calculate hidden layer error
            hidden_error = np.dot(output_delta, weights_hidden_output.T)
            hidden_delta = hidden_error * sigmoid_derivative(hidden_layer)

            # Update weights and biases
            weights_hidden_output -= np.dot(hidden_layer.T, output_delta) * learning_rate
            weights_input_hidden -= np.dot(X.T, hidden_delta) * learning_rate
            bias_output -= np.sum(output_delta, axis=0, keepdims=True).T * learning_rate 
            bias_hidden -= np.sum(hidden_delta, axis=0, keepdims=True).T * learning_rate

            # Add this line after updating weights and biases in the neural network training loop
            loss_values.append(cross_entropy_loss)

        final_loss = np.mean(loss_values[-100:])  # Average of last 100 loss values
        if final_loss < best_loss:
            best_loss = final_loss
            best_params = {'hidden_nodes': hidden_nodes, 'learning_rate': learning_rate}
            best_weights = {
                'input_hidden': weights_input_hidden.copy(),
                'hidden_output': weights_hidden_output.copy(),
                'bias_hidden': bias_hidden.copy(),
                'bias_output': bias_output.copy()
            }
            best_loss_values = loss_values.copy()

print(f"Best parameters found:")
print(f"Hidden nodes: {best_params['hidden_nodes']}")
print(f"Learning rate: {best_params['learning_rate']}")
print(f"Best loss: {best_loss}")

# Test the neural network using best weights
print("Test results:")
test_result = sigmoid(np.dot(sigmoid(np.dot(X, best_weights['input_hidden']) + best_weights['bias_hidden'].T), 
                            best_weights['hidden_output']) + best_weights['bias_output'].T)
print(np.round(test_result))

# Add the following content after testing the neural network
plt.figure()
plt.plot(range(1, iterations + 1), best_loss_values)
plt.xlabel('Epochs')
plt.ylabel('Loss Value')
plt.title('Loss Value vs. Epochs')
plt.show()

# Print the test results of the neural network
print("Print test results:")
test_result = sigmoid(np.dot(sigmoid(np.dot(X, best_weights['input_hidden']) + best_weights['bias_hidden'].T), 
                            best_weights['hidden_output']) + best_weights['bias_output'].T)
rounded_test_result = np.round(test_result)

for i in range(X.shape[0]):
    print(f"For input {X[i]} output is {rounded_test_result[i][0]}")