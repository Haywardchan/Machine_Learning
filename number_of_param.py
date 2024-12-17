import torch
import torch.nn as nn

# CNN Model
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        # First Convolutional Layer (conv1)
        # Parameters: 144 weights + 16 biases = 160 total
        # Calculation: (3×3×1×16) + 16 biases
        # Input shape: (1, 28, 28) → Output shape: (16, 26, 26)
        # Each filter is 3×3, there are 16 filters
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3)  # Output: (16, 26, 26)
        # Second Convolutional Layer (conv2)
        # Parameters: 4,608 weights + 32 biases = 4,640 total
        # Calculation: (3×3×16×32) + 32 biases
        # Input shape: (16, 26, 26) → Output shape: (32, 24, 24)
        # Each filter is 3×3, there are 32 filters
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3)  # Output: (32, 24, 24)
        # MaxPool Layer (pool)
        # Parameters: 0 (pooling has no learnable parameters)
        # Input shape: (32, 24, 24) → Output shape: (32, 12, 12)
        # Reduces spatial dimensions by half
        self.pool = nn.MaxPool2d(kernel_size=2)  # Output: (32, 12, 12)
        # First Fully Connected Layer (fc1)
        # Parameters: 589,824 weights + 128 biases = 589,952 total
        # Calculation: (32×12×12×128) + 128 biases
        # Input: 4,608 features → Output: 128 features
        self.fc1 = nn.Linear(32 * 12 * 12, 128)
        # Second Fully Connected Layer (fc2)
        # Parameters: 1,280 weights + 10 biases = 1,290 total
        # Calculation: (128×10) + 10 biases
        # Input: 128 features → Output: 10 features (classes)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(-1, 32 * 12 * 12)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# RNN Model (LSTM)
class RNNModel(nn.Module):
    def __init__(self, input_size=28, hidden_size=128, num_layers=2):
        super(RNNModel, self).__init__()
        # LSTM Layer
        # First Layer parameters:
        # - weight_ih_l0: 14,336 parameters (28×128×4)
        # - weight_hh_l0: 65,536 parameters (128×128×4)
        # - bias_ih_l0: 512 parameters (128×4)
        # - bias_hh_l0: 512 parameters (128×4)
        # Second Layer parameters:
        # - weight_ih_l1: 65,536 parameters (128×128×4)
        # - weight_hh_l1: 65,536 parameters (128×128×4)
        # - bias_ih_l1: 512 parameters (128×4)
        # - bias_hh_l1: 512 parameters (128×4)
        # Note: The ×4 in LSTM is because it has four gates (input, forget, cell, output)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        # Final Fully Connected Layer
        # Parameters: 1,280 weights + 10 biases = 1,290 total
        # Calculation: (128×10) + 10 biases
        # Input: 128 features → Output: 10 features (classes)
        self.fc = nn.Linear(hidden_size, 10)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def main():
    # Initialize models
    cnn_model = CNNModel()
    rnn_model = RNNModel()

    # Print parameter counts
    print("Number of parameters in CNN model:", count_parameters(cnn_model))
    print("\nCNN Model Structure:")
    print(cnn_model)
    
    print("\nNumber of parameters in RNN model:", count_parameters(rnn_model))
    print("\nRNN Model Structure:")
    print(rnn_model)

    # Print parameters for each layer in CNN
    print("\nCNN Layer-wise parameter counts:")
    for name, param in cnn_model.named_parameters():
        if param.requires_grad:
            print(f"{name}: {param.numel()} parameters")

    # Print parameters for each layer in RNN
    print("\nRNN Layer-wise parameter counts:")
    for name, param in rnn_model.named_parameters():
        if param.requires_grad:
            print(f"{name}: {param.numel()} parameters")

if __name__ == "__main__":
    main()
