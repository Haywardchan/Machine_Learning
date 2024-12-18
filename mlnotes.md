## Number of Parameters in CNN
Input: (W, H, C)
### Output dimension after Convolution Layer (K, P, S, F)
((W-K+2P) / S + 1, (H-K+2P) / S + 1, F)

### Output dimension after Max Pooling Layer (K, S)
((W-K)/S + 1, (H-K)/S + 1, C)

### Number of params in Conv layer

((shape of width of the filter * shape of height of the filter * number of filters in the previous layer+1)*number of filters)

### Number of params in Pooling and Input layer
0

### Fully connected layer
((current layer neurons c * previous layer neurons p)+1*c)
## Scikit learn
Dataset Splitting
```python
sklearn.model_selection.train_test_split(*arrays, test_size=None, train_size=None, random_state=None, shuffle=True, stratify=None)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
```
Standardization -> zero mean and unit variance
```python
scaler = preprocessing.StandardScaler().fit(X_train) # compute mean and std
X_scaled = scaler.transform(X_train) 
```
Normalization -> scaling individual samples to have unit norm
```python
X_normalizaed = preprocessing.normalize(X_train, norm='l2')
```
PCA 
```python
pca = PCA(n_components=2)
pca.fit(X)
Y = pca.transform(X)
```
K-means clustering
```python
kmeans = KMeans(4) # number of cluster 4
kmeans.fit(X)
labels = kmeans.predict(X)
X = X[:, ::-1] # flip axes for better plotting
plt.scatter(X[:, 0], X[:, 1], c=y_true, s=40, cmap='viridis') # c is ground truth label
```
Linear models
```python
reg = linear_model.LinearRegression()
x=[[0,0], [1,1], [2,2]]
y=[0,1,2]
reg.fit(x,y)
y_pred=reg.predict(x)
```
Ridged regression (L2)
```python
reg = linear_model.Ridge(alpha=200)
```
Lasso regression (L1)
```python
reg = linear_model.Lasso(alpha=0.5)
```
Decision Tree
```python
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```
KNeighbours Classifier
```python
model = KNeighborsClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```
Support Vector Machine
```python
model = svm.SVC(kernel='rbf')  # Radial Basis Function kernel. Non-linear model.
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(accuracy_score(y_pred, y_test))
```
Data generator
```python
class CustomDataset(Dataset):
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.num_samples = self.get_num_samples()
        self.indexes = list(range(self.num_samples))

    def _get_num_samples(self):
        with open(self.csv_path, 'r') as f:
            info = f.readlines()
        return len(info) - 1 # exclude header

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        line_number = self.indexes[index]
        with open(self.csv_path, 'r') as f:
            reader = csv.reader(f)
            for _ in range(line_number + 1):
                line = next(reader)
        data = torch.tensor([int(x) for x in line], dtype=torch.float32)
        feat = data[1:]/255.0
        label = data[0]
        return feat, label

dataset = CSVDataset('mnist_test.csv')
train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
# shuffle default False
for i, data in enumerate(val_loader):
    inputs, labels = data
    if i == 0: # only show first batch
        break 
```
Pytorch Model
- Sequential
```python
model = nn.Sequential(
    nn.Linear(in_features=784, out_features=128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
    nn.Softmax(dim=1)
)
print(model)
```
- Functional
```python
class MNISTModel(nn.Module):
    def __init__(self, in_shape, out_shape):
        super(MNISTModel, self).__init__()
        self.fc1 = nn.Linear(in_shape, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(768, out_shape) # 768 is the concatenation of fc2 and fc3
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x1 = torch.relu(self.fc2(x))
        x2 = torch.relu(self.fc3(x))
        x = torch.cat((x1, x2), dim=1)
        x = self.fc4(x)
        x = self.softmax(x, dim=1)
        return x

model = MNISTModel(784, 10)
print(model)
input_data = torch.randn(64, 784)
output = model(input_data)
# Should put torch.Size([64, 10]), indicating 64 samples and 10 classes
```
DNN models
```python
# Input (L, B, input_size) -> Batch_First=True (B, L, input_size)
# Output (L, B, hidden_size) -> Batch_First=True (B, L, hidden_size)
torch.nn.LTSM(input_size, hidden_size, num_layers=1, batch_first=False)
lstm = nn.LSTM(10, 20, 2) # (input_size, hidden_size, num_layers)
input = torch.randn(5, 3, 10) # (L, B, input_size)
output, (hn, cn) = lstm(input)
# hn: (2, 3, 20), cn: (2, 3, 20)
```
CNN models
```python
torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros')
# input (B, C_in, H_in, W_in)
# output (B, C_out, H_out, W_out)

n_filter = 16
filter_size = 2
cnn_layer_1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=2, padding='same')
cnn_layer_2 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4, padding='same')
x = torch.randn(16, 1, 28, 28)
y1 = cnn_layer_1(x) # (16, 16, 28, 28)
y2 = cnn_layer_2(x) # (16, 32, 28, 28)
pooling_layer = nn.MaxPool2d(kernel_size=2, stride=2)
y3 = pooling_layer(y1) # (16, 16, 14, 14)
# Reshape
x = torch.randn(16, 1, 28, 28, dtype=torch.float32)
y = x.reshape(x.size(0), -1, 14, 14) # (16, 4, 14, 14)
y = x.reshape(-1, 1) # (12544, 1)
```
Loss Functions
```python
# y_pred (5, 2) -> y_true (5, 2)
mse_loss = nn.MSELoss()
loss = mse_loss(y_pred, y_true)
# (B, Num_classes) y_pred (10, 5) -> (B) y_true (10, (5,))
# y_pred will be passed through softmax
cross_entropy_loss = nn.CrossEntropyLoss()
loss = cross_entropy_loss(y_pred, y_true)
# sigmoid is needed to convert prediction to probability
# (B,) y_pred (5,) -> y_true (5,)
bce_loss = nn.BCELoss()
y_true = torch.randint(0, 2, (5,)).float() # randint from 0 to 1
y_prob = torch.sigmoid(y_pred)
loss = bce_loss(y_prob, y_true)
print(loss.item())
```
Custom Loss Function
```python
class CustomLoss(nn.Module):
    def __init__(self):
        super(CustomLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
    def forward(self, y_pred, y_true):
        return 3*self.mse_loss(y_pred, y_true) + 2*self.mae_loss(y_pred, y_true)
        # Another example
        return torch.abs(y_pred - y_true).mean()
```
Optimizers
```python
# default learning rate = 1e^-3
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
```
Training Loop
```python
model.train() # set model to training mode
best_metric = float('inf')
for epoch in range(epochs):
    for i_step, (x_batch_train, y_batch_train) in enumerate(train_loader):
        pred = model(x_batch_train)
        loss = loss_fn(pred, y_batch_train)
        optimizer.zero_grad() # Zero gradient
        loss.backward() # Compute gradient
        optimizer.step() # Update weights
        with torch.no_grad():
            val_metric = 0.0
            for x_batch_val, y_batch_val in val_loader:
                val_pred = model(x_batch_val)
                val_metric += loss_fn(val_pred, y_batch_val)
                # Track the accuracy
                _, predicted = torch.max(val_pred.data, 1) # acccess the raw tensor data without tracking gradients
                total += y_batch_val.size(0)
                correct += (predicted == y_batch_val).sum().item()
                accuracy = 100 * correct / total
            if val_metric < best_metric:
                best_metric = val_metric
                torch.save(model.state_dict(), 'best_model.pt')
# Prediction
model = YourModel()
model.load_state_dict(torch.load('best_model.pt'))
model.eval() # set model to evaluation mode

with torch.no_grad():
    prediction = model(x)
```
Sequential Model
```python
class SequentialDataset(Dataset):
    def __init__(self, rawdata, sequence_length=20):
        self.sequence_length = sequence_length
        self.data = rawdata

    def __len__(self):
        return len(self.data) - self.sequence_length

    def __getitem__(self, index):
        sequence_start = index
        sequence_end = index + self.sequence_length
        sequence = self.data[sequence_start:sequence_end, :-1]
        target = self.data[sequence_end, -1]
        sequence = torch.tensor(sequence).float()
        target = torch.tensor(target).float()
        return sequence, target

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(LSTMModel, self).__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:,-1,:])
        return out
```

1.	RNN (Recurrent Neural Network):
-	Key components:
-	Hidden State: Maintains a memory of previous inputs.
-	Weights: Shared across time steps, allowing the network to process sequences of variable length.
-	Processing Sequential Data:
-	Processes input one element at a time while maintaining a hidden state that captures information about previous elements.

LSTM (Long Short-Term Memory):
-	Key Components:
-	Cell State: Carries information across sequences, allowing the network to maintain long-term dependencies.
-	Gates: Input gate, forget gate, and output gate control the flow of information.
-	Hidden State: Works alongside the cell state to manage short-term dependencies.
-	Processing Sequential Data:
-	Uses gates to regulate information flow, enabling the network to remember or forget information as needed.

VAE based generative models
- Key Components:
-	Encoder: Encodes input into a latent space which includes mean and variance.
-	Decoder: Generates output from the hidden variable.
-	Latent Space Sampling: A low-dimensional representation of the input using reparameterization. We first sample random noise and then generate a hidden variable given the mean and variance from the encoder.

2.	Limitations of RNNs:
-	Vanishing Gradient Problem: Difficulty in learning long-term dependencies due to gradients shrinking as they backpropagate through time.
-	Short-Term Memory: Struggles with retaining information over long sequences.
	How LSTMs address these limitations:
-	Gated Mechanisms: Control what information is retained or forgotten, mitigating the vanishing gradient problem.
-	Cell State: Provides a path for gradients to flow unchanged, preserving long-term dependencies.

3.	One possible case could be language modeling. LSTMs are preferred for tasks like language modeling where understanding context over long sequences is critical. They excel at capturing long-term dependencies, making them suitable for generating coherent text based on prior context.

4.	Mean Squared Error (MSE). MSE is commonly used for regression tasks because it measures the average squared difference between predicted and actual values, providing a clear metric for continuous data prediction accuracy.

5.	Back Propagation Through Time’s Role in Optimizing RNNs and LSTMs:
-	Mechanism: Unfolds the RNN/LSTM across time steps, treating it as a deep feedforward network, and computes gradients for each time step.
-	Purpose: Allows the network to learn temporal dependencies by adjusting weights based on the error gradient through all time steps.
-	Challenge: Computationally intensive and prone to vanishing/exploding gradients, which LSTMs help mitigate through their architecture.

```python
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(Encoder, self).__init__()
        self.linear1 = nn.Linear(input_dim+10, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_out = nn.Linear(hidden_dim, latent_dim)
        self.var_out = nn.Linear(hidden_dim, latent_dim)
        self.ReLU = nn.ReLU()
        self.training = True
    
    def forward(self, x, labels):
        labels = torch.nn.functional.one_hot(labels, num_classes=10).float()
        x = torch.cat((x, labels), dim=1)
        x = self.ReLU(self.linear1(x))
        x = self.ReLU(self.linear2(x))
        mean = self.mean_out(x)
        log_var = self.var_out(x)
        return mean, log_var
    
class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim):
        super(Decoder, self).__init__()
        self.linear1 = nn.Linear(latent_dim+10, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)
        self.ReLU = nn.ReLU()

    def forward(self, x, labels):
        labels = torch.nn.functional.one_hot(labels, num_classes=10).float()
        x = torch.cat((x, labels), dim=1)
        x = self.ReLU(self.linear1(x))
        x = self.ReLU(self.linear2(x))
        x = torch.sigmoid(self.out(x))
        return x

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        hidden_dim = 256
        self.linear1 = nn.Linear(input_dim+10, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        self.ReLU = nn.ReLU()

    def forward(self, x, labels):
        labels = torch.nn.functional.one_hot(labels, num_classes=10).float()
        x = torch.cat((x, labels), dim=1)
        x = self.ReLU(self.linear1(x))
        x = self.ReLU(self.linear2(x))
        x = torch.sigmoid(self.out(x))
        return x
    
class Model(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(Model, self).__init__()
        hidden_dim = 512
        self.Encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.Decoder = Decoder(latent_dim, hidden_dim, input_dim)

    def reparameterization(self, mean, var):
        epsilon = torch.randn_like(var)
        z = mean + var*epsilon
        return z
    
    def forward(self, x, labels):
        mean, log_var = self.Encoder(x, labels)
        z =self.reparameterization(mean, torch.exp(0.5*log_var))
        x_hat = self.Decoder(z, labels)
        return x_hat, mean, log_var
    
    def decode(self, z, labels):
        x_hat = self.Decoder(z, labels)
        return x_hat

class VAE_Loss(nn.Module):
    def __init__(self):
        super(VAE_Loss, self).__init__()

    def forward(self, x, x_hat, mean, log_var):
        reproduction_loss = nn.functional.binary_cross_entropy(x_hat, x, reduction='sum')
        KLD = -0.5*torch.sum(1+log_var-mean.pow(2)-log_var.exp())
        return reproduction_loss + KLD
    
input_dim = 784
latent_dim = 200

loss_func_g = VAE_Loss()
loss_func_d = nn.BCELoss()

model_g = Model(input_dim=input_dim,latent_dim=latent_dim)
model_d = Discriminator(input_dim=input_dim)

optimizer_g = Adam(model_g.parameters())
optimizer_d = Adam(model_d.parameters())


model_g.train()
model_d.train()

n_epoch = 10

for epoch in range(n_epoch):
    overall_loss_g = 0
    overall_loss_d = 0

    for (x, label) in train_loader:
        x = torch.reshape(x,(-1,input_dim))
        x_hat, mean, log_var = model_g(x,label)

        loss_g = loss_func_g(x, x_hat, mean, log_var)
        optimizer_g.zero_grad()
        loss_g.backward()
        optimizer_g.step()

        pred_real = model_d(x,label)
        pred_fake = model_d(x_hat.detach(),label)

        labels_real = torch.ones(x.size(0),1)
        labels_fake = torch.zeros(x.size(0),1)

        loss_d = (loss_func_d(pred_real,labels_real)+loss_func_d(pred_fake,labels_fake))/2
        optimizer_d.zero_grad()
        loss_d.backward()
        optimizer_d.step()
        overall_loss_g += loss_g.item()
        overall_loss_d += loss_d.item()

    overall_loss_g = overall_loss_g/len(train_loader)
    overall_loss_d = overall_loss_d/len(train_loader)

    print("Epoch", epoch + 1, ",Average Loss G: ", overall_loss_g, ",Average Loss D: ", overall_loss_d)

batch_size = 8
with torch.no_grad():
    noise = torch.randn(batch_size, latent_dim)
    label  = torch.zeros(batch_size).long()+9
    generated_images = model_g.decode(noise, label)

def show_image(x, idx):
    x = x.view(batch_size, 28, 28)
    fig = plt.figure()
    plt.imshow(x[idx].cpu().numpy())
    plt.show()
```

```python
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
```
```python
# Gradient Descent
weights_hidden_output += learning_rate * np.dot(hidden_layer.T, output_delta)
bias_output += learning_rate * np.sum(output_delta, axis=0, keepdims=True).T
weights_input_hidden += learning_rate * np.dot(X.T, hidden_delta)
bias_hidden += learning_rate * np.sum(hidden_delta, axis=0, keepdims=True).T
```