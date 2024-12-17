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