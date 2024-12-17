import torch
import ucimlrepo
from ucimlrepo import fetch_ucirepo
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler


air_quality = fetch_ucirepo(id=360)
X = air_quality.data.features
X = X.values
print(X.shape)
# delete the date and time
X_data = X[:,2:]
X_data = X_data.astype(float)
scaler = StandardScaler().fit(X_data)
X_data = scaler.transform(X_data)
print(X_data.shape)


class SequentialAirQualityDataset(Dataset):
    def __init__(self, rawdata, sequence_length=20):
        self.sequence_length = sequence_length
        self.data = rawdata

    def __len__(self):
        return len(self.data) - self.sequence_length
    
    def __getitem__(self, idx):
        sequence_start = idx
        sequence_end = idx + self.sequence_length
        sequence = self.data[sequence_start:sequence_end, :-1]
        target = self.data[sequence_end, -1]
        sequence = torch.tensor(sequence).float()
        target = torch.tensor(target).float()
        return sequence.unsqueeze(0), target  # Add channel dimension

dataset = SequentialAirQualityDataset(X_data)
validation_split = 0.1
batch_size = 10
total_count = len(dataset)
val_count = int(total_count * validation_split)
train_count = total_count - val_count

torch.manual_seed(0)

train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_count, val_count])
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


class CNNModule(nn.Module):
    def __init__(self):
        super(CNNModule, self).__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=2, kernel_size=(1, 3), padding='same')  # Conv Layer
        self.pool = nn.MaxPool2d(kernel_size=(1, 2))  # MaxPool2D

    def forward(self, x):
        x = self.conv(x)  # Conv Layer
        x = self.pool(x)  # MaxPool2D
        return x


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(LSTMModel, self).__init__()
        self.cnn = CNNModule()  # Use CNNModule
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)  # LSTM
        self.fc = nn.Linear(hidden_size, 1)  # Fully Connected Layer

    def forward(self, x):
        x = self.cnn(x)  # Use CNNModule
        x = torch.reshape(x, (x.size(0), -1, 12))  # Reshape to (batch_size, L, 12)
        out, _ = self.rnn(x)  # LSTM
        out = self.fc(out[:, -1, :])  # Get the last time step
        return out

model = LSTMModel(12, 6, 3)
print(model)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters())


num_epochs = 10
best_loss = 0

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    for sequences, labels in train_loader:
        outputs = model(sequences)
        outputs = torch.squeeze(outputs)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for sequences, labels in val_loader:
            outputs = model(sequences)
            outputs = torch.squeeze(outputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
    if epoch == 0:
        best_loss = val_loss

    train_loss /= len(train_loader)
    val_loss /= len(val_loader)
    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pth')
        print(f'Model improved and saved with loss: {val_loss}')