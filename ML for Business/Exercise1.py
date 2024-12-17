import torch
import yahoo_fin
from yahoo_fin.stock_info import get_data
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn import preprocessing

data = get_data("AAPL", start_date="01/01/2010", end_date="01/01/2024", index_as_date=True, interval="1d")
print(data)

class StockDataset(Dataset):
    def __init__(self, symbol, start_date, end_date, look_back=60, days_to_predict=5):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.look_back = look_back
        self.days_to_predict = days_to_predict

        self.data = get_data(symbol, start_date=start_date, end_date=end_date, index_as_date=True, interval="1d")
        self.close_prices = self.data[['close', 'open', 'high', 'low']].values
        self.scaler = preprocessing.MinMaxScaler(feature_range=(0,1))
        self.scaled_data = self.scaler.fit_transform(self.close_prices)
        self.X, self.y = self._create_dataset(self.scaled_data, look_back)
    
    def _create_dataset(self, data, look_back, days_to_predict = 5):
        X, Y = [], []
        for i in range(len(data) - look_back -1 - days_to_predict):
            X.append(data[i:(i + look_back), :])
            price_today = data[i+look_back-1, 0]
            price_5d = data[i+look_back-1+days_to_predict, 0]
            # Y.append(data[i + look_back + 5, 0])
            percent_change = [price_5d-price_today/(price_today+0.00001)]
            for percent in percent_change:
                if percent > 0.005:
                    Y.append(1)
                else: 
                    Y.append(0)
        return np.array(X).astype(np.float32), np.array(Y).astype(np.float32)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])



stock_dataset = StockDataset("AAPL", "01/01/2010", "01/01/2022")
train_size = int(len(stock_dataset) * 0.8)
val_size = int(len(stock_dataset) * 0.1)
# train_set, val_set, test_set = torch.utils.data.random_split(stock_dataset, [train_size, val_size, len(stock_dataset) - train_size - val_size])
train_set = StockDataset("AAPL", "01/01/2000", "01/01/2022", 30)
val_set = StockDataset("AAPL", "01/01/2022", "01/01/2023", 30)
test_set = StockDataset("AAPL", "01/01/2023", "01/01/2024", 30)


train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=64, shuffle=False)


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(LSTMModel, self).__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:,-1,:])
        out = self.sigmoid(out)
        return out
    

# model = LSTMModel(4, 6, 3)
model = LSTMModel(4, 50, 1)


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

epochs = 20

for epoch in range(epochs):
    loss_train = 0
    loss_val = 0

    model.train()
    for inputs, labels in train_loader:
        y_pred = model(inputs)
        loss = criterion(y_pred.squeeze(), labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_train += loss.item()

    with torch.no_grad():
        model.eval()
        for inputs, labels in val_loader:
            y_pred = model(inputs)
            loss = criterion(y_pred.squeeze(), labels)
            loss_val += loss.item()
    
    loss_train = loss_train/len(train_loader)
    loss_val = loss_val/len(val_loader)

    print(f'Epoch {epoch+1} loss train: {loss_train:.8f} loss val: {loss_val:.8f}')
    
    if epoch == 0:
        best_loss = loss_val

    if loss_val < best_loss:
        best_loss = loss_val
        torch.save(model.state_dict(), 'best_model.pth')
        print(f'Model improved and saved with loss: {loss_val}')


## testing
model.load_state_dict(torch.load('best_model.pth'))

model.eval()
predictions = []
actuals = []

for inputs, labels in DataLoader(test_set, batch_size=1, shuffle=False):
    with torch.no_grad():
        y_pred = model(inputs)
        predictions.append(y_pred.item())
        actuals.append(labels.item())


plt.figure(figsize=(12, 6))
plt.plot(actuals, label='Actual Close Prices')
plt.plot(predictions, label='Predicted Close Prices')
plt.title('Comparison of Actual and Prediced Prices')
plt.xlabel('Sample')
plt.ylabel('Normalized Price')
plt.legend()
plt.show()