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
        self.X, self.y = self._create_dataset(self.scaled_data, look_back, days_to_predict)
    
    def _create_dataset(self, data, look_back, days_to_predict):
        X, Y = [], []
        for i in range(len(data) - look_back - days_to_predict):
            X.append(data[i:(i + look_back), :])
            price_today = data[i+look_back-1,0]
            price_5d = data[i+look_back-1+days_to_predict,0]
            percent_change = (price_5d/(price_today+0.00001)-1)*100
            if percent_change > 0.5:
                Y.append(1)
            else:
                Y.append(0)
            
        return np.array(X).astype(np.float32), np.array(Y).astype(np.long)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])



stock_dataset = StockDataset("AAPL", "01/01/2010", "01/01/2024", 60, 5)
train_size = int(len(stock_dataset) * 0.8)
val_size = int(len(stock_dataset) * 0.1)
train_set, val_set, test_set = torch.utils.data.random_split(stock_dataset, [train_size, val_size, len(stock_dataset) - train_size - val_size])


"""
train_set = StockDataset('AAPL','1/1/2000','1/1/2022',30)
val_set = StockDataset('AAPL','1/1/2022','1/1/2023',30)
test_set = StockDataset('AAPL','1/1/2023','1/1/2024',30)
"""

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=64, shuffle=False)






class LSTMModel(nn.Module):
    def __init__(self, input_size=4, hidden_layer_size=50, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_layer_size = hidden_layer_size
        self.lstm = nn.LSTM(input_size = input_size, hidden_size = hidden_layer_size,batch_first=True)
        self.linear = nn.Linear(hidden_layer_size, output_size)

    def forward(self, input_seq):
        # print(input_seq.shape)
        lstm_out, _ = self.lstm(input_seq)
        predictions = self.linear(lstm_out[:, -1, :])  # Use last timestep
        return predictions
    
input_size = 4
output_size = 2
model = LSTMModel(input_size = input_size, output_size=output_size)    




#criterion = nn.MSELoss()
# we choose ce loss
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters())

epochs = 10

best_acc = 0

for epoch in range(epochs):
    loss_train = 0
    loss_val = 0

    model.train()
    for inputs, labels in train_loader:
        y_pred = model(inputs).squeeze()
        loss = criterion(y_pred, labels).float()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_train += loss.item()

    total = 0
    correct = 0
    with torch.no_grad():
        model.eval()
        for inputs, labels in val_loader:
            val_outputs = model(inputs).squeeze()
            _, pred_index = torch.max(val_outputs,1)

            total += labels.size(0)
            correct += (pred_index == labels).sum().item()

            
    print(f'Epoch {epoch+1}/{epochs} - Validation accuracy: {100 * correct / total}%')       

      
    
    acc = 100 * correct / total


    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), 'my_best_model.pth')
        print(f'model is improved and saved with the accuracy: {acc}%')



